import os
import json
import time
import torch
import pandas as pd
import chromadb
from PIL import Image
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

# 1. Khởi tạo kết nối Gemini API và mô hình tìm kiếm tiếng Việt trên RTX 3050
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL_NAME = "gemini-3.5-flash-lite"

device = "cuda" if torch.cuda.is_available() else "cpu"
embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device=device)

# 2. Kết nối kho tri thức offline đã lưu ở Giai đoạn 2
chroma_client = chromadb.PersistentClient(path="chroma_db")
sgk_col = chroma_client.get_collection(name="sgk_sinh_hoc_local")
kb_col = chroma_client.get_collection(name="vivqa_kb_530_local")

def load_image_safe(path):
    """Mở ảnh an toàn trên Windows mà không khóa file."""
    with Image.open(path) as img:
        return img.convert("RGB")

def find_col(df, keywords):
    for col in df.columns:
        if any(kw in str(col).lower().strip() for kw in keywords):
            return col
    return None

def generate_with_retry(contents, config, max_retries=5):
    """Gọi Gemini API kèm cơ chế tự động đợi và thử lại nếu gặp lỗi 503/429."""
    for attempt in range(1, max_retries + 1):
        try:
            return client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=config,
            )
        except Exception as e:
            err = str(e)
            if any(code in err for code in ["503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED"]):
                wait_sec = 5 * attempt
                print(f"   [Máy chủ Google đang bận - lần {attempt}/{max_retries}] Tự động thử lại sau {wait_sec}s...")
                time.sleep(wait_sec)
            else:
                raise e
    raise RuntimeError("Đã thử lại nhiều lần nhưng máy chủ Google vẫn quá tải, vui lòng chạy lại sau ít phút.")

def generate_biology_mcq(img_path, crop_paths, lop, use_crops=True, use_rag=True):
    """Luồng Multimodal RAG hoàn chỉnh: Image + Crop + SGK PDF + Mẫu ViVQA."""
    contents_vision = [load_image_safe(img_path)]
    loaded_crops = 0

    if use_crops and crop_paths:
        for cp in crop_paths[:4]:
            if os.path.isfile(cp):
                contents_vision.append(load_image_safe(cp))
                loaded_crops += 1

    # --- NHỊP 1: PHÂN TÍCH HÌNH ẢNH (IMAGE + CROP) ---
    if loaded_crops > 0:
        vision_prompt = (
            f"Bạn là chuyên gia Sinh học phổ thông lớp {lop}. "
            f"Ảnh đầu tiên là sơ đồ toàn cảnh (Image), {loaded_crops} ảnh tiếp theo là các vùng cắt chi tiết (Crop). "
            "Hãy liệt kê ngắn gọn các cấu trúc/hiện tượng sinh học xuất hiện trong hình và viết 1 câu truy vấn tìm kiếm trong sách giáo khoa."
        )
    else:
        vision_prompt = (
            f"Bạn là chuyên gia Sinh học phổ thông lớp {lop}. "
            "Hãy mô tả ngắn gọn nội dung sinh học trong bức hình này và viết 1 câu truy vấn tìm kiếm trong sách giáo khoa."
        )

    vision_res = generate_with_retry(
        contents=[vision_prompt] + contents_vision,
        config=types.GenerateContentConfig(temperature=0.1),
    )
    visual_keywords = vision_res.text.strip()

    # --- NHỊP 2: TRA CỨU TRI THỨC OFFLINE (SGK + MẪU CHUẨN) ---
    sgk_context = "Không sử dụng tài liệu sách giáo khoa."
    fewshot_context = "Không sử dụng ví dụ mẫu."

    if use_rag:
        q_vec = embed_model.encode([visual_keywords]).tolist()

        sgk_res = sgk_col.query(
            query_embeddings=q_vec,
            n_results=3,
            where={"lop": int(lop)},
        )
        if not sgk_res["documents"][0]:
            sgk_res = sgk_col.query(query_embeddings=q_vec, n_results=3)

        sgk_lines = []
        for doc, meta in zip(sgk_res["documents"][0], sgk_res["metadatas"][0]):
            sgk_lines.append(f"[{meta['source']} - Trang {meta['page']}]: {doc}")
        sgk_context = "\n".join(sgk_lines)

        kb_res = kb_col.query(query_embeddings=q_vec, n_results=2)
        kb_lines = []
        for meta in kb_res["metadatas"][0]:
            kb_lines.append(
                f"- Câu mẫu: {meta['cau_hoi']} | A: {meta['phuong_an_a']} | B: {meta['phuong_an_b']} "
                f"| C: {meta['phuong_an_c']} | D: {meta['phuong_an_d']} -> Đáp án: {meta['dap_an_dung']}"
            )
        fewshot_context = "\n".join(kb_lines)

    # --- NHỊP 3: SINH CÂU HỎI TRẮC NGHIỆM CÓ KIỂM SOÁT ---
    gen_prompt = f"""Bạn là giáo viên Sinh học đang biên soạn câu hỏi trắc nghiệm dựa trên hình ảnh (ViVQA-MMKG) cho học sinh lớp {lop}.

[PHÂN TÍCH TỪ HÌNH ẢNH]:
{visual_keywords}

[KIẾN THỨC CHUẨN TỪ SÁCH GIÁO KHOA]:
{sgk_context}

[VÍ DỤ MẪU CÁCH ĐẶT CÂU HỎI]:
{fewshot_context}

YÊU CẦU BẮT BUỘC:
1. Đặt 1 câu hỏi trắc nghiệm 4 lựa chọn (A, B, C, D) khai thác trực tiếp chi tiết nhìn thấy trên ảnh (đặc biệt các vùng cắt Crop nếu có) và bám sát kiến thức SGK ở trên.
2. Tuyệt đối không bịa kiến thức ngoài SGK cung cấp; 4 phương án phải hợp lý, không lộ đáp án.
3. Trả về đúng định dạng JSON sau:
{{
  "cau_hoi": "...",
  "phuong_an_a": "...",
  "phuong_an_b": "...",
  "phuong_an_c": "...",
  "phuong_an_d": "...",
  "dap_an_dung": "...",
  "giai_thich": "...",
  "nguon_trich_dan": "Tên file PDF và số trang cụ thể"
}}"""

    final_res = generate_with_retry(
        contents=[gen_prompt] + contents_vision,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )

    raw_json = final_res.text.strip()
    if raw_json.startswith("```"):
        raw_json = raw_json.strip("`").replace("json", "", 1).strip()

    return json.loads(raw_json), visual_keywords, sgk_context

if __name__ == "__main__":
    test_df = pd.read_csv("outputs/vivqa_test_20pct.csv").fillna("")
    col_cauhoi = find_col(test_df, ["câu hỏi"])
    col_dapan = find_col(test_df, ["đáp án đúng", "đáp án"])

    sample = test_df[(test_df["Lớp"] == 11) & (test_df["num_crops"] > 0)].iloc[0]
    crop_list = [p for p in str(sample["local_crop_paths"]).split(";") if p]

    print(f"=== CHẠY THỬ MULTIMODAL RAG TRÊN MẪU KIỂM THỬ STT{sample['STT']} (LỚP {sample['Lớp']}) ===")
    print(f"- Ảnh gốc: {sample['local_img_path']}")
    print(f"- Số ảnh Crop đi kèm: {len(crop_list)} mảnh\n")

    kq_ai, nhan_dien_anh, nguon_sgk = generate_biology_mcq(
        img_path=sample["local_img_path"],
        crop_paths=crop_list,
        lop=int(sample["Lớp"]),
    )

    print("1. AI NHÌN THẤY GÌ TRÊN ẢNH & CROP:")
    print(nhan_dien_anh[:300] + "...\n")

    print("2. ĐOẠN SÁCH GIÁO KHOA TRA ĐƯỢC:")
    print(nguon_sgk[:350] + "...\n")

    print("3. CÂU HỎI TRẮC NGHIỆM DO AI TỰ SINH RA:")
    print(json.dumps(kq_ai, ensure_ascii=False, indent=2))

    if col_cauhoi:
        print("\n4. ĐỐI CHIẾU VỚI CÂU HỎI GỐC NHÓM ĐÃ SOẠN TRONG EXCEL:")
        print(f"- Câu hỏi gốc: {sample[col_cauhoi]}")
        if col_dapan:
            print(f"- Đáp án gốc:  {sample[col_dapan]}")