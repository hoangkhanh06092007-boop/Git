import os
import re
import json
import time

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
import numpy as np
import pandas as pd
import chromadb
from PIL import Image
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

# 1. Cấu hình đường dẫn gốc & nạp .env an toàn (không sập khi máy mới chưa có API Key)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(BASE_DIR, ".env")
load_dotenv(ENV_PATH)

MODEL_NAME = "gemini-3.5-flash-lite"
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
]

# Timeout 20s + 1 attempt ở lớp SDK để chuyển mô hình dự phòng cực nhanh khi 503
_FAST_HTTP_OPTS = types.HttpOptions(
    timeout=20000,
    retry_options=types.HttpRetryOptions(attempts=1),
)
_CLIENT_CACHE = {}
_MODEL_COOLDOWN_UNTIL = {}  # Nhớ tạm mô hình vừa báo 503/429 trong 90s để không chờ lại

device = "cuda" if torch.cuda.is_available() else "cpu"
gpu_info = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device=device)

# 2. Kết nối kho tri thức offline an toàn (không sập nếu chưa chạy Step 2)
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
os.makedirs(CHROMA_PATH, exist_ok=True)
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
sgk_col = chroma_client.get_or_create_collection(name="sgk_sinh_hoc_local")
kb_col = chroma_client.get_or_create_collection(name="vivqa_kb_530_local")

# Nạp nhanh bảng tra cứu các phương án từ tập Train 80% để bổ sung cho metadata ChromaDB
_KB_OPTIONS_MAP = {}
_kb_csv_path = os.path.join(BASE_DIR, "outputs", "vivqa_kb_80pct.csv")
if os.path.isfile(_kb_csv_path):
    try:
        _kb_df_lookup = pd.read_csv(_kb_csv_path).fillna("")
        if "STT" in _kb_df_lookup.columns and "Các phương án" in _kb_df_lookup.columns:
            _KB_OPTIONS_MAP = {
                str(r["STT"]): str(r["Các phương án"])
                for _, r in _kb_df_lookup.iterrows()
            }
    except Exception:
        _KB_OPTIONS_MAP = {}


def reload_chroma_collections():
    """Tải lại tham chiếu collection sau khi xây dựng lại ChromaDB."""
    global chroma_client, sgk_col, kb_col
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    sgk_col = chroma_client.get_or_create_collection(name="sgk_sinh_hoc_local")
    kb_col = chroma_client.get_or_create_collection(name="vivqa_kb_530_local")
    return sgk_col.count(), kb_col.count()


def get_effective_api_key(api_key=None):
    """Lấy API Key ưu tiên từ tham số truyền vào, sau đó từ biến môi trường / .env."""
    if api_key and api_key.strip():
        return api_key.strip()
    load_dotenv(ENV_PATH, override=True)
    key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if key == "dan_ma_api_key_cua_ban_vao_day":
        return ""
    return key


def save_api_key_to_env(new_key):
    """Lưu hoặc cập nhật GEMINI_API_KEY vào tệp .env ngay tại thư mục gốc dự án."""
    cleaned = (new_key or "").strip()
    if not cleaned:
        raise ValueError("API Key không được để trống.")
    lines = []
    replaced = False
    if os.path.isfile(ENV_PATH):
        with open(ENV_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith("GEMINI_API_KEY="):
                    lines.append(f"GEMINI_API_KEY={cleaned}\n")
                    replaced = True
                else:
                    lines.append(line)
    if not replaced:
        lines.append(f"GEMINI_API_KEY={cleaned}\n")
    with open(ENV_PATH, "w", encoding="utf-8") as f:
        f.writelines(lines)
    os.environ["GEMINI_API_KEY"] = cleaned
    _CLIENT_CACHE.clear()
    return ENV_PATH


def get_client(api_key=None):
    """Trả về Gemini client được cache theo khóa API; báo lỗi rõ ràng nếu thiếu khóa."""
    key = get_effective_api_key(api_key)
    if not key:
        raise ValueError(
            "Chưa cấu hình GEMINI_API_KEY. Hãy nhập API Key ở thanh bên trái (Sidebar) "
            "hoặc tạo tệp .env chứa GEMINI_API_KEY=... tại thư mục gốc dự án."
        )
    if key not in _CLIENT_CACHE:
        _CLIENT_CACHE[key] = genai.Client(api_key=key, http_options=_FAST_HTTP_OPTS)
    return _CLIENT_CACHE[key]


def load_image_safe(path, max_side=1280):
    """Mở ảnh an toàn trên Windows (không khóa file) và thu gọn nếu quá lớn để tăng tốc Vision."""
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if max_side and max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return rgb


def find_col(df, keywords):
    for col in df.columns:
        if any(kw in str(col).lower().strip() for kw in keywords):
            return col
    return None


def _extract_json(raw_text):
    """Bóc tách JSON an toàn từ phản hồi của mô hình."""
    text = str(raw_text).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def generate_with_retry(
    contents,
    config,
    max_retries=1,
    model_name=None,
    api_key=None,
    allow_fallback=True,
):
    """Gọi Gemini API kèm chuyển đổi dự phòng nhanh + ghi nhớ tạm mô hình đang quá tải 503/429."""
    active_client = get_client(api_key)
    primary = model_name or MODEL_NAME
    if allow_fallback:
        ordered = [primary] + [m for m in FALLBACK_MODELS if m != primary]
        now = time.time()
        healthy = [m for m in ordered if _MODEL_COOLDOWN_UNTIL.get(m, 0) <= now]
        cooling = [m for m in ordered if _MODEL_COOLDOWN_UNTIL.get(m, 0) > now]
        candidate_models = healthy + cooling
    else:
        candidate_models = [primary]

    last_error = None
    for m_idx, candidate in enumerate(candidate_models):
        for attempt in range(1, max_retries + 1):
            try:
                res = active_client.models.generate_content(
                    model=candidate,
                    contents=contents,
                    config=config,
                )
                _MODEL_COOLDOWN_UNTIL.pop(candidate, None)
                return res, candidate
            except Exception as e:
                last_error = e
                err = str(e)
                is_transient = any(
                    code in err
                    for code in ["503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "timed out", "Timeout", "DEADLINE_EXCEEDED"]
                )
                if is_transient:
                    _MODEL_COOLDOWN_UNTIL[candidate] = time.time() + 90.0
                    if attempt < max_retries:
                        wait_sec = 2 * attempt
                        print(f"   [{candidate} đang bận - lần {attempt}/{max_retries}] Thử lại sau {wait_sec}s...")
                        time.sleep(wait_sec)
                elif "404" in err or "NOT_FOUND" in err:
                    _MODEL_COOLDOWN_UNTIL[candidate] = time.time() + 600.0
                    print(f"   [Mô hình {candidate} không khả dụng] Chuyển mô hình dự phòng...")
                    break
                else:
                    raise e
        if m_idx < len(candidate_models) - 1:
            print(f"   -> Tự động chuyển sang mô hình dự phòng: {candidate_models[m_idx + 1]}")

    raise RuntimeError(
        f"Đã thử qua các mô hình nhưng máy chủ Google vẫn quá tải ({last_error}). Vui lòng thử lại sau ít phút."
    )


def search_sgk(query, lop=None, top_k=5):
    """Truy vấn ngữ nghĩa trên kho vector Sách giáo khoa PDF (ChromaDB)."""
    total = sgk_col.count()
    if total == 0:
        return []
    n_res = min(int(top_k), total)
    q_vec = embed_model.encode([str(query)]).tolist()
    query_kwargs = {
        "query_embeddings": q_vec,
        "n_results": n_res,
        "include": ["documents", "metadatas", "distances"],
    }
    if lop is not None and int(lop) in (6, 7, 8, 9, 10, 11, 12):
        query_kwargs["where"] = {"lop": int(lop)}

    res = sgk_col.query(**query_kwargs)
    if not res["documents"] or not res["documents"][0]:
        query_kwargs.pop("where", None)
        res = sgk_col.query(**query_kwargs)

    items = []
    docs = res["documents"][0] if res["documents"] else []
    metas = res["metadatas"][0] if res["metadatas"] else []
    dists = res["distances"][0] if res.get("distances") else [0.0] * len(docs)
    for doc, meta, dist in zip(docs, metas, dists):
        sim_pct = round(max(0.0, min(100.0, (1.0 / (1.0 + float(dist) / 10.0)) * 100.0)), 1)
        items.append({
            "source": meta.get("source", ""),
            "page": int(meta.get("page", 0)),
            "lop": int(meta.get("lop", 0)),
            "text": doc,
            "distance": round(float(dist), 4),
            "relevance_pct": sim_pct,
        })
    return items


def search_kb(query, lop=None, top_k=3):
    """Truy vấn ngữ nghĩa trên kho 530 mẫu câu hỏi chuẩn ViVQA."""
    total = kb_col.count()
    if total == 0:
        return []
    n_res = min(int(top_k), total)
    q_vec = embed_model.encode([str(query)]).tolist()
    query_kwargs = {
        "query_embeddings": q_vec,
        "n_results": n_res,
        "include": ["documents", "metadatas", "distances"],
    }
    if lop is not None and int(lop) in (6, 7, 8, 9, 10, 11, 12):
        query_kwargs["where"] = {"lop": int(lop)}

    res = kb_col.query(**query_kwargs)
    if not res["metadatas"] or not res["metadatas"][0]:
        query_kwargs.pop("where", None)
        res = kb_col.query(**query_kwargs)

    items = []
    metas = res["metadatas"][0] if res["metadatas"] else []
    dists = res["distances"][0] if res.get("distances") else [0.0] * len(metas)
    for meta, dist in zip(metas, dists):
        stt = str(meta.get("stt", ""))
        options_str = _KB_OPTIONS_MAP.get(stt, "")
        if not options_str:
            parts = []
            for k, lbl in [("phuong_an_a", "A"), ("phuong_an_b", "B"), ("phuong_an_c", "C"), ("phuong_an_d", "D")]:
                val = str(meta.get(k, "")).strip()
                if val:
                    parts.append(f"{lbl}. {val}")
            options_str = " | ".join(parts)
        sim_pct = round(max(0.0, min(100.0, (1.0 / (1.0 + float(dist) / 10.0)) * 100.0)), 1)
        items.append({
            "stt": stt,
            "lop": int(meta.get("lop", 0)),
            "vung_crop": meta.get("vung_crop", ""),
            "cau_hoi": meta.get("cau_hoi", ""),
            "cac_phuong_an": options_str,
            "dap_an_dung": meta.get("dap_an_dung", ""),
            "giai_thich": meta.get("giai_thich", ""),
            "distance": round(float(dist), 4),
            "relevance_pct": sim_pct,
        })
    return items


def cosine_sim_pct(text1, text2):
    """Tính độ tương đồng ngữ nghĩa (0-100%) bằng mô hình nhúng tiếng Việt."""
    t1, t2 = str(text1).strip(), str(text2).strip()
    if not t1 or not t2:
        return 0.0
    vecs = embed_model.encode([t1, t2], normalize_embeddings=True)
    score = float(np.dot(vecs[0], vecs[1]))
    return round(max(0.0, score) * 100, 2)


def token_f1_pct(pred, ref):
    """Tính điểm trùng khớp từ khóa (Token F1 %) giữa câu AI sinh và câu chuẩn."""
    p_tokens = re.findall(r"\w+", str(pred).lower())
    r_tokens = re.findall(r"\w+", str(ref).lower())
    if not p_tokens or not r_tokens:
        return 0.0
    common = set(p_tokens) & set(r_tokens)
    if not common:
        return 0.0
    prec = sum(min(p_tokens.count(w), r_tokens.count(w)) for w in common) / len(p_tokens)
    rec = sum(min(p_tokens.count(w), r_tokens.count(w)) for w in common) / len(r_tokens)
    if prec + rec == 0:
        return 0.0
    return round((2 * prec * rec / (prec + rec)) * 100, 2)


def has_valid_citation(citation_text):
    """Kiểm tra câu hỏi có trích dẫn cụ thể tên sách SGK và số trang hay không."""
    txt = str(citation_text).lower()
    has_book = any(k in txt for k in ["sgk", "sinh_hoc", "khtn", "sinh học", "khoa học tự nhiên"])
    has_page = bool(re.search(r"(trang|tr\.|p\.)\s*\d+", txt))
    return 100.0 if (has_book and has_page) else 0.0


def compute_eval_metrics(ai_mcq, gt_q, gt_a):
    """Tính nhanh toàn bộ 4 chỉ số đánh giá (giống step4_evaluate.py) cho 1 câu hỏi."""
    ai_q = ai_mcq.get("cau_hoi", "")
    ai_a = ai_mcq.get("dap_an_dung", "")
    ai_cite = ai_mcq.get("nguon_trich_dan", "")
    return {
        "q_sim": cosine_sim_pct(ai_q, gt_q),
        "a_sim": cosine_sim_pct(ai_a, gt_a),
        "token_f1": token_f1_pct(ai_q, gt_q),
        "citation_ok": has_valid_citation(ai_cite),
    }


def render_pdf_page_image(pdf_filename, page_number, dpi=140):
    """Render một trang cụ thể trong SGK PDF thành ảnh PIL bằng PyMuPDF."""
    pdf_path = os.path.join(BASE_DIR, "data", "SGK_PDF", os.path.basename(str(pdf_filename)))
    if not os.path.isfile(pdf_path):
        return None
    doc = pymupdf.open(pdf_path)
    try:
        idx = int(page_number) - 1
        if idx < 0 or idx >= len(doc):
            return None
        page = doc.load_page(idx)
        mat = pymupdf.Matrix(dpi / 72.0, dpi / 72.0)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    finally:
        doc.close()


def get_system_status():
    """Trả về thông số trạng thái tổng thể của hệ thống Multimodal RAG."""
    pdf_dir = os.path.join(BASE_DIR, "data", "SGK_PDF")
    pdf_files = sorted([f for f in os.listdir(pdf_dir) if f.lower().endswith(".pdf")]) if os.path.isdir(pdf_dir) else []
    return {
        "device": device.upper(),
        "gpu_info": gpu_info,
        "default_model": MODEL_NAME,
        "available_models": FALLBACK_MODELS,
        "api_key_configured": bool(get_effective_api_key()),
        "sgk_chunks": sgk_col.count(),
        "kb_samples": kb_col.count(),
        "pdf_files": pdf_files,
        "embed_model_name": "paraphrase-multilingual-MiniLM-L12-v2",
    }


def generate_biology_mcq_detailed(
    img_path,
    crop_paths,
    lop,
    use_crops=True,
    use_rag=True,
    top_k_sgk=3,
    top_k_kb=2,
    temperature=0.1,
    difficulty="Tự động",
    custom_instruction="",
    model_name=None,
    api_key=None,
):
    """Luồng Multimodal RAG 3 nhịp hoàn chỉnh trả về đầy đủ chi tiết phục vụ giao diện Web."""
    t_start = time.perf_counter()

    contents_vision = [load_image_safe(img_path)]
    loaded_crops = 0
    if use_crops and crop_paths:
        for cp in crop_paths[:4]:
            if os.path.isfile(cp):
                contents_vision.append(load_image_safe(cp))
                loaded_crops += 1

    # --- NHỊP 1: PHÂN TÍCH HÌNH ẢNH (IMAGE + CROP) ---
    t1 = time.perf_counter()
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

    vision_res, used_model_v = generate_with_retry(
        contents=[vision_prompt] + contents_vision,
        config=types.GenerateContentConfig(temperature=float(temperature)),
        model_name=model_name,
        api_key=api_key,
    )
    visual_keywords = vision_res.text.strip()
    vision_s = round(time.perf_counter() - t1, 2)

    # --- NHỊP 2: TRA CỨU TRI THỨC OFFLINE (SGK + MẪU CHUẨN) ---
    t2 = time.perf_counter()
    sgk_items = []
    kb_items = []
    sgk_context = "Không sử dụng tài liệu sách giáo khoa."
    fewshot_context = "Không sử dụng ví dụ mẫu."

    if use_rag:
        sgk_items = search_sgk(visual_keywords, lop=int(lop), top_k=int(top_k_sgk))
        if sgk_items:
            sgk_context = "\n".join(
                f"[{it['source']} - Trang {it['page']}]: {it['text']}" for it in sgk_items
            )

        kb_items = search_kb(visual_keywords, lop=None, top_k=int(top_k_kb))
        if kb_items:
            kb_lines = []
            for it in kb_items:
                kb_lines.append(
                    f"- Câu mẫu (Lớp {it['lop']}): {it['cau_hoi']} | "
                    f"Các phương án: {it['cac_phuong_an']} -> Đáp án: {it['dap_an_dung']}"
                )
            fewshot_context = "\n".join(kb_lines)
    retrieval_s = round(time.perf_counter() - t2, 2)

    # --- NHỊP 3: SINH CÂU HỎI TRẮC NGHIỆM CÓ KIỂM SOÁT ---
    t3 = time.perf_counter()
    extra_rules = ""
    if difficulty and difficulty != "Tự động":
        extra_rules += f"\n4. Mức độ nhận thức câu hỏi: {difficulty} (theo thang tư duy sư phạm Sinh học)."
    if custom_instruction and custom_instruction.strip():
        extra_rules += f"\n5. Yêu cầu bổ sung từ giáo viên: {custom_instruction.strip()}"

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
3. Trả về đúng định dạng JSON sau (không thêm văn bản thừa):{extra_rules}
{{
  "cau_hoi": "...",
  "phuong_an_a": "...",
  "phuong_an_b": "...",
  "phuong_an_c": "...",
  "phuong_an_d": "...",
  "dap_an_dung": "Ghi rõ chữ cái A/B/C/D kèm nội dung đáp án đúng",
  "giai_thich": "...",
  "nguon_trich_dan": "Tên file PDF và số trang cụ thể (ví dụ: SGK_Sinh_Hoc_11.pdf - Trang 45)",
  "muc_do_nhan_thuc": "Nhận biết / Thông hiểu / Vận dụng"
}}"""

    final_res, used_model_g = generate_with_retry(
        contents=[gen_prompt] + contents_vision,
        config=types.GenerateContentConfig(
            temperature=float(temperature),
            response_mime_type="application/json",
        ),
        model_name=used_model_v,
        api_key=api_key,
    )
    mcq = _extract_json(final_res.text)
    generation_s = round(time.perf_counter() - t3, 2)
    total_s = round(time.perf_counter() - t_start, 2)

    return {
        "mcq": mcq,
        "visual_keywords": visual_keywords,
        "sgk_context": sgk_context,
        "sgk_items": sgk_items,
        "kb_items": kb_items,
        "used_model": used_model_g,
        "loaded_crops": loaded_crops,
        "timing": {
            "vision_s": vision_s,
            "retrieval_s": retrieval_s,
            "generation_s": generation_s,
            "total_s": total_s,
        },
    }


def generate_biology_mcq(img_path, crop_paths, lop, use_crops=True, use_rag=True):
    """Hàm tương thích chuẩn (trả về tuple 3 phần tử cho step4_evaluate.py)."""
    res = generate_biology_mcq_detailed(
        img_path=img_path,
        crop_paths=crop_paths,
        lop=lop,
        use_crops=use_crops,
        use_rag=use_rag,
    )
    return res["mcq"], res["visual_keywords"], res["sgk_context"]


if __name__ == "__main__":
    test_df = pd.read_csv(os.path.join(BASE_DIR, "outputs", "vivqa_test_20pct.csv")).fillna("")
    col_cauhoi = find_col(test_df, ["câu hỏi"])
    col_dapan = find_col(test_df, ["đáp án đúng", "đáp án"])

    sample = test_df[(test_df["Lớp"] == 11) & (test_df["num_crops"] > 0)].iloc[0]
    img_full = os.path.join(BASE_DIR, str(sample["local_img_path"]))
    crop_list = [os.path.join(BASE_DIR, p) for p in str(sample["local_crop_paths"]).split(";") if p]

    print(f"=== CHẠY THỬ MULTIMODAL RAG TRÊN MẪU KIỂM THỬ STT{sample['STT']} (LỚP {sample['Lớp']}) ===")
    print(f"- Ảnh gốc: {sample['local_img_path']}")
    print(f"- Số ảnh Crop đi kèm: {len(crop_list)} mảnh\n")

    detail = generate_biology_mcq_detailed(
        img_path=img_full,
        crop_paths=crop_list,
        lop=int(sample["Lớp"]),
    )
    kq_ai = detail["mcq"]
    nhan_dien_anh = detail["visual_keywords"]
    nguon_sgk = detail["sgk_context"]

    print(f"- Mô hình phục vụ: {detail['used_model']} | Tổng thời gian: {detail['timing']['total_s']}s\n")
    print("1. AI NHÌN THẤY GÌ TRÊN ẢNH & CROP:")
    print(nhan_dien_anh[:350] + "...\n")

    print("2. ĐOẠN SÁCH GIÁO KHOA TRA ĐƯỢC:")
    print(nguon_sgk[:400] + "...\n")

    print("3. CÂU HỎI TRẮC NGHIỆM DO AI TỰ SINH RA:")
    print(json.dumps(kq_ai, ensure_ascii=False, indent=2))

    if col_cauhoi:
        print("\n4. ĐỐI CHIẾU VỚI CÂU HỎI GỐC NHÓM ĐÃ SOẠN TRONG EXCEL:")
        print(f"- Câu hỏi gốc: {sample[col_cauhoi]}")
        if col_dapan:
            print(f"- Đáp án gốc:  {sample[col_dapan]}")
        metrics = compute_eval_metrics(kq_ai, sample[col_cauhoi], sample[col_dapan] if col_dapan else "")
        print(f"- Chỉ số đối chiếu: {metrics}")
