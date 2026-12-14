import os
import re

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
import pandas as pd
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 1. Tự động nhận diện GPU rời (nếu có) hoặc chạy CPU ổn định
device = "cuda" if torch.cuda.is_available() else "cpu"
gpu_info = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
print(f"=== KHỞI TẠO MÔ HÌNH OFFLINE TRÊN THIẾT BỊ: {device.upper()} ({gpu_info}) ===")

embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device=device)

# 2. Khởi tạo kho lưu trữ vector ChromaDB trên ổ cứng
chroma_dir = os.path.join(BASE_DIR, "chroma_db")
os.makedirs(chroma_dir, exist_ok=True)
chroma_client = chromadb.PersistentClient(path=chroma_dir)

for col_name in ["sgk_sinh_hoc_local", "vivqa_kb_530_local"]:
    try:
        chroma_client.delete_collection(name=col_name)
    except Exception:
        pass

sgk_col = chroma_client.create_collection(name="sgk_sinh_hoc_local")
kb_col = chroma_client.create_collection(name="vivqa_kb_530_local")


def chunk_text(text, chunk_size=1200, overlap=150):
    """Chia văn bản dài thành các đoạn nhỏ có gối đầu để không đứt ý."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return chunks


def detect_grade(filename):
    """Tự động nhận diện khối lớp (6-12) từ tên file PDF."""
    match = re.search(r"(10|11|12|6|7|8|9)", filename)
    return int(match.group(1)) if match else 0


def find_col(df, keywords):
    """Tự động dò đúng tên cột trong file Excel/CSV của nhóm."""
    for col in df.columns:
        col_lower = str(col).lower().strip()
        if any(kw in col_lower for kw in keywords):
            return col
    return None


def parse_combined_options(options_text):
    """Tách chuỗi 'A. ...; B. ...; C. ...; D. ...' thành 4 phương án riêng biệt."""
    res = {"A": "", "B": "", "C": "", "D": ""}
    txt = str(options_text or "").strip()
    if not txt:
        return res
    pattern = re.compile(r"(?:^|[;\n])\s*([A-D])\.\s*(.*?)(?=(?:[;\n]\s*[A-D]\.)|$)", flags=re.DOTALL)
    for letter, content in pattern.findall(txt):
        res[letter.upper()] = content.strip()
    return res


# ==========================================================
# PHẦN A: NẠP TOÀN BỘ SÁCH GIÁO KHOA PDF VÀO CHROMADB
# ==========================================================
print("\n=== BƯỚC 2A: MÃ HÓA VÀ LƯU SÁCH GIÁO KHOA PDF ===")
pdf_dir = os.path.join(BASE_DIR, "data", "SGK_PDF")
pdf_files = [f for f in sorted(os.listdir(pdf_dir)) if f.lower().endswith(".pdf")]

sgk_ids, sgk_docs, sgk_metas = [], [], []
for pdf_name in pdf_files:
    reader = PdfReader(os.path.join(pdf_dir, pdf_name))
    grade = detect_grade(pdf_name)
    for page_idx, page in enumerate(reader.pages, start=1):
        if page_idx <= 3:
            continue
        for c_idx, chunk in enumerate(chunk_text(page.extract_text() or "")):
            sgk_ids.append(f"{pdf_name}_p{page_idx}_c{c_idx}")
            sgk_docs.append(chunk)
            sgk_metas.append({
                "source": str(pdf_name),
                "page": int(page_idx),
                "lop": int(grade),
            })

sgk_embeddings = embed_model.encode(
    sgk_docs, batch_size=128, show_progress_bar=True
).tolist()

for i in range(0, len(sgk_docs), 500):
    sgk_col.add(
        ids=sgk_ids[i:i + 500],
        documents=sgk_docs[i:i + 500],
        embeddings=sgk_embeddings[i:i + 500],
        metadatas=sgk_metas[i:i + 500],
    )
print(f"=> Đã lưu xong {sgk_col.count()} đoạn kiến thức SGK vào ổ cứng!")

# ==========================================================
# PHẦN B: NẠP 530 MẪU CHUẨN VIVQA (TẬP TRAIN 80%)
# ==========================================================
print("\n=== BƯỚC 2B: MÃ HÓA VÀ LƯU 530 MẪU CHUẨN VIVQA ===")
kb_csv_path = os.path.join(BASE_DIR, "outputs", "vivqa_kb_80pct.csv")
kb_df = pd.read_csv(kb_csv_path).fillna("")

col_vung = find_col(kb_df, ["vùng", "đối tượng"])
col_cauhoi = find_col(kb_df, ["câu hỏi"])
col_cac_pa = find_col(kb_df, ["các phương án"])
col_a = find_col(kb_df, ["phương án a", "lựa chọn a", "đáp án a"])
col_b = find_col(kb_df, ["phương án b", "lựa chọn b", "đáp án b"])
col_c = find_col(kb_df, ["phương án c", "lựa chọn c", "đáp án c"])
col_d = find_col(kb_df, ["phương án d", "lựa chọn d", "đáp án d"])
col_dapan = find_col(kb_df, ["đáp án đúng", "đáp án"])
col_giaithich = find_col(kb_df, ["giải thích"])

kb_ids, kb_docs, kb_metas = [], [], []
for _, row in kb_df.iterrows():
    stt = str(row["STT"])
    lop = int(row["Lớp"]) if str(row["Lớp"]).isdigit() else 0
    vung = str(row[col_vung]) if col_vung else ""
    cau_hoi = str(row[col_cauhoi]) if col_cauhoi else ""
    dap_an = str(row[col_dapan]) if col_dapan else ""
    giai_thich = str(row[col_giaithich]) if col_giaithich else ""

    parsed_opts = parse_combined_options(row[col_cac_pa]) if col_cac_pa else {"A": "", "B": "", "C": "", "D": ""}
    pa_a = str(row[col_a])[:300] if col_a else parsed_opts["A"][:300]
    pa_b = str(row[col_b])[:300] if col_b else parsed_opts["B"][:300]
    pa_c = str(row[col_c])[:300] if col_c else parsed_opts["C"][:300]
    pa_d = str(row[col_d])[:300] if col_d else parsed_opts["D"][:300]

    text = (
        f"Sinh học lớp {lop}. Vùng cắt: {vung}. "
        f"Câu hỏi: {cau_hoi} Đáp án: {dap_an}. Giải thích: {giai_thich}"
    )
    kb_ids.append(f"STT_{stt}")
    kb_docs.append(text)
    kb_metas.append({
        "stt": stt,
        "lop": lop,
        "vung_crop": vung[:500],
        "cau_hoi": cau_hoi[:500],
        "phuong_an_a": pa_a,
        "phuong_an_b": pa_b,
        "phuong_an_c": pa_c,
        "phuong_an_d": pa_d,
        "dap_an_dung": dap_an[:300],
        "giai_thich": giai_thich[:500],
    })

kb_embeddings = embed_model.encode(
    kb_docs, batch_size=128, show_progress_bar=True
).tolist()

for i in range(0, len(kb_docs), 500):
    kb_col.add(
        ids=kb_ids[i:i + 500],
        documents=kb_docs[i:i + 500],
        embeddings=kb_embeddings[i:i + 500],
        metadatas=kb_metas[i:i + 500],
    )
print(f"=> Đã lưu xong {kb_col.count()} mẫu chuẩn ViVQA vào ổ cứng!")

# ==========================================================
# PHẦN C: KIỂM TRA TÌM KIẾM TIẾNG VIỆT OFFLINE
# ==========================================================
print("\n=== KIỂM TRA TÌM KIẾM TIẾNG VIỆT OFFLINE ===")
q_vec = embed_model.encode(["lá cây thiếu nguyên tố khoáng chuyển màu tím sẫm"]).tolist()
res_sgk = sgk_col.query(query_embeddings=q_vec, n_results=1)
res_kb = kb_col.query(query_embeddings=q_vec, n_results=1)

print(f"- SGK tìm được ({res_sgk['metadatas'][0][0]['source']} - Trang {res_sgk['metadatas'][0][0]['page']}):")
print(" ", res_sgk["documents"][0][0][:220] + "...")
print("- Mẫu chuẩn tìm được:", res_kb["metadatas"][0][0]["cau_hoi"])
