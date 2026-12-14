import os
import sys
import re
import time
import numpy as np
import pandas as pd

# Cho phép import trực tiếp hàm từ step3_rag_generate.py
sys.path.append(os.path.join(os.path.dirname(__file__)))
from step3_rag_generate import generate_biology_mcq, embed_model

# Cấu hình số mẫu kiểm thử mỗi lớp (5 mẫu/lớp x 7 lớp = 35 mẫu; đặt None để chạy toàn bộ 133 mẫu)
SAMPLES_PER_GRADE = 5
CHECKPOINT_FILE = "outputs/eval_3_scenarios_raw.csv"
REPORT_EXCEL = "outputs/Bao_Cao_Thuc_Nghiem_3_Kich_Ban.xlsx"

def find_col_priority(df, keywords):
    """Dò cột theo đúng thứ tự ưu tiên từ khóa."""
    for kw in keywords:
        for col in df.columns:
            if kw in str(col).lower().strip():
                return col
    return None

def cosine_sim_pct(text1, text2):
    """Tính độ tương đồng ngữ nghĩa (0-100%) bằng mô hình tiếng Việt trên RTX 3050."""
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

if __name__ == "__main__":
    test_df = pd.read_csv("outputs/vivqa_test_20pct.csv").fillna("")
    col_cauhoi = find_col_priority(test_df, ["câu hỏi"])
    col_dapan = find_col_priority(test_df, ["đáp án đúng", "đáp án"])

    # Lọc các mẫu có ảnh Crop trong tập kiểm thử 20% và giữ nguyên đầy đủ mọi cột
    valid_test = test_df[test_df["num_crops"] > 0].copy()
    if SAMPLES_PER_GRADE is not None:
        eval_df = pd.concat(
            [
                g.sample(n=min(len(g), SAMPLES_PER_GRADE), random_state=42)
                for _, g in valid_test.groupby("Lớp")
            ],
            ignore_index=True,
        )
    else:
        eval_df = valid_test.reset_index(drop=True)

    print(f"=== BẮT ĐẦU THỰC NGHIỆM ĐỐI CHỨNG 3 KỊCH BẢN TRÊN {len(eval_df)} MẪU KIỂM THỬ ===")

    # Nạp tiến độ đã lưu nếu chạy tiếp từ lần trước
    if os.path.exists(CHECKPOINT_FILE):
        results_df = pd.read_csv(CHECKPOINT_FILE)
        done_keys = set(zip(results_df["STT"].astype(str), results_df["Kich_ban"]))
        records = results_df.to_dict("records")
        print(f"-> Đã tìm thấy {len(records)} kết quả lưu sẵn, tiếp tục chạy phần còn lại...")
    else:
        done_keys = set()
        records = []

    scenarios = [
        ("1. Chỉ ảnh Image (Baseline 1)", False, False),
        ("2. Image + SGK PDF (Baseline 2)", False, True),
        ("3. Image + Crop + SGK + Mẫu (Đề xuất)", True, True),
    ]

    for idx, row in eval_df.iterrows():
        stt = str(row["STT"])
        lop = int(row["Lớp"])
        img_path = row["local_img_path"]
        crop_list = [p for p in str(row["local_crop_paths"]).split(";") if p]
        gt_q = str(row[col_cauhoi]) if col_cauhoi else ""
        gt_a = str(row[col_dapan]) if col_dapan else ""

        print(f"\n[{idx + 1}/{len(eval_df)}] Đang đánh giá mẫu STT{stt} (Lớp {lop})...")

        for sc_name, use_crops, use_rag in scenarios:
            if (stt, sc_name) in done_keys:
                continue

            try:
                kq_ai, _, _ = generate_biology_mcq(
                    img_path=img_path,
                    crop_paths=crop_list,
                    lop=lop,
                    use_crops=use_crops,
                    use_rag=use_rag,
                )
                ai_q = kq_ai.get("cau_hoi", "")
                ai_a = kq_ai.get("dap_an_dung", "")
                ai_cite = kq_ai.get("nguon_trich_dan", "")

                q_sim = cosine_sim_pct(ai_q, gt_q)
                a_sim = cosine_sim_pct(ai_a, gt_a)
                f1 = token_f1_pct(ai_q, gt_q)
                cite_score = has_valid_citation(ai_cite)

                records.append({
                    "STT": stt,
                    "Lớp": lop,
                    "Kich_ban": sc_name,
                    "Cau_hoi_goc": gt_q,
                    "Cau_hoi_AI": ai_q,
                    "Dap_an_goc": gt_a,
                    "Dap_an_AI": ai_a,
                    "Nguon_trich_dan": ai_cite,
                    "Tuong_dong_Cau_hoi_%": q_sim,
                    "Tuong_dong_Dap_an_%": a_sim,
                    "Trung_khop_Tu_khoa_F1_%": f1,
                    "Trich_dan_chuan_%": cite_score,
                })

                # Lưu cuốn chiếu ngay sau mỗi lần chạy để an toàn tuyệt đối
                pd.DataFrame(records).to_csv(CHECKPOINT_FILE, index=False, encoding="utf-8-sig")
                print(f"   + {sc_name}: Sim câu hỏi = {q_sim}% | Sim đáp án = {a_sim}%")

                # Nghỉ nhẹ 2.5s giữa các lượt gọi để tránh chạm giới hạn tốc độ
                time.sleep(2.5)

            except Exception as e:
                print(f"   ! Bỏ qua lỗi tại STT{stt} ({sc_name}): {e}")

    # Tổng hợp bảng so sánh trung bình cho Chương 4 báo cáo
    final_df = pd.DataFrame(records)
    summary_df = (
        final_df.groupby("Kich_ban", as_index=False)
        .agg(
            So_mau_danh_gia=("STT", "count"),
            Tuong_dong_Cau_hoi_TB=("Tuong_dong_Cau_hoi_%", "mean"),
            Tuong_dong_Dap_an_TB=("Tuong_dong_Dap_an_%", "mean"),
            Token_F1_TB=("Trung_khop_Tu_khoa_F1_%", "mean"),
            Ty_le_trich_dan_SGK=("Trich_dan_chuan_%", "mean"),
        )
        .round(2)
    )

    print("\n=====================================================================")
    print("BẢNG KẾT QUẢ THỰC NGHIỆM ĐỐI CHỨNG 3 KỊCH BẢN (DÙNG CHO CHƯƠNG 4)")
    print("=====================================================================")
    print(summary_df.to_string(index=False))

    with pd.ExcelWriter(REPORT_EXCEL, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Bang_Tong_Hop_3_Kich_Ban", index=False)
        final_df.to_excel(writer, sheet_name="Chi_Tiet_Tung_Cau", index=False)

    print(f"\n=> Đã xuất file báo cáo số liệu ra: {REPORT_EXCEL}")