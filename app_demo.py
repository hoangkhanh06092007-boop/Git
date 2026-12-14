import os
import io
import re
import sys
import time
import base64
import random
import hashlib
import tempfile
import threading
from collections import OrderedDict
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

import docx
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

sys.path.append(os.path.dirname(__file__))
from step3_rag_generate import generate_biology_mcq, find_col

st.set_page_config(
    page_title="Hệ thống Multimodal RAG Sinh học",
    page_icon="🧬",
    layout="wide",
)

# ==============================================================================
# 1. KHỞI TẠO BỘ NHỚ PHIÊN (SESSION STATE)
# ==============================================================================
default_states = {
    "quiz_score": {"correct": 0, "total": 0},
    "tab1_quiz": None,
    "tab1_sgk": "",
    "tab1_submitted": False,
    "tab1_active_id": None,
    "tab2_quiz": None,
    "tab2_sgk": "",
    "tab2_submitted": False,
    "tab2_active_file": None,
    "batch_exam_questions": [],
    "batch_exam_meta": {},
    "batch_quiz_submitted": False,
    "batch_submitted_answers": {},
    "batch_exam_id": 0,
    # Library & E-Book Reader states
    "lib_active_book": None,
    "lib_current_page": 1,
    "lib_spread_mode": "2 trang (Mở đôi)",
    "lib_zoom_pct": 100,
    "lib_fullscreen": False,
    "lib_cat_filter": "Tất cả",
    "lib_grade_filter": "Tất cả",
    "lib_page_quiz": None,
    "lib_page_sgk": "",
    "lib_page_quiz_num": None,
    # AI Tutor / Chatbot states
    "chat_messages": [],
    "chat_tutor_mode": "🎓 Gia sư giảng bài chi tiết",
    "chat_book_filter": "Tất cả SGK PDF (data/SGK_PDF)",
    "chat_pending_prompt": None,
    "chat_custom_api_key": "",
}
def _normalize_zoom_pct(val) -> int:
    """Chuẩn hóa giá trị mức thu phóng về số nguyên hợp lệ (tránh lỗi kiểu str từ phiên cũ)."""
    valid_zooms = (80, 100, 125, 150)
    if isinstance(val, (int, float)) and int(val) in valid_zooms:
        return int(val)
    if isinstance(val, str):
        s = val.strip().replace("%", "").strip()
        if s.isdigit() and int(s) in valid_zooms:
            return int(s)
    return 100


for k, v in default_states.items():
    if k not in st.session_state:
        st.session_state[k] = v

# Đảm bảo tương thích ngược nếu trình duyệt còn lưu session_state từ phiên bản cũ
st.session_state["lib_zoom_pct"] = _normalize_zoom_pct(st.session_state.get("lib_zoom_pct", 100))
if "reader_zoom_select" in st.session_state:
    st.session_state["reader_zoom_select"] = _normalize_zoom_pct(st.session_state["reader_zoom_select"])
if st.session_state.get("lib_spread_mode") not in ("2 trang (Mở đôi)", "1 trang"):
    st.session_state["lib_spread_mode"] = "2 trang (Mở đôi)"
try:
    st.session_state["lib_current_page"] = max(1, int(st.session_state.get("lib_current_page", 1)))
except (TypeError, ValueError):
    st.session_state["lib_current_page"] = 1

@st.cache_data
def load_test_data():
    return pd.read_csv("outputs/vivqa_test_20pct.csv").fillna("")


test_df = load_test_data()
col_cauhoi = find_col(test_df, ["câu hỏi"])
col_dapan = find_col(test_df, ["đáp án đúng", "đáp án"])
col_giaithich = find_col(test_df, ["giải thích"])


@st.cache_data(show_spinner=False)
def get_dataset_sidebar_stats():
    """Tính toán các thông số tổng quan của bộ dữ liệu, số vector chunks trong ChromaDB và phân bố khối lớp."""
    test_count = len(test_df)
    grades_list = sorted(int(g) for g in test_df["Lớp"].unique() if str(g).strip().isdigit())
    grade_range = f"Lớp {grades_list[0]}–{grades_list[-1]}" if len(grades_list) > 1 else (f"Lớp {grades_list[0]}" if grades_list else "6–12")

    # Phân bố số mẫu theo từng khối lớp trên tập Test 20%
    grade_dist = {}
    for g in grades_list:
        cnt = int((test_df["Lớp"].astype(str).str.strip() == str(g)).sum())
        grade_dist[f"Lớp {g}"] = cnt

    total_records = test_count
    train_count = 0
    for full_csv in [
        os.path.join("outputs", "vivqa_full.csv"),
        os.path.join("outputs", "vivqa_dataset.csv"),
        os.path.join("data", "vivqa_full.csv"),
    ]:
        if os.path.isfile(full_csv):
            try:
                total_records = len(pd.read_csv(full_csv))
                break
            except Exception:
                pass

    for train_csv in [
        os.path.join("outputs", "vivqa_train_80pct.csv"),
        os.path.join("data", "vivqa_train_80pct.csv"),
    ]:
        if os.path.isfile(train_csv):
            try:
                train_count = len(pd.read_csv(train_csv))
                if train_count > 0:
                    total_records = train_count + test_count
                break
            except Exception:
                pass

    if train_count == 0 and total_records == test_count and test_count > 0:
        total_records = round(test_count / 0.2)
        train_count = total_records - test_count

    crop_samples = 0
    if "local_crop_paths" in test_df.columns:
        crop_samples = int(test_df["local_crop_paths"].astype(str).str.strip().ne("").sum())

    pdf_count = 0
    lib_dir = os.path.join("data", "librarybook")
    if os.path.isdir(lib_dir):
        for r, _, fs in os.walk(lib_dir):
            pdf_count += sum(1 for fn in fs if fn.lower().endswith(".pdf"))

    # Tự động đọc tổng số vector chunks & số collection từ ChromaDB local
    chroma_chunks = 0
    chroma_collections = 0
    chroma_dirs = [
        "chroma_db",
        "vectordb",
        "vector_db",
        os.path.join("data", "chroma_db"),
        os.path.join("outputs", "chroma_db"),
        os.path.join("db", "chroma_db"),
    ]
    for c_dir in chroma_dirs:
        if os.path.isdir(c_dir):
            try:
                import chromadb
                client = chromadb.PersistentClient(path=c_dir)
                cols = client.list_collections()
                chroma_collections = len(cols)
                for col_obj in cols:
                    col_name = col_obj.name if hasattr(col_obj, "name") else str(col_obj)
                    chroma_chunks += client.get_collection(col_name).count()
                if chroma_chunks > 0 or chroma_collections > 0:
                    break
            except Exception:
                pass

    return {
        "total_records": total_records,
        "train_count": train_count,
        "test_count": test_count,
        "grade_range": grade_range,
        "num_grades": len(grades_list),
        "grade_dist": grade_dist,
        "crop_samples": crop_samples,
        "pdf_count": pdf_count,
        "chroma_chunks": chroma_chunks,
        "chroma_collections": chroma_collections,
    }


# ==============================================================================
# 2. THANH ĐIỀU HƯỚNG BÊN TRÁI (SIDEBAR): ĐỒNG HỒ, THÔNG SỐ DATA, VAI TRÒ & ĐIỂM
# ==============================================================================
# Giữ cố định cấu trúc cây widget phía trên st.tabs (không ẩn/hiện bằng if-else)
# để Streamlit không bị reset active tab về Tab 1 khi bật/tắt toàn màn hình.
with st.sidebar:
    # Đồng hồ ngày & giờ trực tiếp (cập nhật mỗi giây) - Tông sáng tinh tế hài hòa với Sidebar
    st.components.v1.html(
        """
        <style>
            * { box-sizing: border-box; margin: 0; padding: 0; }
            body {
                background: transparent;
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
                padding: 2px;
                overflow: hidden;
            }
            .clock-card {
                background: linear-gradient(145deg, #FFFFFF 0%, #F1F8F5 100%);
                border: 1px solid #D1E7DD;
                border-left: 4px solid #10B981;
                border-radius: 12px;
                padding: 12px 14px;
                box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
            }
            .clock-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 6px;
            }
            .clock-title {
                font-size: 11px;
                font-weight: 700;
                color: #475569;
                letter-spacing: 0.4px;
                text-transform: uppercase;
            }
            .live-badge {
                display: inline-flex;
                align-items: center;
                gap: 5px;
                font-size: 10px;
                font-weight: 700;
                color: #047857;
                background: #D1FAE5;
                padding: 2px 8px;
                border-radius: 999px;
            }
            .live-dot {
                width: 6px;
                height: 6px;
                background: #10B981;
                border-radius: 50%;
                animation: pulseDot 1.4s infinite ease-in-out;
            }
            @keyframes pulseDot {
                0%, 100% { opacity: 1; transform: scale(1); }
                50% { opacity: 0.35; transform: scale(0.8); }
            }
            .time-row {
                display: flex;
                align-items: baseline;
                gap: 2px;
                font-variant-numeric: tabular-nums;
                line-height: 1.1;
                margin-bottom: 6px;
            }
            .time-hm {
                font-size: 27px;
                font-weight: 800;
                color: #0F172A;
                letter-spacing: -0.5px;
            }
            .time-sec {
                font-size: 16px;
                font-weight: 700;
                color: #059669;
                margin-left: 2px;
            }
            .date-row {
                font-size: 12.5px;
                font-weight: 500;
                color: #475569;
                padding-top: 6px;
                border-top: 1px dashed #CBD5E1;
                display: flex;
                align-items: center;
                gap: 6px;
            }
        </style>
        <div class="clock-card">
            <div class="clock-header">
                <span class="clock-title">Thời gian hệ thống</span>
                <span class="live-badge"><span class="live-dot"></span>LIVE</span>
            </div>
            <div class="time-row">
                <span id="clock-hm" class="time-hm">--:--</span>
                <span id="clock-sec" class="time-sec">:--</span>
            </div>
            <div id="clock-date" class="date-row">Đang cập nhật lịch...</div>
        </div>
        <script>
        (function() {
            const days = ["Chủ Nhật", "Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy"];
            function pad(n) { return n < 10 ? "0" + n : "" + n; }
            function updateClock() {
                const now = new Date();
                const hmStr = pad(now.getHours()) + ":" + pad(now.getMinutes());
                const secStr = ":" + pad(now.getSeconds());
                const dateStr = days[now.getDay()] + ", " + pad(now.getDate()) + "/" + pad(now.getMonth() + 1) + "/" + now.getFullYear();
                const hmEl = document.getElementById("clock-hm");
                const secEl = document.getElementById("clock-sec");
                const dEl = document.getElementById("clock-date");
                if (hmEl) hmEl.textContent = hmStr;
                if (secEl) secEl.textContent = secStr;
                if (dEl) dEl.textContent = dateStr;
            }
            updateClock();
            setInterval(updateClock, 1000);
        })();
        </script>
        """,
        height=112,
    )

    st.markdown("## 🎯 Chế độ sử dụng")
    user_role = st.radio(
        "Chọn vai trò hiển thị (Tab 1 & Tab 2):",
        options=[
            "🎓 Học sinh (Tự luyện tập & Chấm điểm)",
            "👨‍🏫 Giáo viên (Xem ngay đáp án)",
        ],
        index=0,
        key="sidebar_user_role",
    )

    if "Học sinh" in user_role:
        st.divider()
        st.markdown("### 📊 Kết quả luyện tập (Tab 1 & 2)")
        score = st.session_state["quiz_score"]
        c1, c2 = st.columns(2)
        c1.metric("Số câu đúng", f"{score['correct']} / {score['total']}")
        accuracy = (score["correct"] / score["total"] * 100) if score["total"] > 0 else 0.0
        c2.metric("Tỷ lệ đúng", f"{accuracy:.0f}%")

        if st.button("🔄 Đặt lại điểm số", use_container_width=True):
            st.session_state["quiz_score"] = {"correct": 0, "total": 0}
            st.rerun()

    st.divider()
    st.markdown("### 🗄️ Thông số Bộ Dữ Liệu & Vector DB")
    ds_stats = get_dataset_sidebar_stats()
    d_col1, d_col2 = st.columns(2)
    d_col1.metric("Tổng mẫu (80/20)", f"{ds_stats['total_records']}")
    d_col2.metric("Tập Test 20%", f"{ds_stats['test_count']} mẫu")

    d_col3, d_col4 = st.columns(2)
    chunks_label = f"{ds_stats['chroma_chunks']:,}" if ds_stats["chroma_chunks"] > 0 else "Offline"
    d_col3.metric("Vector Chunks", chunks_label)
    d_col4.metric("Kho SGK PDF", f"{ds_stats['pdf_count']} quyển")

    if ds_stats["grade_dist"]:
        st.markdown("##### 📊 Phân bố mẫu theo khối lớp (Test 20%)")
        dist_df = pd.DataFrame({
            "Khối": list(ds_stats["grade_dist"].keys()),
            "Số mẫu": list(ds_stats["grade_dist"].values()),
        }).set_index("Khối")
        st.bar_chart(dist_df, height=165, use_container_width=True, color="#10B981")

    chroma_info = (
        f"{ds_stats['chroma_chunks']:,} chunks ({ds_stats['chroma_collections']} collections)"
        if ds_stats["chroma_chunks"] > 0
        else "ChromaDB Local (RTX 3050)"
    )
    st.caption(
        f"• **Bộ dữ liệu:** ViVQA-MMKG Sinh học ({ds_stats['grade_range']})\n"
        f"• **Train (80%):** {ds_stats['train_count']} mẫu | **Test (20%):** {ds_stats['test_count']} mẫu\n"
        f"• **Mẫu có ảnh Crop:** {ds_stats['crop_samples']}/{ds_stats['test_count']} mẫu test\n"
        f"• **ChromaDB:** {chroma_info}"
    )

st.title("🧬 HỆ THỐNG MULTIMODAL RAG TỰ ĐỘNG SINH CÂU HỎI TRẮC NGHIỆM SINH HỌC")
st.caption("Đồ án Khai phá dữ liệu | Kiến trúc lai: RTX 3050 Offline Vector Search (ChromaDB) + Gemini Vision")


# ==============================================================================
# 3. CÁC HÀM XỬ LÝ XÁO TRỘN ĐÁP ÁN, CẮT VÙNG ĐA GÓC NHÌN & XUẤT WORD / PDF
# ==============================================================================
def normalize_and_shuffle_mcq(raw_mcq: dict, do_shuffle: bool = True) -> dict:
    """Chuẩn hóa 4 phương án A/B/C/D và tùy chọn xáo trộn ngẫu nhiên thứ tự đáp án."""
    clean_texts = {}
    for letter in ["A", "B", "C", "D"]:
        raw_opt = str(raw_mcq.get(f"phuong_an_{letter.lower()}", "")).strip()
        if raw_opt.upper().startswith((f"{letter}.", f"{letter}:", f"{letter})")):
            body = raw_opt[2:].strip()
        else:
            body = raw_opt
        clean_texts[letter] = body

    raw_ans = str(raw_mcq.get("dap_an_dung", "")).strip()
    correct_letter = None
    if raw_ans:
        first_char = raw_ans[0].upper()
        if first_char in ["A", "B", "C", "D"] and (
            len(raw_ans) == 1 or raw_ans[1] in [".", ":", ")", " "]
        ):
            correct_letter = first_char
        else:
            for letter, body in clean_texts.items():
                if raw_ans.lower() == body.lower() or raw_ans.lower() in body.lower():
                    correct_letter = letter
                    break
    if correct_letter is None:
        correct_letter = "A"

    items = [
        {"text": clean_texts[ltr], "is_correct": (ltr == correct_letter)}
        for ltr in ["A", "B", "C", "D"]
    ]
    if do_shuffle:
        random.shuffle(items)

    new_letters = ["A", "B", "C", "D"]
    result = dict(raw_mcq)
    new_correct_letter = "A"
    for idx, ltr in enumerate(new_letters):
        result[f"phuong_an_{ltr.lower()}"] = items[idx]["text"]
        if items[idx]["is_correct"]:
            new_correct_letter = ltr

    result["dap_an_dung"] = new_correct_letter
    result["dap_an_day_du"] = f"{new_correct_letter}. {result[f'phuong_an_{new_correct_letter.lower()}']}"
    return result


def build_focus_crop_for_round(img_path: str, existing_crops: list, round_idx: int, temp_files: list):
    """Tạo vùng cắt trọng tâm khác nhau qua từng lượt sinh để tránh trùng lặp câu hỏi trên cùng 1 ảnh."""
    if existing_crops:
        chosen = existing_crops[round_idx % len(existing_crops)]
        return [chosen], True

    if round_idx == 0:
        return [], False

    try:
        im = Image.open(img_path).convert("RGB")
        w, h = im.size
        regions = [
            (0, 0, int(w * 0.65), int(h * 0.65)),
            (int(w * 0.35), 0, w, int(h * 0.65)),
            (0, int(h * 0.35), int(w * 0.65), h),
            (int(w * 0.35), int(h * 0.35), w, h),
            (int(w * 0.18), int(h * 0.18), int(w * 0.82), int(h * 0.82)),
        ]
        box = regions[(round_idx - 1) % len(regions)]
        cropped = im.crop(box)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
        cropped.save(tmp.name)
        tmp.close()
        temp_files.append(tmp.name)
        return [tmp.name], True
    except Exception:
        return [], False


def export_exam_to_docx(questions: list, meta: dict, include_images: bool = True) -> bytes:
    """Xuất bộ đề thi trắc nghiệm chuẩn chỉnh ra định dạng Word (.docx) bằng python-docx."""
    doc = Document()

    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.left_margin = Cm(2.0)
        section.right_margin = Cm(1.8)
        section.top_margin = Cm(1.8)
        section.bottom_margin = Cm(1.8)

        footer = section.footer
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr1 = fp.add_run(f"Mã đề {meta.get('ma_de', '101')} - Trang ")
        fr1.font.name = "Times New Roman"
        fr1.font.size = Pt(10.5)
        fldSimple = OxmlElement("w:fldSimple")
        fldSimple.set(qn("w:instr"), "PAGE")
        fp._p.append(fldSimple)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12.5)
    normal_style.paragraph_format.line_spacing = 1.25
    normal_style.paragraph_format.space_after = Pt(4)

    hdr_tbl = doc.add_table(rows=1, cols=2)
    hdr_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr_tbl.autofit = False
    hdr_tbl.columns[0].width = Cm(7.5)
    hdr_tbl.columns[1].width = Cm(9.7)

    tblPr = hdr_tbl._tbl.tblPr
    tblPr.append(parse_xml(f"""
        <w:tblBorders {nsdecls("w")}>
            <w:top w:val="none"/><w:bottom w:val="none"/>
            <w:left w:val="none"/><w:right w:val="none"/>
            <w:insideH w:val="none"/><w:insideV w:val="none"/>
        </w:tblBorders>
    """))

    c_left = hdr_tbl.rows[0].cells[0]
    p_left = c_left.paragraphs[0]
    p_left.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_dept = p_left.add_run(f"{meta.get('don_vi', 'SỞ GIÁO DỤC VÀ ĐÀO TẠO').upper()}\n")
    r_dept.font.name = "Times New Roman"
    r_dept.font.size = Pt(11.5)
    r_sch = p_left.add_run(f"{meta.get('ten_truong', 'TRƯỜNG THPT ...').upper()}\n")
    r_sch.font.name = "Times New Roman"
    r_sch.font.size = Pt(12)
    r_sch.font.bold = True
    r_line1 = p_left.add_run("———————————")
    r_line1.font.name = "Times New Roman"
    r_line1.font.size = Pt(11)

    c_right = hdr_tbl.rows[0].cells[1]
    p_right = c_right.paragraphs[0]
    p_right.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_exam = p_right.add_run(f"{meta.get('ten_ky_thi', 'ĐỀ KIỂM TRA ÔN TẬP CHƯƠNG').upper()}\n")
    r_exam.font.name = "Times New Roman"
    r_exam.font.size = Pt(12)
    r_exam.font.bold = True
    r_subj = p_right.add_run(f"Môn: SINH HỌC — Khối lớp: {meta.get('lop', '')}\n")
    r_subj.font.name = "Times New Roman"
    r_subj.font.size = Pt(12)
    r_subj.font.bold = True
    r_time = p_right.add_run(f"Thời gian làm bài: {meta.get('thoi_gian', 45)} phút (không kể thời gian phát đề)\n")
    r_time.font.name = "Times New Roman"
    r_time.font.size = Pt(11.5)
    r_time.font.italic = True
    r_code = p_right.add_run(f"Mã đề thi: {meta.get('ma_de', '101')}")
    r_code.font.name = "Times New Roman"
    r_code.font.size = Pt(11.5)
    r_code.font.bold = True

    p_sv = doc.add_paragraph()
    p_sv.paragraph_format.space_before = Pt(8)
    p_sv.paragraph_format.space_after = Pt(8)
    r_sv = p_sv.add_run(
        "Họ và tên học sinh: ....................................................................   "
        "Lớp: ................   Số báo danh: ................"
    )
    r_sv.font.name = "Times New Roman"
    r_sv.font.size = Pt(12)
    r_sv.font.bold = True
    pPr = p_sv._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="4" w:color="17365D"/></w:pBdr>'))

    p_sec1 = doc.add_paragraph()
    p_sec1.paragraph_format.space_before = Pt(6)
    p_sec1.paragraph_format.space_after = Pt(6)
    r_sec1 = p_sec1.add_run(f"PHẦN I. CÂU HỎI TRẮC NGHIỆM KHÁCH QUAN ({len(questions)} câu)")
    r_sec1.font.name = "Times New Roman"
    r_sec1.font.size = Pt(13)
    r_sec1.font.bold = True
    r_sec1.font.color.rgb = RGBColor(23, 54, 93)

    for idx, q in enumerate(questions, start=1):
        p_q = doc.add_paragraph()
        p_q.paragraph_format.space_before = Pt(5)
        p_q.paragraph_format.space_after = Pt(3)
        p_q.paragraph_format.keep_with_next = True
        rq_num = p_q.add_run(f"Câu {idx}: ")
        rq_num.font.name = "Times New Roman"
        rq_num.font.size = Pt(12.5)
        rq_num.font.bold = True
        rq_num.font.color.rgb = RGBColor(23, 54, 93)

        rq_txt = p_q.add_run(str(q.get("cau_hoi", "")).strip())
        rq_txt.font.name = "Times New Roman"
        rq_txt.font.size = Pt(12.5)

        img_file = q.get("img_path", "")
        if include_images and img_file and os.path.isfile(img_file):
            try:
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(2)
                p_img.paragraph_format.space_after = Pt(3)
                p_img.paragraph_format.keep_with_next = True
                run_img = p_img.add_run()
                run_img.add_picture(img_file, width=Cm(5.6))
            except Exception:
                pass

        for opt_ltr in ["A", "B", "C", "D"]:
            p_opt = doc.add_paragraph()
            p_opt.paragraph_format.left_indent = Cm(0.6)
            p_opt.paragraph_format.space_before = Pt(0)
            p_opt.paragraph_format.space_after = Pt(2)
            r_ltr = p_opt.add_run(f"{opt_ltr}. ")
            r_ltr.font.name = "Times New Roman"
            r_ltr.font.size = Pt(12)
            r_ltr.font.bold = True
            r_body = p_opt.add_run(str(q.get(f"phuong_an_{opt_ltr.lower()}", "")).strip())
            r_body.font.name = "Times New Roman"
            r_body.font.size = Pt(12)

    doc.add_page_break()

    p_sec2 = doc.add_paragraph()
    p_sec2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sec2.paragraph_format.space_before = Pt(4)
    p_sec2.paragraph_format.space_after = Pt(8)
    r_sec2 = p_sec2.add_run(f"PHẦN II. ĐÁP ÁN VÀ HƯỚNG DẪN GIẢI CHI TIẾT — MÃ ĐỀ {meta.get('ma_de', '101')}")
    r_sec2.font.name = "Times New Roman"
    r_sec2.font.size = Pt(13.5)
    r_sec2.font.bold = True
    r_sec2.font.color.rgb = RGBColor(23, 54, 93)

    p_sub_a = doc.add_paragraph()
    p_sub_a.paragraph_format.space_after = Pt(4)
    r_sub_a = p_sub_a.add_run("1. Bảng tra nhanh đáp án trắc nghiệm:")
    r_sub_a.font.name = "Times New Roman"
    r_sub_a.font.size = Pt(12.5)
    r_sub_a.font.bold = True

    cols_per_row = 10
    num_chunks = (len(questions) + cols_per_row - 1) // cols_per_row
    grid_tbl = doc.add_table(rows=num_chunks * 2, cols=cols_per_row + 1)
    grid_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    grid_tbl.autofit = False

    grid_tbl._tbl.tblPr.append(parse_xml(f"""
        <w:tblBorders {nsdecls("w")}>
            <w:top w:val="single" w:sz="6" w:space="0" w:color="17365D"/>
            <w:bottom w:val="single" w:sz="6" w:space="0" w:color="17365D"/>
            <w:left w:val="single" w:sz="6" w:space="0" w:color="17365D"/>
            <w:right w:val="single" w:sz="6" w:space="0" w:color="17365D"/>
            <w:insideH w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>
            <w:insideV w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>
        </w:tblBorders>
    """))

    for chunk_i in range(num_chunks):
        r_q_idx = chunk_i * 2
        r_a_idx = chunk_i * 2 + 1
        row_q = grid_tbl.rows[r_q_idx]
        row_a = grid_tbl.rows[r_a_idx]

        for r_obj, lbl in [(row_q, "Câu"), (row_a, "Đáp án")]:
            cell0 = r_obj.cells[0]
            cell0.width = Cm(2.0)
            cell0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if r_obj is row_q:
                cell0._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="17365D"/>'))
            p0 = cell0.paragraphs[0]
            p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p0.paragraph_format.space_after = Pt(0)
            run0 = p0.add_run(lbl)
            run0.font.name = "Times New Roman"
            run0.font.size = Pt(11)
            run0.font.bold = True
            if r_obj is row_q:
                run0.font.color.rgb = RGBColor(255, 255, 255)

        for c_i in range(cols_per_row):
            q_idx = chunk_i * cols_per_row + c_i
            cq = row_q.cells[c_i + 1]
            ca = row_a.cells[c_i + 1]
            cq.width = Cm(1.52)
            ca.width = Cm(1.52)
            cq._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="17365D"/>'))

            pq = cq.paragraphs[0]
            pq.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pq.paragraph_format.space_after = Pt(0)

            pa = ca.paragraphs[0]
            pa.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pa.paragraph_format.space_after = Pt(0)

            if q_idx < len(questions):
                rq = pq.add_run(str(q_idx + 1))
                rq.font.name = "Times New Roman"
                rq.font.size = Pt(11)
                rq.font.bold = True
                rq.font.color.rgb = RGBColor(255, 255, 255)

                ra = pa.add_run(str(questions[q_idx].get("dap_an_dung", "")))
                ra.font.name = "Times New Roman"
                ra.font.size = Pt(11.5)
                ra.font.bold = True
                ra.font.color.rgb = RGBColor(180, 30, 30)

    p_sub_b = doc.add_paragraph()
    p_sub_b.paragraph_format.space_before = Pt(10)
    p_sub_b.paragraph_format.space_after = Pt(4)
    p_sub_b.paragraph_format.keep_with_next = True
    r_sub_b = p_sub_b.add_run("2. Bảng đáp án kèm giải thích cơ chế và trích dẫn Sách giáo khoa:")
    r_sub_b.font.name = "Times New Roman"
    r_sub_b.font.size = Pt(12.5)
    r_sub_b.font.bold = True

    exp_tbl = doc.add_table(rows=len(questions) + 1, cols=4)
    exp_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    exp_tbl.autofit = False
    exp_tbl._tbl.tblPr.append(parse_xml(f"""
        <w:tblBorders {nsdecls("w")}>
            <w:top w:val="single" w:sz="6" w:space="0" w:color="17365D"/>
            <w:bottom w:val="single" w:sz="8" w:space="0" w:color="17365D"/>
            <w:left w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>
            <w:right w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>
            <w:insideH w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>
            <w:insideV w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/>
        </w:tblBorders>
    """))

    col_widths = [Cm(1.4), Cm(1.8), Cm(10.2), Cm(3.8)]
    headers = ["Câu", "Đáp án", "Hướng dẫn giải thích chi tiết", "Nguồn trích dẫn SGK"]

    hdr_row = exp_tbl.rows[0]
    hdr_row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        cell.width = col_widths[c_idx]
        cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="17365D"/>'))
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h_text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11)
        r.font.bold = True
        r.font.color.rgb = RGBColor(255, 255, 255)

    for idx, q in enumerate(questions, start=1):
        row = exp_tbl.rows[idx]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        vals = [
            str(idx),
            str(q.get("dap_an_dung", "")),
            str(q.get("giai_thich", "")).strip(),
            str(q.get("nguon_trich_dan", "")).strip(),
        ]
        for c_idx, val in enumerate(vals):
            cell = row.cells[c_idx]
            cell.width = col_widths[c_idx]
            if idx % 2 == 0:
                cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F4F7FA"/>'))
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx in [0, 1] else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(10.8)
            if c_idx in [0, 1]:
                r.font.bold = True
            if c_idx == 1:
                r.font.color.rgb = RGBColor(180, 30, 30)

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()


def export_exam_to_pdf(questions: list, meta: dict, include_images: bool = True):
    """Xuất bộ đề thi ra định dạng PDF tiếng Việt có dấu bằng thư viện reportlab."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.units import cm
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
            PageBreak, Image as RLImage, KeepTogether
        )
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
    except ImportError:
        return None, "Chưa cài thư viện reportlab. Chạy lệnh: pip install reportlab"

    font_candidates = [
        ("VNSerif", "C:/Windows/Fonts/times.ttf", "C:/Windows/Fonts/timesbd.ttf"),
        ("VNSans", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
        ("DejaVu", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"),
        ("DejaVuSans", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]
    font_reg, font_bold = "Helvetica", "Helvetica-Bold"
    for fname, reg_path, bold_path in font_candidates:
        if os.path.isfile(reg_path):
            pdfmetrics.registerFont(TTFont(fname, reg_path))
            font_reg = fname
            if os.path.isfile(bold_path):
                pdfmetrics.registerFont(TTFont(f"{fname}-Bold", bold_path))
                font_bold = f"{fname}-Bold"
            else:
                font_bold = fname
            break

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=1.8 * cm, rightMargin=1.8 * cm,
        topMargin=1.6 * cm, bottomMargin=1.6 * cm
    )

    styles = getSampleStyleSheet()
    st_center_bold = ParagraphStyle("CB", parent=styles["Normal"], fontName=font_bold, fontSize=11, alignment=1, leading=15)
    st_center = ParagraphStyle("CN", parent=styles["Normal"], fontName=font_reg, fontSize=10.5, alignment=1, leading=14)
    st_sec = ParagraphStyle("SEC", parent=styles["Normal"], fontName=font_bold, fontSize=12, textColor=colors.HexColor("#17365D"), spaceBefore=8, spaceAfter=6, leading=16)
    st_q = ParagraphStyle("Q", parent=styles["Normal"], fontName=font_reg, fontSize=11, spaceBefore=5, spaceAfter=2, leading=15)
    st_opt = ParagraphStyle("OPT", parent=styles["Normal"], fontName=font_reg, fontSize=10.8, leftIndent=14, spaceAfter=1.5, leading=14)
    st_tbl = ParagraphStyle("TBL", parent=styles["Normal"], fontName=font_reg, fontSize=9.5, leading=12.5)
    st_tbl_hdr = ParagraphStyle("TBLH", parent=styles["Normal"], fontName=font_bold, fontSize=9.8, textColor=colors.white, alignment=1, leading=13)

    def esc(t):
        return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    story = []

    hdr_data = [[
        Paragraph(f"{esc(meta.get('don_vi', 'SỞ GD&ĐT').upper())}<br/><b>{esc(meta.get('ten_truong', 'TRƯỜNG THPT ...').upper())}</b><br/>———————", st_center),
        Paragraph(
            f"<b>{esc(meta.get('ten_ky_thi', 'ĐỀ KIỂM TRA ÔN TẬP CHƯƠNG').upper())}</b><br/>"
            f"<b>Môn: SINH HỌC — Khối lớp: {esc(meta.get('lop', ''))}</b><br/>"
            f"Thời gian làm bài: {esc(meta.get('thoi_gian', 45))} phút | <b>Mã đề: {esc(meta.get('ma_de', '101'))}</b>",
            st_center
        ),
    ]]
    hdr_tbl = Table(hdr_data, colWidths=[7.5 * cm, 9.9 * cm])
    hdr_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(hdr_tbl)
    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>Họ và tên học sinh:</b> ...........................................................  <b>Lớp:</b> ............  <b>SBD:</b> ............", st_q))
    story.append(Spacer(1, 6))

    story.append(Paragraph(f"PHẦN I. CÂU HỎI TRẮC NGHIỆM KHÁCH QUAN ({len(questions)} câu)", st_sec))

    for idx, q in enumerate(questions, start=1):
        block = []
        block.append(Paragraph(f"<b>Câu {idx}:</b> {esc(q.get('cau_hoi', ''))}", st_q))
        img_file = q.get("img_path", "")
        if include_images and img_file and os.path.isfile(img_file):
            try:
                pil_im = Image.open(img_file)
                iw, ih = pil_im.size
                target_w = 5.4 * cm
                target_h = min(4.2 * cm, target_w * (ih / max(iw, 1)))
                rl_im = RLImage(img_file, width=target_w, height=target_h)
                rl_im.hAlign = "CENTER"
                block.append(Spacer(1, 3))
                block.append(rl_im)
                block.append(Spacer(1, 3))
            except Exception:
                pass
        for ltr in ["A", "B", "C", "D"]:
            block.append(Paragraph(f"<b>{ltr}.</b> {esc(q.get(f'phuong_an_{ltr.lower()}', ''))}", st_opt))
        story.append(KeepTogether(block))

    story.append(PageBreak())
    story.append(Paragraph(f"PHẦN II. BẢNG ĐÁP ÁN VÀ HƯỚNG DẪN GIẢI CHI TIẾT (MÃ ĐỀ {esc(meta.get('ma_de', '101'))})", st_center_bold))
    story.append(Spacer(1, 8))

    exp_rows = [[
        Paragraph("Câu", st_tbl_hdr),
        Paragraph("Đáp án", st_tbl_hdr),
        Paragraph("Hướng dẫn giải thích chi tiết", st_tbl_hdr),
        Paragraph("Nguồn SGK", st_tbl_hdr),
    ]]
    for idx, q in enumerate(questions, start=1):
        exp_rows.append([
            Paragraph(f"<b>{idx}</b>", ParagraphStyle("C", parent=st_tbl, alignment=1)),
            Paragraph(f"<b>{esc(q.get('dap_an_dung', ''))}</b>", ParagraphStyle("A", parent=st_tbl, alignment=1, textColor=colors.HexColor("#B41E1E"))),
            Paragraph(esc(q.get("giai_thich", "")), st_tbl),
            Paragraph(esc(q.get("nguon_trich_dan", "")), st_tbl),
        ])

    exp_tbl = Table(exp_rows, colWidths=[1.3 * cm, 1.7 * cm, 10.4 * cm, 4.0 * cm], repeatRows=1)
    exp_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BFBFBF")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F7FA")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(exp_tbl)

    doc.build(story)
    buf.seek(0)
    return buf.getvalue(), None


# ==============================================================================
# 4. HÀM HIỂN THỊ CÂU HỎI & CHẤM ĐIỂM TỨC THÌ (CHO TAB 1 & TAB 2)
# ==============================================================================
def render_quiz_interface(quiz_data: dict, sgk_context: str, role_mode: str, prefix: str):
    if not quiz_data:
        return

    norm = normalize_and_shuffle_mcq(quiz_data, do_shuffle=False)
    options_map = {
        ltr: f"{ltr}. {norm[f'phuong_an_{ltr.lower()}']}"
        for ltr in ["A", "B", "C", "D"]
    }
    options_list = [options_map["A"], options_map["B"], options_map["C"], options_map["D"]]
    correct_letter = norm["dap_an_dung"]
    correct_full_text = options_map[correct_letter]

    st.markdown(f"### ❓ {norm.get('cau_hoi', '')}")

    if "Giáo viên" in role_mode:
        for opt in options_list:
            if opt.startswith(f"{correct_letter}."):
                st.success(f"✅ **{opt}** *(Đáp án đúng)*")
            else:
                st.markdown(f"- {opt}")

        st.info(
            f"**Đáp án đúng:** {correct_full_text}\n\n"
            f"**Giải thích:** {norm.get('giai_thich', '')}\n\n"
            f"**Nguồn trích dẫn:** `{norm.get('nguon_trich_dan', '')}`"
        )

        with st.expander("🔍 Xem chi tiết đoạn Sách giáo khoa hệ thống đã truy xuất"):
            st.text(sgk_context)

    else:
        submitted_key = f"{prefix}_submitted"
        is_submitted = st.session_state[submitted_key]
        radio_key = f"{prefix}_radio_{hash(norm.get('cau_hoi', ''))}"

        user_choice = st.radio(
            "👉 Chọn một phương án trả lời của bạn:",
            options=options_list,
            index=None,
            disabled=is_submitted,
            key=radio_key,
        )

        btn_col1, btn_col2 = st.columns([1.2, 1])
        with btn_col1:
            submit_clicked = st.button(
                "📝 Nộp bài & Chấm điểm",
                type="primary",
                disabled=(user_choice is None or is_submitted),
                use_container_width=True,
                key=f"{prefix}_submit_btn",
            )
        with btn_col2:
            if is_submitted:
                if st.button("🔁 Làm lại câu này", use_container_width=True, key=f"{prefix}_retry_btn"):
                    st.session_state[submitted_key] = False
                    st.rerun()

        if submit_clicked and user_choice is not None:
            st.session_state[submitted_key] = True
            chosen_letter = user_choice[0]
            st.session_state["quiz_score"]["total"] += 1
            if chosen_letter == correct_letter:
                st.session_state["quiz_score"]["correct"] += 1
            st.rerun()

        if st.session_state[submitted_key] and user_choice is not None:
            chosen_letter = user_choice[0]
            if chosen_letter == correct_letter:
                st.success(f"🎉 **Chính xác!** Bạn đã chọn đúng: **{correct_full_text}**")
            else:
                st.error(
                    f"❌ **Chưa chính xác!** Bạn đã chọn **{user_choice}**, "
                    f"đáp án đúng phải là **{correct_full_text}**."
                )

            with st.container(border=True):
                st.markdown("##### 💡 Giải thích cơ chế & Nguồn kiến thức SGK")
                st.write(norm.get("giai_thich", ""))
                st.markdown(f"**Nguồn trích dẫn:** `{norm.get('nguon_trich_dan', '')}`")

            with st.expander("🔍 Xem chi tiết đoạn Sách giáo khoa hệ thống đã truy xuất"):
                st.text(sgk_context)


# ==============================================================================
# 5. HÀM HIỂN THỊ CHẾ ĐỘ QUIZ MODE CHO BỘ ĐỀ NHIỀU CÂU (TAB 3)
# ==============================================================================
def render_batch_quiz_mode(exam_qs: list, exam_meta: dict):
    exam_id = st.session_state["batch_exam_id"]
    is_submitted = st.session_state["batch_quiz_submitted"]
    saved_ans = st.session_state["batch_submitted_answers"]
    total_q = len(exam_qs)

    ctrl_c1, ctrl_c2 = st.columns([1.2, 2])
    with ctrl_c1:
        show_quiz_imgs = st.checkbox(
            "🖼️ Hiển thị hình ảnh sơ đồ kèm câu hỏi",
            value=True,
            key="batch_quiz_show_imgs",
        )

    review_filter = "📋 Tất cả câu hỏi"
    if is_submitted:
        with ctrl_c2:
            review_filter = st.radio(
                "Lọc xem lại bài làm:",
                options=[
                    "📋 Tất cả câu hỏi",
                    "❌ Chỉ câu làm sai / bỏ trống",
                    "✅ Chỉ câu làm đúng",
                ],
                horizontal=True,
                key="batch_quiz_review_filter",
            )

    if is_submitted:
        correct_cnt = sum(
            1 for i, q in enumerate(exam_qs, start=1)
            if saved_ans.get(i) == q.get("dap_an_dung")
        )
        unanswered_cnt = sum(
            1 for i in range(1, total_q + 1)
            if saved_ans.get(i) is None
        )
        wrong_cnt = total_q - correct_cnt - unanswered_cnt
        score_10 = (correct_cnt / total_q) * 10.0 if total_q > 0 else 0.0
        pct = (correct_cnt / total_q) * 100.0 if total_q > 0 else 0.0

        with st.container(border=True):
            st.markdown(
                f"### 🏆 KẾT QUẢ THI THỬ — MÃ ĐỀ {exam_meta.get('ma_de', '101')} "
                f"(Môn Sinh học Lớp {exam_meta.get('lop', '')})"
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Điểm số (Thang 10)", f"{score_10:.2f} điểm")
            m2.metric("Số câu đúng", f"{correct_cnt} / {total_q} ({pct:.0f}%)")
            m3.metric("Số câu làm sai", f"{wrong_cnt} câu")
            m4.metric("Câu bỏ trống", f"{unanswered_cnt} câu")

            if score_10 >= 8.0:
                st.success("🌟 Xuất sắc! Bạn nắm rất vững kiến thức và kỹ năng đọc hiểu sơ đồ Sinh học.")
            elif score_10 >= 5.0:
                st.info("👍 Đạt yêu cầu! Hãy lọc xem lại các câu làm sai bên dưới để củng cố kiến thức SGK.")
            else:
                st.warning("📖 Cần ôn tập thêm! Hãy đọc kỹ phần giải thích và số trang SGK gợi ý ở từng câu sai.")

            if st.button("🔁 Làm lại toàn bộ đề thi này", type="primary", use_container_width=True, key="batch_retake_btn"):
                st.session_state["batch_quiz_submitted"] = False
                st.session_state["batch_submitted_answers"] = {}
                st.session_state["batch_exam_id"] += 1
                st.rerun()

    current_choices = {}
    for idx, q in enumerate(exam_qs, start=1):
        correct_letter = str(q.get("dap_an_dung", "A")).strip().upper()
        opts_list = [
            f"A. {q.get('phuong_an_a', '')}",
            f"B. {q.get('phuong_an_b', '')}",
            f"C. {q.get('phuong_an_c', '')}",
            f"D. {q.get('phuong_an_d', '')}",
        ]
        correct_full = f"{correct_letter}. {q.get(f'phuong_an_{correct_letter.lower()}', '')}"

        if not is_submitted:
            with st.container(border=True):
                st.markdown(f"**Câu {idx}:** {q.get('cau_hoi', '')}")
                img_file = q.get("img_path", "")
                if show_quiz_imgs and img_file and os.path.isfile(img_file):
                    st.image(Image.open(img_file), width=360)

                choice = st.radio(
                    f"Chọn phương án cho Câu {idx}:",
                    options=opts_list,
                    index=None,
                    key=f"batch_q_{exam_id}_{idx}",
                    label_visibility="collapsed",
                )
                current_choices[idx] = choice[0] if choice is not None else None
        else:
            u_ans = saved_ans.get(idx)
            is_right = (u_ans == correct_letter)

            if "sai" in review_filter and is_right:
                continue
            if "đúng" in review_filter and not is_right:
                continue

            with st.container(border=True):
                st.markdown(f"**Câu {idx}:** {q.get('cau_hoi', '')}")
                img_file = q.get("img_path", "")
                if show_quiz_imgs and img_file and os.path.isfile(img_file):
                    st.image(Image.open(img_file), width=360)

                pre_idx = ["A", "B", "C", "D"].index(u_ans) if u_ans in ["A", "B", "C", "D"] else None
                st.radio(
                    f"Phương án đã chọn Câu {idx}:",
                    options=opts_list,
                    index=pre_idx,
                    disabled=True,
                    key=f"batch_q_done_{exam_id}_{idx}",
                    label_visibility="collapsed",
                )

                if is_right:
                    st.success(f"✅ **Chính xác!** Bạn đã chọn **{correct_full}**")
                elif u_ans is None:
                    st.warning(f"⚠️ **Chưa chọn đáp án.** Đáp án đúng là: **{correct_full}**")
                else:
                    st.error(
                        f"❌ **Chưa chính xác!** Bạn đã chọn **{u_ans}**, "
                        f"đáp án đúng phải là: **{correct_full}**"
                    )

                st.caption(
                    f"💡 **Giải thích:** {q.get('giai_thich', '')} | "
                    f"📚 **Nguồn SGK:** `{q.get('nguon_trich_dan', '')}`"
                )

    if not is_submitted:
        answered_now = sum(1 for v in current_choices.values() if v is not None)
        unanswered_now = total_q - answered_now
        st.info(
            f"📋 **Tiến độ làm bài:** Đã hoàn thành **{answered_now} / {total_q}** câu hỏi "
            f"(còn **{unanswered_now}** câu chưa chọn đáp án)."
        )
        if st.button(
            f"📝 Nộp bài thi & Chấm điểm toàn bộ ({answered_now}/{total_q} câu đã chọn)",
            type="primary",
            use_container_width=True,
            disabled=(answered_now == 0),
            key="batch_submit_all_btn",
        ):
            st.session_state["batch_submitted_answers"] = dict(current_choices)
            st.session_state["batch_quiz_submitted"] = True
            st.rerun()


# ==============================================================================
# 6. THƯ VIỆN SÁCH GIÁO KHOA & TRÌNH ĐỌC SÁCH ĐIỆN TỬ MỞ ĐÔI (TAB 4)
# ==============================================================================
LIBRARY_ROOT_DIR = os.path.join("data", "librarybook")
os.makedirs(LIBRARY_ROOT_DIR, exist_ok=True)


def _check_pdf_renderer():
    """Kiểm tra thư viện render trang PDF sang ảnh (PyMuPDF hoặc pypdfium2)."""
    try:
        import fitz  # PyMuPDF
        return "fitz"
    except ImportError:
        pass
    try:
        import pypdfium2
        return "pypdfium2"
    except ImportError:
        return None


def parse_biology_book_metadata(pdf_path: str) -> dict:
    """Tự động nhận diện tên sách, khối lớp (6-12), bộ sách và phân loại từ tên tệp PDF."""
    fname = os.path.basename(pdf_path)
    stem = os.path.splitext(fname)[0]
    norm_str = stem.lower().replace("_", " ").replace("-", " ")

    # Nhận diện khối lớp
    grade_num = None
    m_grade = re.search(r"(?:lop|lớp|sinh\s*hoc|sinh\s*học|khtn|sh)\s*(1[0-2]|[6-9])(?:\D|$)", norm_str)
    if not m_grade:
        m_grade = re.search(r"(?:\b)(1[0-2]|[6-9])(?:\b)", norm_str)
    if m_grade:
        grade_num = int(m_grade.group(1))
    grade_label = f"Lớp {grade_num}" if grade_num else "Khác"

    # Nhận diện phân loại sách
    if any(k in norm_str for k in ["sgv", "giao vien", "giáo viên"]):
        category = "Sách giáo viên"
    elif any(k in norm_str for k in ["chuyen de", "chuyên đề", "cdht"]):
        category = "Sách chuyên đề"
    elif any(k in norm_str for k in ["sbt", "bai tap", "bài tập"]):
        category = "Sách bài tập"
    else:
        category = "Sách học sinh"

    # Nhận diện bộ sách
    if "kntt" in norm_str or "ket noi" in norm_str or "kết nối" in norm_str:
        series = "Kết nối tri thức với cuộc sống"
    elif "ctst" in norm_str or "chan troi" in norm_str or "chân trời" in norm_str:
        series = "Chân trời sáng tạo"
    elif "cd" in norm_str.split() or "canh dieu" in norm_str or "cánh diều" in norm_str:
        series = "Cánh diều"
    else:
        series = "Bộ SGK Sinh học"

    # Tạo tiêu đề hiển thị đẹp
    is_bio = any(k in norm_str for k in ["sinh", "sgk", "sbt", "sgv", "chuyen de", "chuyên đề"])
    if is_bio and grade_num:
        if category == "Sách giáo viên":
            title = f"Sách giáo viên Sinh học {grade_num}"
        elif category == "Sách chuyên đề":
            title = f"Chuyên đề học tập Sinh học {grade_num}"
        elif category == "Sách bài tập":
            title = f"Bài tập Sinh học {grade_num}"
        else:
            title = f"Sinh học {grade_num}"
    else:
        clean_title = re.sub(r"[_\-]+", " ", stem).strip()
        title = clean_title[:1].upper() + clean_title[1:] if clean_title else fname

    return {
        "path": os.path.abspath(pdf_path),
        "filename": fname,
        "title": title,
        "grade_num": grade_num or 99,
        "grade_label": grade_label,
        "category": category,
        "series": series,
        "subject": "Sinh học",
    }


def scan_library_pdfs() -> list:
    """Chỉ quét các tệp PDF sách giáo khoa / tài liệu bên trong thư mục LIBRARY_ROOT_DIR (data/librarybook)."""
    os.makedirs(LIBRARY_ROOT_DIR, exist_ok=True)
    found_paths = []
    seen_realpaths = set()

    for root, _, files in os.walk(LIBRARY_ROOT_DIR):
        for fn in files:
            if fn.lower().endswith(".pdf"):
                p = os.path.join(root, fn)
                rp = os.path.realpath(p)
                if rp not in seen_realpaths and os.path.isfile(p):
                    seen_realpaths.add(rp)
                    found_paths.append(p)

    books = [parse_biology_book_metadata(p) for p in found_paths]
    books.sort(key=lambda b: (b["grade_num"], b["category"], b["title"]))
    return books


_st_fragment = getattr(st, "fragment", lambda f: f)

_PDF_CACHE_LOCK = threading.Lock()
_PDF_PAGE_CACHE: OrderedDict = OrderedDict()
_PREFETCH_IN_FLIGHT: set = set()
_MAX_PDF_CACHE_ITEMS = 180


def _cache_get_page(key: tuple) -> bytes | None:
    with _PDF_CACHE_LOCK:
        val = _PDF_PAGE_CACHE.get(key)
        if val is not None:
            _PDF_PAGE_CACHE.move_to_end(key)
        return val


def _cache_put_page(key: tuple, data: bytes) -> None:
    with _PDF_CACHE_LOCK:
        _PDF_PAGE_CACHE[key] = data
        _PDF_PAGE_CACHE.move_to_end(key)
        while len(_PDF_PAGE_CACHE) > _MAX_PDF_CACHE_ITEMS:
            _PDF_PAGE_CACHE.popitem(last=False)


def _encode_fitz_page(page, zoom_scale: float, img_format: str = "JPEG", jpeg_quality: int = 88) -> bytes:
    import fitz
    mat = fitz.Matrix(zoom_scale, zoom_scale)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    if img_format.upper() == "JPEG":
        return pix.tobytes("jpg", jpg_quality=jpeg_quality)
    return pix.tobytes("png")


def _encode_pdfium_page(page, zoom_scale: float, img_format: str = "JPEG", jpeg_quality: int = 88) -> bytes:
    bitmap = page.render(scale=zoom_scale * 1.4)
    pil_img = bitmap.to_pil()
    buf = io.BytesIO()
    if img_format.upper() == "JPEG":
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        pil_img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    else:
        pil_img.save(buf, format="PNG")
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def get_pdf_page_count(pdf_path: str, file_mtime: float) -> int:
    """Lấy tổng số trang của tệp PDF."""
    backend = _check_pdf_renderer()
    if backend == "fitz":
        import fitz
        doc = fitz.open(pdf_path)
        n_pages = len(doc)
        doc.close()
        return n_pages
    elif backend == "pypdfium2":
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(pdf_path)
        n_pages = len(doc)
        doc.close()
        return n_pages
    else:
        try:
            from pypdf import PdfReader
            reader = PdfReader(pdf_path)
            return len(reader.pages)
        except Exception:
            return 0


def render_pdf_page_image(
    pdf_path: str,
    page_num_1idx: int,
    zoom_scale: float,
    file_mtime: float,
    img_format: str = "JPEG",
    jpeg_quality: int = 88,
) -> bytes | None:
    """Render 1 trang PDF (1-indexed) sang ảnh JPEG/PNG với bộ nhớ đệm RAM siêu tốc."""
    fmt = img_format.upper()
    z_key = round(float(zoom_scale), 3)
    cache_key = (pdf_path, int(page_num_1idx), z_key, float(file_mtime), fmt, int(jpeg_quality))

    cached = _cache_get_page(cache_key)
    if cached is not None:
        return cached

    backend = _check_pdf_renderer()
    if backend == "fitz":
        import fitz
        doc = fitz.open(pdf_path)
        if page_num_1idx < 1 or page_num_1idx > len(doc):
            doc.close()
            return None
        img_bytes = _encode_fitz_page(doc[page_num_1idx - 1], z_key, fmt, jpeg_quality)
        doc.close()
        _cache_put_page(cache_key, img_bytes)
        return img_bytes
    elif backend == "pypdfium2":
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(pdf_path)
        if page_num_1idx < 1 or page_num_1idx > len(doc):
            doc.close()
            return None
        img_bytes = _encode_pdfium_page(doc[page_num_1idx - 1], z_key, fmt, jpeg_quality)
        doc.close()
        _cache_put_page(cache_key, img_bytes)
        return img_bytes
    return None


def render_pdf_page_png(pdf_path: str, page_num_1idx: int, zoom_scale: float, file_mtime: float) -> bytes | None:
    """Render 1 trang PDF sang PNG (tương thích ngược cho ảnh bìa & sinh câu hỏi)."""
    return render_pdf_page_image(pdf_path, page_num_1idx, zoom_scale, file_mtime, img_format="PNG")


def _prefetch_pdf_pages_async(
    pdf_path: str,
    page_nums: list[int],
    total_pages: int,
    zoom_scale: float,
    file_mtime: float,
    img_format: str = "JPEG",
    jpeg_quality: int = 88,
) -> None:
    """Tải trước ngầm các trang liền kề vào RAM để lật trang tức thì (0ms chờ)."""
    backend = _check_pdf_renderer()
    if backend not in ("fitz", "pypdfium2"):
        return

    fmt = img_format.upper()
    z_key = round(float(zoom_scale), 3)
    valid_pages = []
    seen = set()
    for p in page_nums:
        if 1 <= p <= total_pages and p not in seen:
            seen.add(p)
            ck = (pdf_path, int(p), z_key, float(file_mtime), fmt, int(jpeg_quality))
            if _cache_get_page(ck) is None:
                valid_pages.append(p)

    if not valid_pages:
        return

    job_sig = (pdf_path, tuple(valid_pages), z_key, float(file_mtime), fmt)
    with _PDF_CACHE_LOCK:
        if job_sig in _PREFETCH_IN_FLIGHT:
            return
        _PREFETCH_IN_FLIGHT.add(job_sig)

    def _worker():
        try:
            if backend == "fitz":
                import fitz
                doc = fitz.open(pdf_path)
                try:
                    n_doc = len(doc)
                    for p in valid_pages:
                        if 1 <= p <= n_doc:
                            ck = (pdf_path, int(p), z_key, float(file_mtime), fmt, int(jpeg_quality))
                            if _cache_get_page(ck) is None:
                                data = _encode_fitz_page(doc[p - 1], z_key, fmt, jpeg_quality)
                                _cache_put_page(ck, data)
                finally:
                    doc.close()
            elif backend == "pypdfium2":
                import pypdfium2 as pdfium
                doc = pdfium.PdfDocument(pdf_path)
                try:
                    n_doc = len(doc)
                    for p in valid_pages:
                        if 1 <= p <= n_doc:
                            ck = (pdf_path, int(p), z_key, float(file_mtime), fmt, int(jpeg_quality))
                            if _cache_get_page(ck) is None:
                                data = _encode_pdfium_page(doc[p - 1], z_key, fmt, jpeg_quality)
                                _cache_put_page(ck, data)
                finally:
                    doc.close()
        except Exception:
            pass
        finally:
            with _PDF_CACHE_LOCK:
                _PREFETCH_IN_FLIGHT.discard(job_sig)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()


def generate_fallback_cover_png(book: dict) -> bytes:
    """Tạo ảnh bìa sách Sinh học minh họa chuẩn đẹp nếu chưa cài thư viện render PDF."""
    w, h = 420, 580
    palette = {
        "Sách học sinh": ((16, 122, 87), (26, 163, 116)),
        "Sách giáo viên": ((23, 78, 138), (41, 118, 196)),
        "Sách chuyên đề": ((124, 58, 166), (160, 88, 212)),
        "Sách bài tập": ((194, 92, 24), (230, 126, 48)),
    }
    c_dark, c_light = palette.get(book["category"], ((16, 122, 87), (26, 163, 116)))
    img = Image.new("RGB", (w, h), c_dark)
    draw = ImageDraw.Draw(img)

    for y in range(h):
        ratio = y / h
        r = int(c_dark[0] * (1 - ratio) + c_light[0] * ratio)
        g = int(c_dark[1] * (1 - ratio) + c_light[1] * ratio)
        b = int(c_dark[2] * (1 - ratio) + c_light[2] * ratio)
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    draw.rectangle([24, 24, w - 24, h - 24], outline=(255, 255, 255, 180), width=3)
    draw.ellipse([w // 2 - 75, 220, w // 2 + 75, 370], fill=(255, 255, 255))

    try:
        font_lg = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 34)
        font_num = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 58)
        font_sm = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    except Exception:
        font_lg = ImageFont.load_default()
        font_num = ImageFont.load_default()
        font_sm = ImageFont.load_default()

    draw.text((w // 2, 75), "BỘ GIÁO DỤC VÀ ĐÀO TẠO", fill=(235, 250, 242), anchor="mm", font=font_sm)
    draw.text((w // 2, 145), book["title"].upper()[:24], fill=(255, 255, 255), anchor="mm", font=font_lg)
    g_txt = str(book["grade_num"]) if book["grade_num"] != 99 else "SH"
    draw.text((w // 2, 295), g_txt, fill=c_dark, anchor="mm", font=font_num)
    draw.text((w // 2, 435), book["category"].upper(), fill=(255, 255, 255), anchor="mm", font=font_sm)
    draw.text((w // 2, 515), "NHÀ XUẤT BẢN GIÁO DỤC VIỆT NAM", fill=(230, 245, 238), anchor="mm", font=font_sm)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _strip_html_indent(raw_html: str) -> str:
    """Loại bỏ khoảng trắng đầu dòng để Markdown của Streamlit không hiểu nhầm HTML thành code block."""
    return "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())


def _set_reader_page(new_page: int, total_pages: int, is_two_page: bool, jump_key: str):
    """Callback cập nhật đồng bộ trang hiện tại và ô nhập số trang (tránh xung đột Session State)."""
    clamped = max(1, min(int(new_page), total_pages))
    if is_two_page and clamped % 2 == 0:
        clamped = max(1, clamped - 1)
    st.session_state["lib_current_page"] = clamped
    st.session_state[jump_key] = clamped


def _on_jump_input_change(total_pages: int, is_two_page: bool, jump_key: str):
    """Callback khi người dùng nhập số trang trực tiếp vào ô số trang."""
    raw_val = st.session_state.get(jump_key, 1)
    _set_reader_page(raw_val, total_pages, is_two_page, jump_key)


def _on_zoom_select_change():
    """Callback cập nhật mức thu phóng mượt mà trong fragment."""
    st.session_state["lib_zoom_pct"] = _normalize_zoom_pct(st.session_state.get("reader_zoom_select", 100))


def _on_spread_select_change():
    """Callback cập nhật chế độ 1 trang / 2 trang mượt mà trong fragment."""
    st.session_state["lib_spread_mode"] = st.session_state["reader_spread_select"]


@_st_fragment
def render_ebook_reader_view(book: dict):
    """Giao diện đọc sách điện tử siêu mượt: tải trước trang ngầm, chống mờ/xuyên thấu khi lật trang."""
    pdf_path = book["path"]
    if not os.path.isfile(pdf_path):
        st.error(f"Không tìm thấy tệp sách: `{pdf_path}`")
        if st.button("← Quay lại thư viện"):
            st.session_state["lib_active_book"] = None
            st.session_state["lib_fullscreen"] = False
            st.rerun()
        return

    mtime = os.path.getmtime(pdf_path)
    total_pages = get_pdf_page_count(pdf_path, mtime)
    renderer = _check_pdf_renderer()

    if renderer is None:
        st.warning(
            "⚠️ Để hiển thị hình ảnh các trang sách PDF sắc nét như sách thật, hãy chạy lệnh sau trong Terminal VS Code:\n\n"
            "`pip install pymupdf`"
        )
        if st.button("← Quay lại thư viện"):
            st.session_state["lib_active_book"] = None
            st.session_state["lib_fullscreen"] = False
            st.rerun()
        return

    if total_pages <= 0:
        st.error("Tệp PDF trống hoặc không thể đọc số trang.")
        return

    is_fs = bool(st.session_state.get("lib_fullscreen", False))
    spread_mode = st.session_state["lib_spread_mode"]
    is_two_page = ("2 trang" in spread_mode)
    step = 2 if is_two_page else 1

    cur_p = max(1, min(int(st.session_state["lib_current_page"]), total_pages))
    if is_two_page and cur_p % 2 == 0:
        cur_p = max(1, cur_p - 1)
    st.session_state["lib_current_page"] = cur_p

    # Đồng bộ key của st.number_input với cur_p trước khi render widget
    jump_key = f"pg_jump_input_{hashlib.md5(pdf_path.encode('utf-8')).hexdigest()[:10]}"
    st.session_state[jump_key] = cur_p

    zoom_pct = _normalize_zoom_pct(st.session_state.get("lib_zoom_pct", 100))
    st.session_state["lib_zoom_pct"] = zoom_pct
    fs_img_h = f"calc((100vh - 96px) * {zoom_pct / 100.0:.2f})"
    fs_img_max_w = "45vw" if zoom_pct == 100 else "none"
    fs_single_max_w = "90vw" if zoom_pct == 100 else "none"

    fullscreen_extra_css = ""
    if is_fs:
        fullscreen_extra_css = f"""
        html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            overflow: hidden !important;
            background: #090D16 !important;
        }}
        body::before {{
            content: "" !important;
            position: fixed !important;
            inset: 0 !important;
            background: #090D16 !important;
            z-index: 999990 !important;
            pointer-events: none !important;
        }}
        [data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stStatusWidget"],
        [data-baseweb="tab-list"] {{
            display: none !important;
        }}
        div[data-testid="stHorizontalBlock"]:has(#fs-top-bar-anchor) {{
            position: fixed !important;
            top: 0 !important;
            left: 0 !important;
            right: 0 !important;
            height: 52px !important;
            z-index: 1000002 !important;
            background: #0F172A !important;
            border-bottom: 1px solid #334155 !important;
            padding: 6px 18px !important;
            margin: 0 !important;
            align-items: center !important;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.55) !important;
            opacity: 1 !important;
        }}
        div[data-testid="stHorizontalBlock"]:has(#fs-top-bar-anchor) button {{
            background-color: #1E293B !important;
            color: #F8FAFC !important;
            border: 1px solid #475569 !important;
            min-height: 34px !important;
            padding: 2px 8px !important;
        }}
        div[data-testid="stHorizontalBlock"]:has(#fs-top-bar-anchor) button:hover:not(:disabled) {{
            background-color: #334155 !important;
            border-color: #94A3B8 !important;
        }}
        div[data-testid="stHorizontalBlock"]:has(#fs-top-bar-anchor) button[kind="primary"] {{
            background-color: #DC2626 !important;
            border-color: #EF4444 !important;
            color: #FFFFFF !important;
        }}
        div[data-testid="stHorizontalBlock"]:has(#fs-top-bar-anchor) button[kind="primary"]:hover {{
            background-color: #B91C1C !important;
        }}
        div[data-testid="stHorizontalBlock"]:has(#fs-top-bar-anchor) input,
        div[data-testid="stHorizontalBlock"]:has(#fs-top-bar-anchor) [data-baseweb="select"] > div {{
            background-color: #1E293B !important;
            color: #F8FAFC !important;
            border-color: #475569 !important;
            min-height: 34px !important;
        }}
        div[data-testid="stColumn"]:has(#fs-prev-anchor) {{
            position: fixed !important;
            left: 10px !important;
            top: 50% !important;
            transform: translateY(-50%) !important;
            width: 44px !important;
            min-width: 44px !important;
            z-index: 1000003 !important;
            opacity: 1 !important;
        }}
        div[data-testid="stColumn"]:has(#fs-next-anchor) {{
            position: fixed !important;
            right: 10px !important;
            top: 50% !important;
            transform: translateY(-50%) !important;
            width: 44px !important;
            min-width: 44px !important;
            z-index: 1000003 !important;
            opacity: 1 !important;
        }}
        div[data-testid="stColumn"]:has(#fs-prev-anchor) button,
        div[data-testid="stColumn"]:has(#fs-next-anchor) button {{
            height: 76px !important;
            border-radius: 12px !important;
            background: rgba(15, 23, 42, 0.88) !important;
            color: #F8FAFC !important;
            border: 1px solid rgba(148, 163, 184, 0.45) !important;
            font-size: 24px !important;
        }}
        div[data-testid="stColumn"]:has(#fs-prev-anchor) button:hover:not(:disabled),
        div[data-testid="stColumn"]:has(#fs-next-anchor) button:hover:not(:disabled) {{
            background: rgba(37, 99, 235, 0.92) !important;
            border-color: #60A5FA !important;
        }}
        .fs-pdf-stage {{
            position: fixed !important;
            top: 52px !important;
            left: 0 !important;
            right: 0 !important;
            bottom: 0 !important;
            width: 100vw !important;
            height: calc(100vh - 52px) !important;
            z-index: 1000000 !important;
            background: radial-gradient(circle at center, #1E293B 0%, #090D16 100%) !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            overflow: auto !important;
            padding: 10px 60px !important;
            box-sizing: border-box !important;
            opacity: 1 !important;
        }}
        .fs-pdf-stage .book-spread-wrap {{
            width: auto !important;
            max-width: none !important;
            margin: auto !important;
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65) !important;
        }}
        .fs-pdf-stage .book-page-left,
        .fs-pdf-stage .book-page-right {{
            width: auto !important;
            flex: 0 0 auto !important;
        }}
        .fs-pdf-stage .book-page-single {{
            width: auto !important;
            max-width: none !important;
            margin: auto !important;
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65) !important;
        }}
        .fs-pdf-stage .book-spread-wrap .book-page-img {{
            height: {fs_img_h} !important;
            width: auto !important;
            max-width: {fs_img_max_w} !important;
            object-fit: contain !important;
        }}
        .fs-pdf-stage .book-page-single .book-page-img {{
            height: {fs_img_h} !important;
            width: auto !important;
            max-width: {fs_single_max_w} !important;
            object-fit: contain !important;
        }}
        """

    reader_css = _strip_html_indent(f"""
    <style>
    /* Vô hiệu hóa hiệu ứng làm mờ stale element của Streamlit để không bao giờ lộ nền phía sau */
    [data-stale="true"],
    [data-stale="true"] * {{
        opacity: 1 !important;
        transition: none !important;
    }}
    {fullscreen_extra_css}
    .reader-desk {{
        background: linear-gradient(180deg, #EDF0F5 0%, #E3E7EE 100%);
        border: 1px solid #D5DCE6;
        border-radius: 14px;
        padding: 20px 14px 16px 14px;
        box-shadow: inset 0 2px 8px rgba(15, 23, 42, 0.06);
        opacity: 1 !important;
    }}
    .book-spread-wrap {{
        display: flex;
        justify-content: center;
        align-items: stretch;
        gap: 0px;
        width: 100%;
        max-width: 1180px;
        margin: 0 auto;
        box-shadow: 0 18px 38px rgba(15, 23, 42, 0.24), 0 4px 12px rgba(15, 23, 42, 0.12);
        border-radius: 6px;
        background: #FFFFFF;
        overflow: hidden;
    }}
    .book-page-left {{
        flex: 1;
        width: 50%;
        background: #FFFFFF;
        position: relative;
        border-right: 1px solid #CBD5E1;
        box-shadow: inset -18px 0 24px -14px rgba(15, 23, 42, 0.18);
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: space-between;
    }}
    .book-page-right {{
        flex: 1;
        width: 50%;
        background: #FFFFFF;
        position: relative;
        box-shadow: inset 18px 0 24px -14px rgba(15, 23, 42, 0.16);
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: space-between;
    }}
    .book-page-single {{
        width: 100%;
        max-width: 720px;
        margin: 0 auto;
        background: #FFFFFF;
        border-radius: 6px;
        box-shadow: 0 16px 36px rgba(15, 23, 42, 0.22);
        overflow: hidden;
        display: flex;
        flex-direction: column;
        align-items: center;
    }}
    .book-page-img {{
        width: 100%;
        height: auto;
        display: block;
    }}
    .book-page-footer {{
        width: 100%;
        text-align: center;
        font-size: 12px;
        color: #64748B;
        padding: 4px 0 6px 0;
        background: #FAFBFD;
        border-top: 1px solid #F1F5F9;
        font-family: 'Times New Roman', serif;
    }}
    </style>
    """)
    st.markdown(reader_css, unsafe_allow_html=True)

    last_start_page = total_pages - 1 if (is_two_page and total_pages % 2 == 0) else total_pages
    last_start_page = max(1, last_start_page)
    can_go_prev = cur_p > 1
    can_go_next = (cur_p + step) <= total_pages

    # ---- THANH CÔNG CỤ TRÊN CÙNG (CÓ MỎ NEO CHO CHẾ ĐỘ TOÀN MÀN HÌNH PDF) ----
    tb1, tb2, tb3, tb4, tb5, tb6, tb7, tb8, tb9, tb10 = st.columns(
        [1.15, 2.35, 0.46, 0.46, 1.1, 0.46, 0.46, 1.0, 1.25, 1.5],
        vertical_alignment="center",
    )
    with tb1:
        st.markdown('<div id="fs-top-bar-anchor" style="display:none;"></div>', unsafe_allow_html=True)
        if st.button("← Thư viện", use_container_width=True, key="reader_back_btn"):
            st.session_state["lib_active_book"] = None
            st.session_state["lib_fullscreen"] = False
            st.session_state["lib_page_quiz"] = None
            st.rerun()

    with tb2:
        title_color = "#F8FAFC" if is_fs else "#0F172A"
        sub_color = "#94A3B8" if is_fs else "#64748B"
        page_span_txt = (
            f"Trang {cur_p}–{cur_p + 1}/{total_pages}"
            if (is_two_page and cur_p + 1 <= total_pages)
            else f"Trang {cur_p}/{total_pages}"
        )
        sub_line = (
            f"{page_span_txt} · {book['grade_label']}"
            if is_fs
            else f"{book['grade_label']} · {book['subject']} ({book['category']})"
        )
        st.markdown(
            f"<div style='line-height:1.2;'>"
            f"<strong style='font-size:14.5px; color:{title_color};'>{book['title']}</strong><br/>"
            f"<span style='font-size:11.5px; color:{sub_color};'>{sub_line}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with tb3:
        st.button(
            "⏮",
            help="Trang đầu tiên",
            use_container_width=True,
            disabled=not can_go_prev,
            key="pg_first",
            on_click=_set_reader_page,
            args=(1, total_pages, is_two_page, jump_key),
        )

    with tb4:
        st.button(
            "◀",
            help="Trang trước (Mũi tên trái ←)",
            use_container_width=True,
            disabled=not can_go_prev,
            key="pg_prev_top",
            on_click=_set_reader_page,
            args=(cur_p - step, total_pages, is_two_page, jump_key),
        )

    with tb5:
        st.number_input(
            f"Trang (1–{total_pages})",
            min_value=1,
            max_value=total_pages,
            step=1,
            label_visibility="collapsed",
            key=jump_key,
            on_change=_on_jump_input_change,
            args=(total_pages, is_two_page, jump_key),
        )

    with tb6:
        st.button(
            "▶",
            help="Trang sau (Mũi tên phải →)",
            use_container_width=True,
            disabled=not can_go_next,
            key="pg_next_top",
            on_click=_set_reader_page,
            args=(cur_p + step, total_pages, is_two_page, jump_key),
        )

    with tb7:
        st.button(
            "⏭",
            help="Trang cuối",
            use_container_width=True,
            disabled=not can_go_next,
            key="pg_last",
            on_click=_set_reader_page,
            args=(last_start_page, total_pages, is_two_page, jump_key),
        )

    with tb8:
        st.selectbox(
            "Thu phóng",
            options=[80, 100, 125, 150],
            index=[80, 100, 125, 150].index(_normalize_zoom_pct(st.session_state.get("lib_zoom_pct", 100))),
            format_func=lambda z: ("Vừa màn hình" if (is_fs and z == 100) else f"{z}%"),
            label_visibility="collapsed",
            key="reader_zoom_select",
            on_change=_on_zoom_select_change,
        )

    with tb9:
        st.selectbox(
            "Chế độ trang",
            options=["2 trang (Mở đôi)", "1 trang"],
            index=0 if is_two_page else 1,
            label_visibility="collapsed",
            key="reader_spread_select",
            on_change=_on_spread_select_change,
        )

    with tb10:
        fs_label = "✕ Thoát toàn màn hình" if is_fs else "⛶ Toàn màn hình"
        fs_type = "primary" if is_fs else "secondary"
        if st.button(fs_label, type=fs_type, use_container_width=True, key="reader_fullscreen_toggle"):
            st.session_state["lib_fullscreen"] = not is_fs
            st.rerun()

    # Thanh phụ chỉ hiển thị ở chế độ thường (ẩn hoàn toàn khi đọc PDF toàn màn hình)
    gen_from_page_clicked = False
    if not is_fs:
        info_c1, info_c2 = st.columns([2, 1.4], vertical_alignment="center")
        with info_c1:
            if is_two_page and cur_p + 1 <= total_pages:
                st.caption(f"📖 Đang mở trang **{cur_p} – {cur_p + 1}** / **{total_pages}** trang")
            else:
                st.caption(f"📄 Đang mở trang **{cur_p}** / **{total_pages}** trang")
        with info_c2:
            gen_from_page_clicked = st.button(
                f"✨ Sinh câu hỏi trắc nghiệm từ Trang {cur_p} đang đọc",
                use_container_width=True,
                key="gen_mcq_from_reader_page",
            )

    # ---- KHUNG HIỂN THỊ TRANG SÁCH PDF (JPEG NÉN TỐI ƯU + PREFETCH NGẦM) ----
    base_factor = 1.95 if is_fs else 1.40
    zoom_scale = (st.session_state["lib_zoom_pct"] / 100.0) * base_factor
    stage_cls = "fs-pdf-stage" if is_fs else "reader-desk"

    side_l, center_book, side_r = st.columns([0.5, 11.0, 0.5], vertical_alignment="center")

    with side_l:
        st.markdown('<div id="fs-prev-anchor" style="display:none;"></div>', unsafe_allow_html=True)
        st.button(
            "‹",
            help="Lật về trang trước",
            use_container_width=True,
            disabled=not can_go_prev,
            key="flip_left_big",
            on_click=_set_reader_page,
            args=(cur_p - step, total_pages, is_two_page, jump_key),
        )

    with center_book:
        if is_two_page:
            left_bytes = render_pdf_page_image(pdf_path, cur_p, zoom_scale, mtime, img_format="JPEG", jpeg_quality=88)
            right_bytes = (
                render_pdf_page_image(pdf_path, cur_p + 1, zoom_scale, mtime, img_format="JPEG", jpeg_quality=88)
                if (cur_p + 1 <= total_pages)
                else None
            )

            # Tải trước ngầm 2 cặp trang kế tiếp và 1 cặp trang trước đó vào RAM
            prefetch_targets = [
                cur_p + 2, cur_p + 3,
                cur_p + 4, cur_p + 5,
                cur_p - 2, cur_p - 1,
            ]
            _prefetch_pdf_pages_async(pdf_path, prefetch_targets, total_pages, zoom_scale, mtime, img_format="JPEG", jpeg_quality=88)

            if left_bytes:
                left_b64 = base64.b64encode(left_bytes).decode("ascii")
                left_inner = f'<img class="book-page-img" src="data:image/jpeg;base64,{left_b64}" alt="Trang {cur_p}" />'
            else:
                left_inner = '<div style="padding:60px; color:#94A3B8;">Không thể hiển thị trang này</div>'

            if right_bytes:
                right_b64 = base64.b64encode(right_bytes).decode("ascii")
                right_html = (
                    f'<div class="book-page-right">'
                    f'<img class="book-page-img" src="data:image/jpeg;base64,{right_b64}" alt="Trang {cur_p + 1}" />'
                    f'<div class="book-page-footer">{cur_p + 1}</div>'
                    f'</div>'
                )
            else:
                right_html = (
                    '<div class="book-page-right" style="justify-content:center; color:#94A3B8; min-height:420px; min-width:300px;">'
                    '<div style="padding:40px; text-align:center;">— Hết sách —</div>'
                    '</div>'
                )

            max_w = int(1140 * st.session_state["lib_zoom_pct"] / 100)
            wrap_style = "" if is_fs else f'style="max-width:{max_w}px;"'
            spread_html = _strip_html_indent(f"""
            <div class="{stage_cls}">
                <div class="book-spread-wrap" {wrap_style}>
                    <div class="book-page-left">
                        {left_inner}
                        <div class="book-page-footer">{cur_p}</div>
                    </div>
                    {right_html}
                </div>
            </div>
            """)
            st.markdown(spread_html, unsafe_allow_html=True)
        else:
            single_zoom = zoom_scale * 1.12
            single_bytes = render_pdf_page_image(pdf_path, cur_p, single_zoom, mtime, img_format="JPEG", jpeg_quality=88)

            # Tải trước ngầm 3 trang kế tiếp và 1 trang trước đó vào RAM
            prefetch_targets = [cur_p + 1, cur_p + 2, cur_p + 3, cur_p - 1]
            _prefetch_pdf_pages_async(pdf_path, prefetch_targets, total_pages, single_zoom, mtime, img_format="JPEG", jpeg_quality=88)

            if single_bytes:
                single_b64 = base64.b64encode(single_bytes).decode("ascii")
                single_inner = f'<img class="book-page-img" src="data:image/jpeg;base64,{single_b64}" alt="Trang {cur_p}" />'
            else:
                single_inner = '<div style="padding:60px; color:#94A3B8;">Không thể hiển thị trang này</div>'

            max_w = int(740 * st.session_state["lib_zoom_pct"] / 100)
            wrap_style = "" if is_fs else f'style="max-width:{max_w}px;"'
            single_html = _strip_html_indent(f"""
            <div class="{stage_cls}">
                <div class="book-page-single" {wrap_style}>
                    {single_inner}
                    <div class="book-page-footer">Trang {cur_p} / {total_pages}</div>
                </div>
            </div>
            """)
            st.markdown(single_html, unsafe_allow_html=True)

        # Thanh điều hướng lật trang dưới đáy chỉ hiển thị ở chế độ thường
        if not is_fs:
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            bot_l, bot_mid, bot_r = st.columns([1.2, 2.0, 1.2], vertical_alignment="center")
            with bot_l:
                st.button(
                    "⬅️ Trang trước",
                    use_container_width=True,
                    disabled=not can_go_prev,
                    key="flip_prev_bottom",
                    on_click=_set_reader_page,
                    args=(cur_p - step, total_pages, is_two_page, jump_key),
                )
            with bot_mid:
                lbl_mid = f"Trang {cur_p} – {min(cur_p + 1, total_pages)} / {total_pages}" if is_two_page else f"Trang {cur_p} / {total_pages}"
                st.markdown(
                    f"<div style='text-align:center; color:#475569; font-size:13.5px; font-weight:600;'>{lbl_mid}</div>",
                    unsafe_allow_html=True,
                )
            with bot_r:
                st.button(
                    "Trang sau ➡️",
                    use_container_width=True,
                    disabled=not can_go_next,
                    key="flip_next_bottom",
                    on_click=_set_reader_page,
                    args=(cur_p + step, total_pages, is_two_page, jump_key),
                )

    with side_r:
        st.markdown('<div id="fs-next-anchor" style="display:none;"></div>', unsafe_allow_html=True)
        st.button(
            "›",
            help="Lật sang trang tiếp theo",
            use_container_width=True,
            disabled=not can_go_next,
            key="flip_right_big",
            on_click=_set_reader_page,
            args=(cur_p + step, total_pages, is_two_page, jump_key),
        )

    # Kích hoạt Fullscreen API của trình duyệt & phím mũi tên lật trang / ESC thoát toàn màn hình
    st.components.v1.html(
        f"""
        <script>
        (function() {{
            const pWin = window.parent;
            const pDoc = pWin.document;
            pWin.__ebookFsActive = {"true" if is_fs else "false"};

            if (pWin.__ebookFsActive) {{
                const tabBtns = pDoc.querySelectorAll('[data-baseweb="tab-list"] button[role="tab"]');
                if (tabBtns.length >= 4 && tabBtns[3].getAttribute("aria-selected") !== "true") {{
                    tabBtns[3].click();
                }}
            }}

            function findBtnByText(substr) {{
                const btns = pDoc.querySelectorAll("button");
                for (const b of btns) {{
                    if ((b.innerText || "").includes(substr) && !b.disabled) {{
                        return b;
                    }}
                }}
                return null;
            }}

            if (!pWin.__ebookFsBound) {{
                pWin.__ebookFsBound = true;

                pDoc.addEventListener("click", function(e) {{
                    const btn = e.target && e.target.closest ? e.target.closest("button") : null;
                    if (!btn) return;
                    const txt = btn.innerText || "";
                    if (txt.includes("Thoát toàn màn hình") || txt.includes("← Thư viện")) {{
                        if (pDoc.fullscreenElement && pDoc.exitFullscreen) {{
                            pDoc.exitFullscreen().catch(() => {{}});
                        }}
                    }} else if (txt.includes("Toàn màn hình")) {{
                        const el = pDoc.documentElement;
                        if (!pDoc.fullscreenElement && el.requestFullscreen) {{
                            el.requestFullscreen().catch(() => {{}});
                        }}
                    }}
                }}, true);

                pDoc.addEventListener("fullscreenchange", function() {{
                    if (!pDoc.fullscreenElement && pWin.__ebookFsActive) {{
                        const exitBtn = findBtnByText("Thoát toàn màn hình");
                        if (exitBtn) exitBtn.click();
                    }}
                }});

                pDoc.addEventListener("keydown", function(e) {{
                    if (!pWin.__ebookFsActive) return;
                    const tag = (pDoc.activeElement && pDoc.activeElement.tagName) || "";
                    if (tag === "INPUT" || tag === "TEXTAREA") return;
                    if (e.key === "ArrowLeft") {{
                        const prevBtn = findBtnByText("‹");
                        if (prevBtn) prevBtn.click();
                    }} else if (e.key === "ArrowRight") {{
                        const nextBtn = findBtnByText("›");
                        if (nextBtn) nextBtn.click();
                    }} else if (e.key === "Escape" && !pDoc.fullscreenElement) {{
                        const exitBtn = findBtnByText("Thoát toàn màn hình");
                        if (exitBtn) exitBtn.click();
                    }}
                }});
            }}
        }})();
        </script>
        """,
        height=0,
    )

    # Xử lý tính năng sinh câu hỏi nhanh ngay từ trang SGK đang mở (chế độ thường)
    if not is_fs:
        if gen_from_page_clicked:
            page_png = render_pdf_page_png(pdf_path, cur_p, 1.8, mtime)
            if page_png:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_pg:
                    tmp_pg.write(page_png)
                    tmp_pg_path = tmp_pg.name
                try:
                    g_num = book["grade_num"] if book["grade_num"] != 99 else 11
                    with st.spinner(f"Đang phân tích hình ảnh & nội dung Trang {cur_p} ({book['title']}) để tạo câu hỏi..."):
                        kq_pg, _, sgk_pg = generate_biology_mcq(
                            img_path=tmp_pg_path,
                            crop_paths=[],
                            lop=int(g_num),
                            use_crops=False,
                            use_rag=True,
                        )
                    st.session_state["lib_page_quiz"] = kq_pg
                    st.session_state["lib_page_sgk"] = sgk_pg
                    st.session_state["lib_page_quiz_num"] = cur_p
                finally:
                    if os.path.exists(tmp_pg_path):
                        os.remove(tmp_pg_path)

        if st.session_state["lib_page_quiz"] is not None:
            st.divider()
            st.markdown(f"#### 🤖 Câu hỏi trắc nghiệm biên soạn từ **Trang {st.session_state['lib_page_quiz_num']}** ({book['title']})")
            q_pg = normalize_and_shuffle_mcq(st.session_state["lib_page_quiz"], do_shuffle=False)
            with st.container(border=True):
                st.markdown(f"**Câu hỏi:** {q_pg.get('cau_hoi', '')}")
                c_a, c_b = st.columns(2)
                c_a.markdown(f"- **A.** {q_pg.get('phuong_an_a', '')}")
                c_b.markdown(f"- **B.** {q_pg.get('phuong_an_b', '')}")
                c_a.markdown(f"- **C.** {q_pg.get('phuong_an_c', '')}")
                c_b.markdown(f"- **D.** {q_pg.get('phuong_an_d', '')}")
                st.success(f"✅ **Đáp án đúng:** {q_pg.get('dap_an_day_du', '')}")
                st.caption(f"💡 **Giải thích:** {q_pg.get('giai_thich', '')} | 📚 **Nguồn:** `{q_pg.get('nguon_trich_dan', '')}`")


def render_library_catalog_view():
    """Giao diện Thư viện Sách Giáo Khoa Môn Sinh Học (chỉ lấy nguồn PDF từ data/librarybook)."""
    all_books = scan_library_pdfs()

    # Header giống mẫu: Tiêu đề bên trái + Thanh tìm kiếm ở giữa + Nút thêm PDF bên phải
    h_col1, h_col2, h_col3 = st.columns([2.2, 2.3, 1.3], vertical_alignment="center")
    with h_col1:
        st.markdown("### Sách giáo khoa — Môn Sinh học")
        st.caption(f"Kho **{len(all_books)} quyển** · Nguồn dữ liệu SGK & Tài liệu Sinh học (`{LIBRARY_ROOT_DIR}`)")

    with h_col2:
        search_query = st.text_input(
            "Tìm sách",
            placeholder="🔍 Tìm sách, lớp học, chuyên đề Sinh học...",
            label_visibility="collapsed",
            key="lib_search_box",
        )

    with h_col3:
        if st.button("🔄 Làm mới thư viện", use_container_width=True, key="lib_refresh_btn"):
            st.cache_data.clear()
            st.rerun()

    # Khu vực thêm sách PDF tùy thích vào nguồn data
    with st.expander("➕ Thêm sách giáo khoa / tài liệu PDF tùy thích vào thư viện", expanded=(len(all_books) == 0)):
        up_pdfs = st.file_uploader(
            f"Tải lên một hoặc nhiều tệp PDF (tự động lưu vào thư mục `{LIBRARY_ROOT_DIR}`):",
            type=["pdf"],
            accept_multiple_files=True,
            key="lib_pdf_uploader",
        )
        if up_pdfs:
            saved_cnt = 0
            for up_f in up_pdfs:
                dst_path = os.path.join(LIBRARY_ROOT_DIR, up_f.name)
                if not os.path.exists(dst_path):
                    with open(dst_path, "wb") as out_f:
                        out_f.write(up_f.getvalue())
                    saved_cnt += 1
            if saved_cnt > 0:
                st.cache_data.clear()
                st.success(f"✅ Đã thêm **{saved_cnt} quyển sách PDF** vào thư viện!")
                st.rerun()
        st.caption(
            f"💡 **Mẹo:** Bạn cũng có thể copy-paste trực tiếp các tệp `.pdf` (ví dụ: `SGK_Sinh_Hoc_10.pdf`, "
            f"`SGK_Sinh_Hoc_11.pdf`, `SGK_Sinh_Hoc_12.pdf`, `SBT_Sinh_Hoc_11.pdf`, `Chuyen_De_Sinh_Hoc_11.pdf`...) "
            f"vào thư mục **`{os.path.abspath(LIBRARY_ROOT_DIR)}`** rồi bấm **🔄 Làm mới thư viện**."
        )

    # Thanh lọc theo Loại sách (Sách học sinh, Sách giáo viên, Sách chuyên đề, Sách bài tập)
    categories = ["Tất cả", "Sách học sinh", "Sách giáo viên", "Sách chuyên đề", "Sách bài tập"]
    cat_counts = {c: (len(all_books) if c == "Tất cả" else sum(1 for b in all_books if b["category"] == c)) for c in categories}

    selected_cat = st.radio(
        "Phân loại tài liệu:",
        options=categories,
        format_func=lambda c: f"{c} ({cat_counts[c]})",
        horizontal=True,
        label_visibility="collapsed",
        key="lib_cat_radio",
    )

    # Thanh lọc theo Khối lớp (Tất cả, Lớp 6 -> Lớp 12) + Bộ đếm hiển thị bên phải
    g_col, count_col = st.columns([4.5, 1.2], vertical_alignment="center")
    with g_col:
        grade_opts = ["Tất cả", "Lớp 6", "Lớp 7", "Lớp 8", "Lớp 9", "Lớp 10", "Lớp 11", "Lớp 12"]
        selected_grade = st.radio(
            "Khối lớp:",
            options=grade_opts,
            horizontal=True,
            label_visibility="collapsed",
            key="lib_grade_radio",
        )

    # Áp dụng bộ lọc
    filtered_books = all_books
    if selected_cat != "Tất cả":
        filtered_books = [b for b in filtered_books if b["category"] == selected_cat]
    if selected_grade != "Tất cả":
        filtered_books = [b for b in filtered_books if b["grade_label"] == selected_grade]
    if search_query.strip():
        q_low = search_query.strip().lower()
        filtered_books = [
            b for b in filtered_books
            if q_low in b["title"].lower()
            or q_low in b["filename"].lower()
            or q_low in b["grade_label"].lower()
            or q_low in b["category"].lower()
            or q_low in b["series"].lower()
        ]

    with count_col:
        st.markdown(
            f"<div style='text-align:right; color:#475569; font-size:14px;'>"
            f"Hiển thị <strong>{len(filtered_books)}</strong> quyển</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    if not filtered_books:
        st.info(
            "📭 Chưa tìm thấy quyển sách nào khớp với bộ lọc hiện tại. "
            f"Hãy thêm tệp PDF sách Sinh học vào thư mục `{LIBRARY_ROOT_DIR}` hoặc chọn **Tất cả**."
        )
        return

    # Hiển thị lưới thẻ sách (5 quyển / hàng giống giao diện mẫu)
    cols_per_row = 5
    for row_start in range(0, len(filtered_books), cols_per_row):
        row_books = filtered_books[row_start: row_start + cols_per_row]
        cols = st.columns(cols_per_row, gap="medium")
        for col_idx, book in enumerate(row_books):
            with cols[col_idx]:
                with st.container(border=True):
                    mtime = os.path.getmtime(book["path"])
                    n_pages = get_pdf_page_count(book["path"], mtime)
                    cover_bytes = render_pdf_page_png(book["path"], 1, 0.75, mtime)
                    if cover_bytes is None:
                        cover_bytes = generate_fallback_cover_png(book)

                    st.image(cover_bytes, use_container_width=True)
                    st.markdown(
                        f"<div style='min-height:44px; font-weight:700; font-size:15px; color:#0F172A; line-height:1.3;'>"
                        f"{book['title']}</div>"
                        f"<div style='font-size:12.5px; color:#64748B; margin-bottom:8px;'>"
                        f"{book['grade_label']} · {book['subject']} · {n_pages} trang</div>",
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        "📖 Đọc sách",
                        key=f"open_book_{row_start + col_idx}_{hashlib.md5(book['path'].encode()).hexdigest()[:8]}",
                        type="primary",
                        use_container_width=True,
                    ):
                        st.session_state["lib_active_book"] = book
                        st.session_state["lib_current_page"] = 1
                        st.session_state["lib_page_quiz"] = None
                        st.rerun()




# ==============================================================================
# 7. TRỢ LÝ AI & GIA SƯ GIẢNG BÀI TỪ NGUỒN PDF SÁCH GIÁO KHOA (TAB 5)
# ==============================================================================
VI_STOPWORDS = {
    "là", "của", "và", "các", "những", "trong", "cho", "về", "như", "thế", "nào",
    "giải", "thích", "giảng", "bài", "mình", "em", "tôi", "bạn", "hãy", "giúp",
    "với", "được", "không", "có", "gì", "tại", "sao", "vì", "khi", "nào", "để",
    "một", "hai", "ba", "này", "đó", "kia", "ở", "từ", "đến", "ra", "vào", "lên",
    "xuống", "theo", "trên", "dưới", "nội", "dung", "vấn", "đề", "chưa", "hiểu",
    "câu", "hỏi", "đáp", "án", "sgk", "sách", "giáo", "khoa", "sinh", "học", "lớp",
    "tóm", "tắt", "phân", "biệt", "nêu", "trình", "bày", "cho", "biết", "chi", "tiết",
}


def _load_gemini_api_key() -> str:
    """Tự động tìm GEMINI_API_KEY / GOOGLE_API_KEY từ session, biến môi trường, tệp .env hoặc step3_rag_generate."""
    custom_key = str(st.session_state.get("chat_custom_api_key", "")).strip()
    if custom_key:
        return custom_key

    for env_name in ["GEMINI_API_KEY", "GOOGLE_API_KEY"]:
        val = os.environ.get(env_name, "").strip()
        if val:
            return val

    base_dir = os.path.dirname(os.path.abspath(__file__))
    env_candidates = [
        os.path.join(base_dir, ".env"),
        os.path.join(os.getcwd(), ".env"),
        os.path.join(os.path.dirname(base_dir), ".env"),
    ]
    for env_path in env_candidates:
        if os.path.isfile(env_path):
            try:
                with open(env_path, "r", encoding="utf-8") as ef:
                    for raw_line in ef:
                        line = raw_line.strip()
                        if not line or line.startswith("#") or "=" not in line:
                            continue
                        k, v = line.split("=", 1)
                        k = k.strip()
                        v = v.strip().strip('"').strip("'")
                        if k in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and v:
                            os.environ[k] = v
                            return v
            except Exception:
                pass

    try:
        import step3_rag_generate as s3
        for attr in ["GEMINI_API_KEY", "GOOGLE_API_KEY", "API_KEY", "api_key"]:
            val = getattr(s3, attr, None)
            if isinstance(val, str) and val.strip():
                return val.strip()
    except Exception:
        pass

    return ""


SGK_OCR_PDF_DIR = os.path.join("data", "SGK_PDF")
os.makedirs(SGK_OCR_PDF_DIR, exist_ok=True)


def _discover_all_sgk_pdfs() -> list:
    """Chỉ quét các tệp PDF sách giáo khoa đã OCR bên trong thư mục data/SGK_PDF."""
    os.makedirs(SGK_OCR_PDF_DIR, exist_ok=True)
    books = []
    seen_paths = set()

    for root, _, files in os.walk(SGK_OCR_PDF_DIR):
        for fn in files:
            if fn.lower().endswith(".pdf"):
                full_p = os.path.join(root, fn)
                rp = os.path.realpath(full_p)
                if rp not in seen_paths and os.path.isfile(full_p):
                    seen_paths.add(rp)
                    books.append(parse_biology_book_metadata(full_p))

    books.sort(key=lambda b: (b["grade_num"], b["category"], b["title"], b["filename"]))
    return books


def _extract_pages_from_pdf(pdf_path: str) -> list:
    """Trích xuất văn bản từng trang PDF (trả về danh sách tuple (page_num_1idx, text))."""
    pages_text = []
    # Ưu tiên PyMuPDF (fitz)
    try:
        import fitz
        doc = fitz.open(pdf_path)
        for idx, page in enumerate(doc, start=1):
            txt = page.get_text("text") or ""
            txt = re.sub(r"[ \t]+", " ", txt)
            txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
            if txt:
                pages_text.append((idx, txt))
        doc.close()
        return pages_text
    except Exception:
        pass

    # Dự phòng 2: pypdf
    try:
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        for idx, page in enumerate(reader.pages, start=1):
            txt = page.extract_text() or ""
            txt = re.sub(r"[ \t]+", " ", txt)
            txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
            if txt:
                pages_text.append((idx, txt))
        return pages_text
    except Exception:
        pass

    # Dự phòng 3: pypdfium2
    try:
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(pdf_path)
        for idx in range(len(doc)):
            page = doc[idx]
            textpage = page.get_textpage()
            txt = textpage.get_text_range() or ""
            txt = re.sub(r"[ \t]+", " ", txt)
            txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
            if txt:
                pages_text.append((idx + 1, txt))
        doc.close()
    except Exception:
        pass

    return pages_text


@st.cache_data(show_spinner=False)
def build_sgk_pdf_chunk_index(pdf_signatures: tuple) -> list:
    """Xây dựng chỉ mục đoạn văn bản (chunks) kèm số trang từ toàn bộ tệp PDF SGK."""
    chunks = []
    chunk_size = 850
    overlap = 160

    for pdf_path, mtime, title, grade_label, category, filename in pdf_signatures:
        if not os.path.isfile(pdf_path):
            continue
        pages = _extract_pages_from_pdf(pdf_path)
        for page_num, p_text in pages:
            if len(p_text) <= chunk_size:
                chunks.append({
                    "book_title": title,
                    "grade_label": grade_label,
                    "category": category,
                    "filename": filename,
                    "page": page_num,
                    "text": p_text,
                    "text_low": p_text.lower(),
                })
            else:
                start = 0
                step = max(200, chunk_size - overlap)
                while start < len(p_text):
                    sub = p_text[start: start + chunk_size].strip()
                    if len(sub) >= 60:
                        chunks.append({
                            "book_title": title,
                            "grade_label": grade_label,
                            "category": category,
                            "filename": filename,
                            "page": page_num,
                            "text": sub,
                            "text_low": sub.lower(),
                        })
                    start += step
    return chunks


def _tokenize_vi(text: str) -> list:
    tokens = re.findall(r"[0-9a-zA-ZÀ-ỹ]+", text.lower())
    return [t for t in tokens if len(t) >= 2 and t not in VI_STOPWORDS]


def _query_chromadb_for_chat(query: str, top_k: int = 4) -> list:
    """Truy vấn bổ sung từ ChromaDB local (nếu đã lập chỉ mục) và chuẩn hóa kết quả."""
    results = []
    chroma_dirs = [
        "chroma_db",
        "vectordb",
        "vector_db",
        os.path.join("data", "chroma_db"),
        os.path.join("outputs", "chroma_db"),
        os.path.join("db", "chroma_db"),
    ]
    active_dir = next((d for d in chroma_dirs if os.path.isdir(d)), None)
    if not active_dir:
        return results

    try:
        import step3_rag_generate as s3
        for fn_name in ["retrieve_sgk_context", "search_sgk", "retrieve_context", "query_vectordb"]:
            fn = getattr(s3, fn_name, None)
            if callable(fn):
                raw_out = fn(query)
                if isinstance(raw_out, str) and raw_out.strip():
                    results.append({
                        "book_title": "ChromaDB Vector Store (SGK)",
                        "grade_label": "Sinh học",
                        "page": "VectorDB",
                        "text": raw_out.strip()[:1600],
                        "score": 8.5,
                        "source_type": "ChromaDB",
                    })
                    return results
    except Exception:
        pass

    try:
        import chromadb
        client = chromadb.PersistentClient(path=active_dir)
        cols = client.list_collections()
        for col_obj in cols:
            col_name = col_obj.name if hasattr(col_obj, "name") else str(col_obj)
            col = client.get_collection(col_name)
            if col.count() == 0:
                continue
            q_res = col.query(query_texts=[query], n_results=min(top_k, col.count()))
            docs = (q_res.get("documents") or [[]])[0]
            metas = (q_res.get("metadatas") or [[]])[0]
            dists = (q_res.get("distances") or [[]])[0]
            for i, doc_txt in enumerate(docs):
                if not doc_txt or not str(doc_txt).strip():
                    continue
                meta = metas[i] if i < len(metas) and isinstance(metas[i], dict) else {}
                dist = dists[i] if i < len(dists) else 1.0
                pg = meta.get("page") or meta.get("trang") or meta.get("page_number") or "N/A"
                src_name = meta.get("source") or meta.get("book") or col_name
                sim_score = max(1.0, 10.0 - float(dist) * 4.0)
                results.append({
                    "book_title": str(src_name),
                    "grade_label": str(meta.get("lop", "Sinh học")),
                    "page": pg,
                    "text": str(doc_txt).strip(),
                    "score": round(sim_score, 2),
                    "source_type": "ChromaDB",
                })
    except Exception:
        pass

    return results


def retrieve_sgk_for_chatbot(query: str, book_filter: str = "Tất cả SGK PDF (data/SGK_PDF)", top_k: int = 6) -> list:
    """Truy xuất lai (Hybrid RAG): Kết hợp tìm kiếm trực tiếp PDF SGK (kèm số trang) + ChromaDB."""
    all_books = _discover_all_sgk_pdfs()
    signatures = tuple(
        (b["path"], os.path.getmtime(b["path"]), b["title"], b["grade_label"], b["category"], b["filename"])
        for b in all_books
        if os.path.isfile(b["path"])
    )
    chunk_index = build_sgk_pdf_chunk_index(signatures)

    if book_filter != "Tất cả SGK PDF (data/SGK_PDF)":
        filtered_chunks = [
            c for c in chunk_index
            if f"{c['book_title']} ({c['grade_label']}) — {c['filename']}" == book_filter
            or f"{c['book_title']} ({c['grade_label']})" == book_filter
            or c["book_title"] == book_filter
        ]
        if not filtered_chunks:
            filtered_chunks = chunk_index
    else:
        filtered_chunks = chunk_index

    q_tokens = _tokenize_vi(query)
    q_bigrams = [f"{q_tokens[i]} {q_tokens[i+1]}" for i in range(len(q_tokens) - 1)]
    q_trigrams = [f"{q_tokens[i]} {q_tokens[i+1]} {q_tokens[i+2]}" for i in range(len(q_tokens) - 2)]

    n_docs = max(len(filtered_chunks), 1)
    idf_map = {}
    for tok in set(q_tokens):
        df_cnt = sum(1 for c in filtered_chunks if tok in c["text_low"])
        idf_map[tok] = 1.0 + (2.5 * (1.0 - (df_cnt / n_docs))) if df_cnt > 0 else 0.5

    page_mentions = {int(m) for m in re.findall(r"(?:trang|tr\.?)\s*(\d{1,3})", query.lower())}

    scored_hits = []
    for chunk in filtered_chunks:
        t_low = chunk["text_low"]
        score = 0.0

        if chunk["page"] in page_mentions:
            score += 14.0

        for tri in q_trigrams:
            if tri in t_low:
                score += 6.0

        for bi in q_bigrams:
            if bi in t_low:
                score += 3.2

        matched_unique = 0
        for tok in set(q_tokens):
            cnt = t_low.count(tok)
            if cnt > 0:
                matched_unique += 1
                score += idf_map.get(tok, 1.0) * min(cnt, 3)

        if q_tokens:
            coverage = matched_unique / len(set(q_tokens))
            score += coverage * 4.5

        if score > 1.2:
            scored_hits.append({
                "book_title": chunk["book_title"],
                "grade_label": chunk["grade_label"],
                "page": chunk["page"],
                "text": chunk["text"],
                "score": round(score, 2),
                "source_type": "PDF SGK",
            })

    scored_hits.sort(key=lambda x: x["score"], reverse=True)
    top_pdf_hits = scored_hits[:top_k]

    chroma_hits = _query_chromadb_for_chat(query, top_k=3) if book_filter == "Tất cả SGK PDF (data/SGK_PDF)" else []

    merged = []
    seen_snippets = set()
    for item in top_pdf_hits + chroma_hits:
        sig = item["text"][:120].lower()
        if sig not in seen_snippets:
            seen_snippets.add(sig)
            merged.append(item)
        if len(merged) >= top_k:
            break

    return merged


def _get_preferred_gemini_models() -> list:
    """Lấy danh sách model Gemini ưu tiên (tự động đọc từ step3_rag_generate nếu có + các model hoạt động năm 2026)."""
    candidates = []
    try:
        import step3_rag_generate as s3
        for attr in ["GEMINI_MODEL", "MODEL_NAME", "MODEL", "model_name", "LLM_MODEL", "DEFAULT_MODEL"]:
            val = getattr(s3, attr, None)
            if isinstance(val, str) and "gemini" in val.lower():
                clean_m = val.strip().replace("models/", "")
                if clean_m and clean_m not in candidates:
                    candidates.append(clean_m)
    except Exception:
        pass

    default_2026_models = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-2.0-flash",
    ]
    for m in default_2026_models:
        if m not in candidates:
            candidates.append(m)
    return candidates


def _discover_live_gemini_models(client) -> list:
    """Gọi ListModels để tự động tìm các model hỗ trợ generateContent khả dụng với API key hiện tại."""
    discovered = []
    try:
        for m in client.models.list():
            m_name = getattr(m, "name", "") or ""
            clean_name = m_name.replace("models/", "").strip()
            if not clean_name or "gemini" not in clean_name.lower():
                continue
            if any(skip in clean_name.lower() for skip in ["embedding", "imagen", "veo", "aqa", "tts", "audio"]):
                continue
            methods = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            if methods and not any("generatecontent" in str(act).lower() for act in methods):
                continue
            discovered.append(clean_name)
    except Exception:
        pass

    # Ưu tiên các dòng flash mới nhất (2.5 -> 3 -> 2.0 -> các bản gemini khác)
    def _rank(name: str):
        nl = name.lower()
        if "2.5-flash" in nl and "lite" not in nl:
            return (0, nl)
        if "2.5-flash-lite" in nl:
            return (1, nl)
        if "3" in nl and "flash" in nl:
            return (2, nl)
        if "flash" in nl:
            return (3, nl)
        if "pro" in nl:
            return (4, nl)
        return (5, nl)

    discovered.sort(key=_rank)
    return discovered


def call_gemini_sgk_tutor(
    user_prompt: str,
    chat_history: list,
    retrieved_sources: list,
    tutor_mode: str,
    pil_image=None,
) -> tuple[str, str | None]:
    """Gọi Gemini API với ngữ cảnh SGK PDF, tự động chọn model khả dụng và xử lý retry thông minh."""
    api_key = _load_gemini_api_key()
    if not api_key:
        return "", (
            "⚠️ Chưa tìm thấy `GEMINI_API_KEY`! Hãy kiểm tra tệp `.env` trong thư mục dự án "
            "hoặc nhập tạm khóa API ở mục **⚙️ Trạng thái nguồn SGK PDF (data/SGK_PDF) & API Key** phía trên khung chat."
        )

    if retrieved_sources:
        context_blocks = []
        for idx, src in enumerate(retrieved_sources, start=1):
            context_blocks.append(
                f"[Trích đoạn {idx} | Sách: {src['book_title']} ({src['grade_label']}) | Trang: {src['page']}]\n"
                f"{src['text']}"
            )
        sgk_context_str = "\n\n---\n\n".join(context_blocks)
    else:
        sgk_context_str = (
            "(Chưa tìm thấy đoạn văn bản khớp trực tiếp trong các tệp PDF SGK hiện có. "
            "Hãy vận dụng kiến thức chuẩn chương trình SGK Sinh học phổ thông Việt Nam để giải thích, "
            "đồng thời lưu ý cho người học biết rằng thư viện PDF hiện chưa có trang sách cụ thể cho mục này.)"
        )

    if "Gia sư" in tutor_mode:
        style_instruction = (
            "CHẾ ĐỘ GIA SƯ GIẢNG BÀI:\n"
            "- Đóng vai một giáo viên / gia sư Sinh học tận tâm, truyền cảm hứng, giảng bài thật dễ hiểu.\n"
            "- Chia bài giảng thành các phần mạch lạc: (1) Khái niệm cốt lõi theo SGK, (2) Cơ chế / Diễn biến từng bước dễ hình dung, "
            "(3) Ví dụ thực tế hoặc hình ảnh liên tưởng giúp nhớ lâu, (4) Tóm tắt 3 ý trọng tâm.\n"
            "- Nếu học sinh nói chưa hiểu một ý nào đó, hãy đổi cách diễn đạt đơn giản hơn và lấy ví dụ cụ thể."
        )
    elif "Luyện tập" in tutor_mode:
        style_instruction = (
            "CHẾ ĐỘ LUYỆN TẬP & KIỂM TRA HIỂU BÀI:\n"
            "- Giải đáp súc tích kiến thức SGK liên quan đến câu hỏi của học sinh.\n"
            "- Cuối câu trả lời, đặt thêm 1–2 câu hỏi kiểm tra nhanh (trắc nghiệm ngắn hoặc câu hỏi tư duy) "
            "để học sinh tự trả lời ở lượt tiếp theo và nhận xét nếu học sinh vừa trả lời câu hỏi trước đó."
        )
    else:
        style_instruction = (
            "CHẾ ĐỘ HỎI ĐÁP & GIẢI BÀI TẬP NHANH:\n"
            "- Trả lời thẳng vào trọng tâm câu hỏi, chính xác, khoa học, bám sát thuật ngữ Sách giáo khoa Sinh học.\n"
            "- Nếu là câu hỏi so sánh / phân biệt, hãy trình bày bằng bảng Markdown rõ ràng.\n"
            "- Nếu là bài tập trắc nghiệm hoặc tự luận (hoặc ảnh bài tập đính kèm), giải thích từng bước và chỉ rõ vì sao chọn đáp án đó."
        )

    system_instruction = f"""Bạn là **Trợ lý AI & Gia sư Sinh học thông minh** tích hợp trong Hệ thống Multimodal RAG Sinh học.

NGUYÊN TẮC BẮT BUỘC:
1. **Lấy nguồn chủ yếu từ Sách giáo khoa (SGK) PDF:** Luôn ưu tiên đối chiếu và bám sát các trích đoạn SGK được cung cấp bên dưới. Khi trích dẫn kiến thức từ tài liệu, hãy ghi rõ tên sách và số trang ngay trong câu trả lời, ví dụ: *(SGK Sinh học 11, trang 15)*.
2. **Trung thực về nguồn trích dẫn:** Tuyệt đối không bịa đặt số trang sách. Nếu câu hỏi mở rộng ngoài các đoạn trích được cung cấp, hãy trả lời chuẩn xác theo chương trình Sinh học phổ thông và ghi chú rõ phần nào là kiến thức mở rộng.
3. **Trình bày đẹp, trực quan:** Sử dụng Markdown rõ ràng, in đậm thuật ngữ Sinh học quan trọng, dùng ký hiệu hóa học/sinh học chuẩn (ví dụ: $\\text{{CO}}_2$, $\\text{{H}}_2\\text{{O}}$, ATP, NADPH, ADN/DNA, mARN/mRNA).

{style_instruction}

=== NGUỒN TRI THỨC TRÍCH XUẤT TỪ PDF SÁCH GIÁO KHOA ===
{sgk_context_str}
=======================================================
"""

    recent_turns = chat_history[-6:] if chat_history else []
    history_lines = []
    for msg in recent_turns:
        role_lbl = "Học sinh" if msg["role"] == "user" else "Gia sư AI"
        history_lines.append(f"{role_lbl}: {msg['content']}")
    history_block = "\n".join(history_lines)

    full_user_message = (
        f"Lịch sử trò chuyện gần đây:\n{history_block}\n\n"
        f"Câu hỏi / Yêu cầu hiện tại của người học:\n{user_prompt}"
        if history_block
        else user_prompt
    )

    model_candidates = _get_preferred_gemini_models()
    model_errors = []

    # Cách 1: SDK mới `google-genai` (với tự động ListModels nếu gặp 404)
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        contents = [full_user_message]
        if pil_image is not None:
            contents.append(pil_image)

        tried_models = set()
        queue = list(model_candidates)
        did_list_models = False

        while queue:
            model_name = queue.pop(0)
            if model_name in tried_models:
                continue
            tried_models.add(model_name)

            for attempt in range(2):
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.35,
                        ),
                    )
                    if resp and getattr(resp, "text", None):
                        st.session_state["chat_active_model"] = model_name
                        return resp.text.strip(), None
                except Exception as e:
                    err_s = str(e)
                    model_errors.append(f"{model_name}: {err_s}")
                    if ("503" in err_s or "429" in err_s or "UNAVAILABLE" in err_s) and attempt == 0:
                        time.sleep(1.5)
                        continue
                    if ("404" in err_s or "NOT_FOUND" in err_s) and not did_list_models:
                        did_list_models = True
                        live_models = _discover_live_gemini_models(client)
                        for lm in live_models:
                            if lm not in tried_models and lm not in queue:
                                queue.append(lm)
                    break
    except ImportError:
        pass
    except Exception as e_client:
        model_errors.append(f"google-genai client: {e_client}")

    # Cách 2: Dự phòng `google-generativeai` (SDK cũ) nếu SDK mới không khả dụng
    try:
        import google.generativeai as genai_old
        genai_old.configure(api_key=api_key)

        old_candidates = list(model_candidates)
        try:
            for m in genai_old.list_models():
                if "generateContent" in getattr(m, "supported_generation_methods", []):
                    clean_n = m.name.replace("models/", "").strip()
                    if "gemini" in clean_n.lower() and clean_n not in old_candidates:
                        old_candidates.append(clean_n)
        except Exception:
            pass

        for model_name in old_candidates:
            try:
                m = genai_old.GenerativeModel(
                    model_name=model_name,
                    system_instruction=system_instruction,
                )
                inputs = [full_user_message, pil_image] if pil_image is not None else [full_user_message]
                resp = m.generate_content(inputs)
                if resp and getattr(resp, "text", None):
                    st.session_state["chat_active_model"] = model_name
                    return resp.text.strip(), None
            except Exception as e_old:
                model_errors.append(f"{model_name} (legacy): {e_old}")
                continue
    except ImportError:
        if not model_errors:
            return "", "❌ Chưa cài thư viện Gemini SDK. Hãy chạy lệnh: `pip install google-genai`"

    summary_err = model_errors[0] if model_errors else "Không nhận được phản hồi từ Gemini API."
    if len(model_errors) > 1:
        summary_err += f" | Chi tiết thử model khác: {model_errors[-1]}"
    return "", f"❌ Lỗi kết nối Gemini API: `{summary_err}`"


def export_chat_history_to_docx(messages: list, book_scope: str) -> bytes:
    """Xuất toàn bộ nội dung bài giảng & hỏi đáp với Trợ lý AI ra file Word (.docx)."""
    doc = Document()
    for section in doc.sections:
        section.left_margin = Cm(2.0)
        section.right_margin = Cm(2.0)
        section.top_margin = Cm(1.8)
        section.bottom_margin = Cm(1.8)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_t = p_title.add_run("GHI CHÉP BÀI GIẢNG & HỎI ĐÁP CÙNG GIA SƯ AI SINH HỌC\n")
    r_t.font.name = "Times New Roman"
    r_t.font.size = Pt(14)
    r_t.font.bold = True
    r_t.font.color.rgb = RGBColor(23, 54, 93)

    r_sub = p_title.add_run(f"Nguồn tài liệu tham chiếu: {book_scope}")
    r_sub.font.name = "Times New Roman"
    r_sub.font.size = Pt(11)
    r_sub.font.italic = True

    for msg in messages:
        p_role = doc.add_paragraph()
        p_role.paragraph_format.space_before = Pt(8)
        p_role.paragraph_format.space_after = Pt(2)
        is_user = msg["role"] == "user"
        r_role = p_role.add_run("👤 Người học: " if is_user else "🤖 Gia sư AI (Nguồn SGK PDF): ")
        r_role.font.name = "Times New Roman"
        r_role.font.size = Pt(12)
        r_role.font.bold = True
        r_role.font.color.rgb = RGBColor(16, 122, 87) if is_user else RGBColor(23, 54, 93)

        clean_body = re.sub(r"\*\*(.*?)\*\*", r"\1", str(msg.get("content", "")))
        p_body = doc.add_paragraph()
        p_body.paragraph_format.left_indent = Cm(0.4)
        p_body.paragraph_format.line_spacing = 1.2
        r_b = p_body.add_run(clean_body)
        r_b.font.name = "Times New Roman"
        r_b.font.size = Pt(11.5)

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()


def render_sgk_chatbot_tab():
    """Giao diện Tab 5: Trợ lý AI & Gia sư giảng bài lấy nguồn từ PDF Sách giáo khoa đã OCR (data/SGK_PDF)."""
    all_sgk_books = _discover_all_sgk_pdfs()
    book_options = ["Tất cả SGK PDF (data/SGK_PDF)"] + [
        f"{b['title']} ({b['grade_label']}) — {b['filename']}" for b in all_sgk_books
    ]

    st.subheader("💬 Trợ lý AI & Gia sư Sinh học (Tra cứu trực tiếp từ PDF SGK đã OCR)")
    st.caption(
        f"Đặt bất kỳ câu hỏi nào, nhờ giảng giải bài học chưa hiểu, hoặc tải ảnh sơ đồ lên để AI giải thích "
        f"dựa trên **{len(all_sgk_books)} quyển PDF SGK đã OCR** trong `{SGK_OCR_PDF_DIR}` & ChromaDB."
    )

    c_mode, c_book, c_exp, c_clr = st.columns([1.55, 1.65, 1.0, 0.9], vertical_alignment="bottom")
    with c_mode:
        tutor_mode = st.selectbox(
            "Phong cách trả lời của AI:",
            options=[
                "🎓 Gia sư giảng bài chi tiết",
                "🎯 Hỏi đáp & Giải bài tập nhanh",
                "🧠 Luyện tập & Kiểm tra hiểu bài",
            ],
            index=0,
            key="chat_tutor_mode",
        )
    with c_book:
        selected_book_scope = st.selectbox(
            "Phạm vi nguồn SGK PDF:",
            options=book_options,
            index=0,
            key="chat_book_filter",
        )
    with c_exp:
        if st.session_state["chat_messages"]:
            chat_docx = export_chat_history_to_docx(st.session_state["chat_messages"], selected_book_scope)
            st.download_button(
                "📥 Lưu bài giảng",
                data=chat_docx,
                file_name="Ghi_Chep_Gia_Su_AI_Sinh_Hoc.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
                key="export_chat_docx_btn",
            )
        else:
            st.button("📥 Lưu bài giảng", disabled=True, use_container_width=True, key="export_chat_disabled")
    with c_clr:
        if st.button("🗑️ Xóa chat", use_container_width=True, key="clear_chat_history_btn"):
            st.session_state["chat_messages"] = []
            st.rerun()

    opt_c1, opt_c2 = st.columns([1.6, 1.4])
    with opt_c1:
        with st.expander("🖼️ Đính kèm hình ảnh sơ đồ / câu hỏi cần giải thích (Tùy chọn)", expanded=False):
            chat_uploaded_img = st.file_uploader(
                "Tải ảnh lên để hỏi AI (PNG, JPG):",
                type=["png", "jpg", "jpeg"],
                key="chat_vision_uploader",
            )
            if chat_uploaded_img is not None:
                st.image(chat_uploaded_img, caption="Ảnh sẽ được gửi kèm câu hỏi tiếp theo", width=260)
    with opt_c2:
        with st.expander("⚙️ Trạng thái nguồn SGK PDF (data/SGK_PDF) & API Key", expanded=False):
            has_key = bool(_load_gemini_api_key())
            files_preview = ", ".join(f"`{b['filename']}`" for b in all_sgk_books) if all_sgk_books else "*(Chưa có tệp PDF nào)*"
            st.markdown(
                f"- **Thư mục nguồn SGK OCR:** `{os.path.abspath(SGK_OCR_PDF_DIR)}`\n"
                f"- **Số tệp PDF SGK đã OCR:** `{len(all_sgk_books)} tệp` ({files_preview})\n"
                f"- **Kết nối Gemini API:** {'✅ Đã sẵn sàng' if has_key else '⚠️ Chưa tìm thấy khóa trong .env'}"
            )
            if st.button("🔄 Quét lại thư mục data/SGK_PDF", use_container_width=True, key="refresh_sgk_ocr_btn"):
                st.cache_data.clear()
                st.rerun()
            manual_key = st.text_input(
                "Nhập tạm GEMINI_API_KEY (nếu chưa cấu hình trong .env):",
                value=st.session_state.get("chat_custom_api_key", ""),
                type="password",
                key="chat_api_key_input",
            )
            if manual_key != st.session_state.get("chat_custom_api_key", ""):
                st.session_state["chat_custom_api_key"] = manual_key

    if not st.session_state["chat_messages"]:
        st.markdown("##### 💡 Gợi ý bắt đầu nhanh (Nhấn để hỏi ngay):")
        quick_prompts = [
            "📖 Giảng giúp mình cơ chế thoát hơi nước ở lá và vai trò của khí khổng theo SGK.",
            "🧬 Phân biệt chi tiết quá trình nguyên phân và giảm phân sao cho dễ nhớ nhất.",
            "🌱 Trình bày vai trò của các nguyên tố khoáng thiết yếu đối với thực vật.",
            "❓ Tóm tắt các ý trọng tâm dễ ra thi trong bài Quang hợp ở thực vật.",
        ]
        qp_cols = st.columns(2)
        for idx, qp_text in enumerate(quick_prompts):
            with qp_cols[idx % 2]:
                if st.button(qp_text, use_container_width=True, key=f"quick_prompt_btn_{idx}"):
                    st.session_state["chat_pending_prompt"] = qp_text
                    st.rerun()

    st.markdown("---")

    for m_idx, msg in enumerate(st.session_state["chat_messages"]):
        avatar = "🧑‍🎓" if msg["role"] == "user" else "🧬"
        with st.chat_message(msg["role"], avatar=avatar):
            if msg.get("image_bytes"):
                st.image(msg["image_bytes"], width=300)
            st.markdown(msg["content"])

            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander(
                    f"📚 Nguồn trích dẫn từ PDF SGK đã tra cứu ({len(msg['sources'])} đoạn liên quan)",
                    expanded=False,
                ):
                    for s_i, src in enumerate(msg["sources"], start=1):
                        st.markdown(
                            f"**{s_i}. {src['book_title']}** ({src['grade_label']}) — "
                            f"**Trang {src['page']}** · *Nguồn: {src['source_type']} (Độ khớp: {src['score']})*"
                        )
                        st.caption(src["text"])
                        if s_i < len(msg["sources"]):
                            st.divider()

    typed_prompt = st.chat_input(
        "Nhập câu hỏi Sinh học, bài tập cần giải, hoặc nội dung bạn chưa hiểu để AI giảng bài...",
        key="sgk_chatbot_input",
    )

    active_prompt = typed_prompt or st.session_state.pop("chat_pending_prompt", None)

    if active_prompt:
        attached_bytes = None
        attached_pil = None
        if chat_uploaded_img is not None:
            attached_bytes = chat_uploaded_img.getvalue()
            attached_pil = Image.open(io.BytesIO(attached_bytes)).convert("RGB")

        user_entry = {
            "role": "user",
            "content": active_prompt,
            "image_bytes": attached_bytes,
        }
        st.session_state["chat_messages"].append(user_entry)

        with st.chat_message("user", avatar="🧑‍🎓"):
            if attached_bytes:
                st.image(attached_bytes, width=300)
            st.markdown(active_prompt)

        with st.chat_message("assistant", avatar="🧬"):
            with st.spinner("🔍 Đang tra cứu Sách giáo khoa PDF và biên soạn câu trả lời..."):
                retrieved_docs = retrieve_sgk_for_chatbot(
                    query=active_prompt,
                    book_filter=selected_book_scope,
                    top_k=6,
                )
                ai_reply, err_text = call_gemini_sgk_tutor(
                    user_prompt=active_prompt,
                    chat_history=st.session_state["chat_messages"][:-1],
                    retrieved_sources=retrieved_docs,
                    tutor_mode=tutor_mode,
                    pil_image=attached_pil,
                )

            if err_text:
                st.error(err_text)
                final_reply = err_text
            else:
                st.markdown(ai_reply)
                final_reply = ai_reply
                if retrieved_docs:
                    with st.expander(
                        f"📚 Nguồn trích dẫn từ PDF SGK đã tra cứu ({len(retrieved_docs)} đoạn liên quan)",
                        expanded=False,
                    ):
                        for s_i, src in enumerate(retrieved_docs, start=1):
                            st.markdown(
                                f"**{s_i}. {src['book_title']}** ({src['grade_label']}) — "
                                f"**Trang {src['page']}** · *Nguồn: {src['source_type']} (Độ khớp: {src['score']})*"
                            )
                            st.caption(src["text"])
                            if s_i < len(retrieved_docs):
                                st.divider()

        st.session_state["chat_messages"].append({
            "role": "assistant",
            "content": final_reply,
            "sources": retrieved_docs if not err_text else [],
        })
        st.rerun()


# ==============================================================================
# 8. GIAO DIỆN 5 CHẾ ĐỘ HOẠT ĐỘNG (TABS)
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Chế độ 1: Kiểm thử Tập Test 20%",
    "📤 Chế độ 2: Tải lên 1 ảnh sơ đồ bất kỳ",
    "📝 Chế độ 3: Tạo bộ đề thi & Xuất Word / PDF",
    "📚 Thư viện SGK",
    "💬 Chatbot Gia sư",
])

# ------------------------------------------------------------------------------
# TAB 1: CHỌN MẪU TRONG TẬP KIỂM THỬ 20%
# ------------------------------------------------------------------------------
with tab1:
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1, 2, 1.5])
    with col_ctrl1:
        selected_grade = st.selectbox("Chọn khối lớp:", sorted(test_df["Lớp"].unique()), index=5)
    subset_df = test_df[test_df["Lớp"] == selected_grade]

    with col_ctrl2:
        selected_stt = st.selectbox(
            "Chọn mã mẫu kiểm thử (STT):",
            subset_df["STT"].tolist(),
            format_func=lambda x: f"Mẫu STT{x} (Lớp {selected_grade})",
        )
    with col_ctrl3:
        use_crop_opt = st.checkbox("Sử dụng vùng cắt chi tiết (Crop)", value=True)
        use_rag_opt = st.checkbox("Tra cứu tri thức SGK PDF (RAG)", value=True)

    current_sample_id = (int(selected_grade), selected_stt)
    if st.session_state["tab1_active_id"] != current_sample_id:
        st.session_state["tab1_active_id"] = current_sample_id
        st.session_state["tab1_quiz"] = None
        st.session_state["tab1_sgk"] = ""
        st.session_state["tab1_submitted"] = False

    sample = subset_df[subset_df["STT"] == selected_stt].iloc[0]
    crop_list = [p for p in str(sample["local_crop_paths"]).split(";") if p and os.path.isfile(p)]

    left_col, right_col = st.columns([1, 1.3], gap="large")

    with left_col:
        st.subheader("🖼️ Dữ liệu hình ảnh đầu vào")
        if os.path.isfile(sample["local_img_path"]):
            st.image(
                Image.open(sample["local_img_path"]),
                caption=f"Ảnh toàn cảnh (Image): {os.path.basename(sample['local_img_path'])}",
                use_container_width=True,
            )

        if crop_list:
            st.markdown(f"**Các vùng đối tượng cắt chi tiết (`Crop` - {len(crop_list)} mảnh):**")
            crop_cols = st.columns(min(len(crop_list), 4))
            for idx, cp in enumerate(crop_list[:4]):
                with crop_cols[idx]:
                    st.image(Image.open(cp), caption=f"Crop {idx+1}", use_container_width=True)
        else:
            st.info("Mẫu này không có vùng cắt Crop đi kèm.")

    with right_col:
        st.subheader("🤖 Kết quả sinh câu hỏi tự động")
        if st.button("🚀 Sinh câu hỏi trắc nghiệm bằng Multimodal RAG", type="primary", use_container_width=True):
            with st.spinner("Đang phân tích hình ảnh, tra cứu SGK trên RTX 3050 và biên soạn câu hỏi..."):
                kq_ai, _, nguon_sgk = generate_biology_mcq(
                    img_path=sample["local_img_path"],
                    crop_paths=crop_list,
                    lop=int(selected_grade),
                    use_crops=use_crop_opt,
                    use_rag=use_rag_opt,
                )
            st.session_state["tab1_quiz"] = kq_ai
            st.session_state["tab1_sgk"] = nguon_sgk
            st.session_state["tab1_submitted"] = False
            st.rerun()

        if st.session_state["tab1_quiz"] is not None:
            render_quiz_interface(
                quiz_data=st.session_state["tab1_quiz"],
                sgk_context=st.session_state["tab1_sgk"],
                role_mode=user_role,
                prefix="tab1",
            )

        st.divider()
        with st.expander(
            "📋 Đối chiếu với câu hỏi chuẩn trong bộ dữ liệu ViVQA-MMKG",
            expanded=("Giáo viên" in user_role),
        ):
            if col_cauhoi:
                st.write(f"**Câu hỏi gốc:** {sample[col_cauhoi]}")
            if col_dapan:
                st.write(f"**Đáp án gốc:** {sample[col_dapan]}")
            if col_giaithich and sample[col_giaithich]:
                st.write(f"**Giải thích gốc:** {sample[col_giaithich]}")

# ------------------------------------------------------------------------------
# TAB 2: TẢI LÊN 1 ẢNH MỚI TỪ MÁY TÍNH
# ------------------------------------------------------------------------------
with tab2:
    up_col1, up_col2 = st.columns([1, 1.3], gap="large")
    with up_col1:
        custom_grade = st.selectbox("Chọn khối lớp của hình ảnh:", [6, 7, 8, 9, 10, 11, 12], index=5, key="up_grade")
        uploaded_file = st.file_uploader("Tải lên ảnh sơ đồ Sinh học (PNG, JPG):", type=["png", "jpg", "jpeg"])

        file_id = (uploaded_file.name, uploaded_file.size) if uploaded_file is not None else None
        if st.session_state["tab2_active_file"] != file_id:
            st.session_state["tab2_active_file"] = file_id
            st.session_state["tab2_quiz"] = None
            st.session_state["tab2_sgk"] = ""
            st.session_state["tab2_submitted"] = False

        if uploaded_file:
            st.image(uploaded_file, caption="Ảnh vừa tải lên", use_container_width=True)

    with up_col2:
        st.subheader("🤖 Kết quả sinh câu hỏi từ ảnh tải lên")
        if uploaded_file and st.button("✨ Tạo câu hỏi từ ảnh vừa tải lên", type="primary", use_container_width=True):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            try:
                with st.spinner("Đang tra cứu SGK và biên soạn câu hỏi..."):
                    kq_custom, _, sgk_custom = generate_biology_mcq(
                        img_path=tmp_path,
                        crop_paths=[],
                        lop=int(custom_grade),
                        use_crops=False,
                        use_rag=True,
                    )
                st.session_state["tab2_quiz"] = kq_custom
                st.session_state["tab2_sgk"] = sgk_custom
                st.session_state["tab2_submitted"] = False
                st.rerun()
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        if st.session_state["tab2_quiz"] is not None:
            render_quiz_interface(
                quiz_data=st.session_state["tab2_quiz"],
                sgk_context=st.session_state["tab2_sgk"],
                role_mode=user_role,
                prefix="tab2",
            )

# ------------------------------------------------------------------------------
# TAB 3: TẠO BỘ ĐỀ NHIỀU CÂU (30-40 CÂU) & XUẤT WORD (.DOCX) / PDF + QUIZ MODE
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("📚 Tạo bộ đề trắc nghiệm nhiều câu từ danh sách sơ đồ của chương")

    with st.expander("🏫 Thiết lập thông tin tiêu đề Trường / Kỳ thi (In trên đầu đề thi)", expanded=True):
        m_col1, m_col2, m_col3 = st.columns([1.2, 1.5, 1])
        with m_col1:
            don_vi_input = st.text_input("Đơn vị chủ quản:", value="SỞ GIÁO DỤC VÀ ĐÀO TẠO")
            ten_truong_input = st.text_input("Tên trường:", value="TRƯỜNG THPT NGUYỄN DU")
        with m_col2:
            ten_ky_thi_input = st.text_input("Tiêu đề đề thi:", value="ĐỀ KIỂM TRA ÔN TẬP CHƯƠNG - MÔN SINH HỌC")
            exam_grade = st.selectbox("Khối lớp kiểm tra:", [6, 7, 8, 9, 10, 11, 12], index=5, key="exam_grade")
        with m_col3:
            thoi_gian_input = st.number_input("Thời gian làm bài (phút):", min_value=15, max_value=120, value=45, step=5)
            ma_de_input = st.text_input("Mã đề:", value="101")

    st.markdown("#### 1️⃣ Chọn hàng loạt hình ảnh sơ đồ (khuyến nghị 5–10 sơ đồ của một chương)")
    source_mode = st.radio(
        "Nguồn danh sách sơ đồ đầu vào:",
        options=[
            "📤 Tải lên hàng loạt ảnh từ máy tính (5–10 ảnh PNG/JPG)",
            "🗂️ Chọn hàng loạt mẫu sơ đồ từ kho dữ liệu theo khối lớp",
        ],
        horizontal=True,
    )

    selected_items = []

    if "Tải lên" in source_mode:
        batch_files = st.file_uploader(
            "Chọn cùng lúc nhiều tệp ảnh sơ đồ Sinh học (giữ Ctrl/Shift để chọn 5–10 ảnh):",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="batch_uploader",
        )
        if batch_files:
            for uf in batch_files:
                selected_items.append({
                    "label": uf.name,
                    "img_path": None,
                    "crops": [],
                    "uploaded_bytes": uf.getvalue(),
                })
    else:
        grade_pool = test_df[test_df["Lớp"] == exam_grade]
        pool_stts = grade_pool["STT"].tolist()
        default_selection = pool_stts[:min(7, len(pool_stts))]
        chosen_stts = st.multiselect(
            f"Chọn các mẫu sơ đồ thuộc Lớp {exam_grade} (đã chọn sẵn {len(default_selection)} mẫu):",
            options=pool_stts,
            default=default_selection,
            format_func=lambda x: f"Mẫu STT{x} (Lớp {exam_grade})",
        )
        for stt_val in chosen_stts:
            row_s = grade_pool[grade_pool["STT"] == stt_val].iloc[0]
            c_list = [p for p in str(row_s["local_crop_paths"]).split(";") if p and os.path.isfile(p)]
            selected_items.append({
                "label": f"STT{stt_val}",
                "img_path": row_s["local_img_path"],
                "crops": c_list,
                "uploaded_bytes": None,
            })

    if selected_items:
        st.info(f"📌 Đã chọn **{len(selected_items)} sơ đồ** cho bộ đề ôn tập.")
        with st.expander("👁️ Xem trước các hình ảnh sơ đồ đã chọn", expanded=False):
            prev_cols = st.columns(min(len(selected_items), 5))
            for idx, item in enumerate(selected_items):
                with prev_cols[idx % 5]:
                    if item["uploaded_bytes"] is not None:
                        st.image(item["uploaded_bytes"], caption=item["label"], use_container_width=True)
                    elif item["img_path"] and os.path.isfile(item["img_path"]):
                        st.image(Image.open(item["img_path"]), caption=item["label"], use_container_width=True)

    st.markdown("#### 2️⃣ Cấu hình số lượng câu hỏi & Định dạng xuất bản")
    cfg_col1, cfg_col2, cfg_col3 = st.columns([1.4, 1.3, 1.3])
    with cfg_col1:
        total_q_target = st.slider(
            "Tổng số câu hỏi trong đề thi:",
            min_value=10,
            max_value=40,
            value=35,
            step=5,
            help="Chuẩn đề kiểm tra 45 phút gồm 30–40 câu (có thể giảm xuống 10 câu nếu muốn test nhanh).",
        )
    with cfg_col2:
        shuffle_answers = st.checkbox("🔀 Tự động xáo trộn thứ tự A/B/C/D", value=True)
    with cfg_col3:
        embed_img_in_doc = st.checkbox("🖼️ Chèn hình sơ đồ vào từng câu trong file đề", value=True)

    if st.button(
        f"🚀 Sinh bộ đề ôn tập ({total_q_target} câu từ {len(selected_items)} sơ đồ)",
        type="primary",
        use_container_width=True,
        disabled=(len(selected_items) == 0),
    ):
        temp_cleanup = []
        generated_list = []
        seen_questions = set()

        prepared_items = []
        for item in selected_items:
            if item["uploaded_bytes"] is not None:
                tmp_up = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
                tmp_up.write(item["uploaded_bytes"])
                tmp_up.close()
                temp_cleanup.append(tmp_up.name)
                prepared_items.append({
                    "label": item["label"],
                    "img_path": tmp_up.name,
                    "crops": [],
                })
            elif item["img_path"] and os.path.isfile(item["img_path"]):
                prepared_items.append(item)

        n_imgs = len(prepared_items)
        base_per_img = total_q_target // n_imgs
        remainder = total_q_target % n_imgs

        task_plan = []
        for idx, p_item in enumerate(prepared_items):
            count_for_this = base_per_img + (1 if idx < remainder else 0)
            for r_idx in range(count_for_this):
                task_plan.append((p_item, r_idx))

        progress_bar = st.progress(0.0)
        status_box = st.empty()

        try:
            for step_i, (p_item, round_i) in enumerate(task_plan, start=1):
                status_box.info(
                    f"⏳ Đang biên soạn **Câu {step_i}/{len(task_plan)}** "
                    f"(Sơ đồ `{p_item['label']}` — góc nhìn #{round_i + 1})..."
                )
                focus_crops, use_c = build_focus_crop_for_round(
                    img_path=p_item["img_path"],
                    existing_crops=p_item["crops"],
                    round_idx=round_i,
                    temp_files=temp_cleanup,
                )

                mcq_raw = None
                for attempt in range(2):
                    try:
                        mcq_candidate, _, _ = generate_biology_mcq(
                            img_path=p_item["img_path"],
                            crop_paths=focus_crops,
                            lop=int(exam_grade),
                            use_crops=use_c,
                            use_rag=True,
                        )
                        q_text_norm = str(mcq_candidate.get("cau_hoi", "")).strip().lower()
                        mcq_raw = mcq_candidate
                        if q_text_norm not in seen_questions:
                            seen_questions.add(q_text_norm)
                            break
                    except Exception:
                        time.sleep(1.0)

                if mcq_raw is not None:
                    mcq_final = normalize_and_shuffle_mcq(mcq_raw, do_shuffle=shuffle_answers)
                    mcq_final["img_path"] = p_item["img_path"]
                    mcq_final["source_label"] = p_item["label"]
                    generated_list.append(mcq_final)

                progress_bar.progress(step_i / len(task_plan))
                time.sleep(0.3)

            status_box.success(f"✅ Hoàn tất biên soạn bộ đề gồm **{len(generated_list)} câu hỏi**!")

            persisted_dir = tempfile.mkdtemp(prefix="exam_imgs_")
            for q_idx, q_obj in enumerate(generated_list):
                src_p = q_obj.get("img_path", "")
                if src_p and os.path.isfile(src_p):
                    dst_p = os.path.join(persisted_dir, f"q_{q_idx + 1}.png")
                    Image.open(src_p).save(dst_p)
                    q_obj["img_path"] = dst_p

            st.session_state["batch_exam_questions"] = generated_list
            st.session_state["batch_exam_meta"] = {
                "don_vi": don_vi_input,
                "ten_truong": ten_truong_input,
                "ten_ky_thi": ten_ky_thi_input,
                "lop": int(exam_grade),
                "thoi_gian": int(thoi_gian_input),
                "ma_de": ma_de_input,
            }
            st.session_state["batch_quiz_submitted"] = False
            st.session_state["batch_submitted_answers"] = {}
            st.session_state["batch_exam_id"] += 1
            st.rerun()
        finally:
            for tf in temp_cleanup:
                if os.path.exists(tf):
                    try:
                        os.remove(tf)
                    except Exception:
                        pass

    if st.session_state["batch_exam_questions"]:
        exam_qs = st.session_state["batch_exam_questions"]
        exam_meta = st.session_state["batch_exam_meta"]

        st.divider()
        st.markdown(f"### 📄 Bộ đề hoàn chỉnh ({len(exam_qs)} câu hỏi) — Xuất bản & Thi thử trực tuyến")

        docx_bytes = export_exam_to_docx(exam_qs, exam_meta, include_images=embed_img_in_doc)
        pdf_bytes, pdf_err = export_exam_to_pdf(exam_qs, exam_meta, include_images=embed_img_in_doc)

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                label=f"📥 Tải đề thi Word (.docx) — {len(exam_qs)} câu",
                data=docx_bytes,
                file_name=f"De_On_Tap_Sinh_Hoc_Lop_{exam_meta.get('lop', '')}_Ma_{exam_meta.get('ma_de', '101')}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                type="primary",
                use_container_width=True,
            )
        with dl_col2:
            if pdf_bytes is not None:
                st.download_button(
                    label=f"📥 Tải đề thi PDF (.pdf) — {len(exam_qs)} câu",
                    data=pdf_bytes,
                    file_name=f"De_On_Tap_Sinh_Hoc_Lop_{exam_meta.get('lop', '')}_Ma_{exam_meta.get('ma_de', '101')}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            else:
                st.warning(pdf_err)

        st.markdown("---")
        batch_view_mode = st.radio(
            "Chọn chế độ tương tác với bộ đề vừa tạo:",
            options=[
                "🎓 Thi thử trực tuyến (Quiz Mode — Làm cả đề & Chấm điểm thang 10)",
                "👨‍🏫 Chế độ Giáo viên (Xem toàn bộ câu hỏi, đáp án & giải thích)",
            ],
            index=0 if "Học sinh" in user_role else 1,
            horizontal=True,
            key="batch_view_mode_radio",
        )

        if "Quiz Mode" in batch_view_mode:
            render_batch_quiz_mode(exam_qs, exam_meta)
        else:
            with st.expander(f"👀 Xem trước danh sách {len(exam_qs)} câu hỏi & Bảng đáp án đã tạo", expanded=True):
                for idx, q in enumerate(exam_qs, start=1):
                    st.markdown(f"**Câu {idx}** *(Sơ đồ: `{q.get('source_label', '')}`)*: {q.get('cau_hoi', '')}")
                    opt_cols = st.columns(2)
                    opt_cols[0].markdown(f"- **A.** {q.get('phuong_an_a', '')}")
                    opt_cols[1].markdown(f"- **B.** {q.get('phuong_an_b', '')}")
                    opt_cols[0].markdown(f"- **C.** {q.get('phuong_an_c', '')}")
                    opt_cols[1].markdown(f"- **D.** {q.get('phuong_an_d', '')}")
                    st.caption(
                        f"✅ Đáp án đúng: **{q.get('dap_an_dung', '')}** | "
                        f"💡 {q.get('giai_thich', '')} | "
                        f"📚 `{q.get('nguon_trich_dan', '')}`"
                    )
                    st.markdown("---")

# ------------------------------------------------------------------------------
# TAB 4: THƯ VIỆN & ĐỌC SÁCH GIÁO KHOA ĐIỆN TỬ MÔN SINH HỌC
# ------------------------------------------------------------------------------
with tab4:
    if st.session_state["lib_active_book"] is not None:
        render_ebook_reader_view(st.session_state["lib_active_book"])
    else:
        render_library_catalog_view()

# ------------------------------------------------------------------------------
# TAB 5: TRỢ LÝ AI & GIA SƯ GIẢNG BÀI TỪ PDF SÁCH GIÁO KHOA
# ------------------------------------------------------------------------------
with tab5:
    render_sgk_chatbot_tab()
