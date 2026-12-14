import io
import os
import re
import sys
import json
import time
import subprocess
import tempfile
from datetime import datetime

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

# Đảm bảo đường dẫn import và đường dẫn tương đối luôn đúng từ thư mục gốc dự án
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from step3_rag_generate import (
    FALLBACK_MODELS,
    MODEL_NAME,
    compute_eval_metrics,
    find_col,
    generate_biology_mcq_detailed,
    get_client,
    get_system_status,
    reload_chroma_collections,
    render_pdf_page_image,
    save_api_key_to_env,
    search_kb,
    search_sgk,
)

# ==============================================================================
# CẤU HÌNH TRANG & GIAO DIỆN CSS
# ==============================================================================
st.set_page_config(
    page_title="Multimodal RAG Sinh học (Lớp 6 - 12)",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F766E 0%, #0D9488 55%, #0284C7 100%);
        color: #FFFFFF;
        padding: 1.5rem 1.8rem;
        border-radius: 16px;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(15, 118, 110, 0.16);
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.01em;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        opacity: 0.94;
        margin: 0 0 0.85rem 0;
        line-height: 1.5;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .status-pill {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #FFFFFF;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        backdrop-filter: blur(4px);
    }
    .mcq-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #0F766E;
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05);
    }
    .mcq-question {
        font-size: 1.12rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.9rem;
        line-height: 1.5;
    }
    .option-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.65rem 0.95rem;
        margin-bottom: 0.5rem;
        font-size: 0.95rem;
        color: #1E293B;
    }
    .option-box-correct {
        background: #ECFDF5;
        border: 1.5px solid #10B981;
        border-radius: 10px;
        padding: 0.65rem 0.95rem;
        margin-bottom: 0.5rem;
        font-size: 0.95rem;
        color: #065F46;
        font-weight: 600;
    }
    .badge-chip {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }
    .badge-teal { background: #CCFBF1; color: #115E59; }
    .badge-blue { background: #E0F2FE; color: #075985; }
    .badge-amber { background: #FEF3C7; color: #92400E; }
    .badge-slate { background: #F1F5F9; color: #334155; }
    .chunk-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }
    .gt-card {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 5px solid #D97706;
        border-radius: 12px;
        padding: 1rem 1.2rem;
    }
    .pipeline-step {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
        text-align: center;
    }
    .pipeline-step-num {
        font-size: 0.75rem;
        font-weight: 700;
        color: #0F766E;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .pipeline-step-title {
        font-size: 0.92rem;
        font-weight: 700;
        color: #0F172A;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
        gap: 0.65rem;
        margin: 0.5rem 0 0.9rem 0;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.75rem 0.9rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.76rem;
        color: #64748B;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.25rem;
        font-weight: 800;
        color: #0F766E;
        white-space: nowrap;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==============================================================================
# KHỞI TẠO SESSION STATE & NẠP DỮ LIỆU
# ==============================================================================
if "question_bank" not in st.session_state:
    st.session_state["question_bank"] = []
if "tab1_last_result" not in st.session_state:
    st.session_state["tab1_last_result"] = None
if "tab1_compare_results" not in st.session_state:
    st.session_state["tab1_compare_results"] = None
if "tab2_last_result" not in st.session_state:
    st.session_state["tab2_last_result"] = None


def resolve_path(rel_or_abs):
    if not rel_or_abs:
        return ""
    norm = os.path.normpath(str(rel_or_abs).replace("\\", os.sep).replace("/", os.sep))
    if os.path.isabs(norm):
        return norm
    return os.path.join(BASE_DIR, norm)


@st.cache_data
def load_datasets():
    test_path = os.path.join(BASE_DIR, "outputs", "vivqa_test_20pct.csv")
    kb_path = os.path.join(BASE_DIR, "outputs", "vivqa_kb_80pct.csv")
    test_df = pd.read_csv(test_path).fillna("") if os.path.isfile(test_path) else pd.DataFrame()
    kb_df = pd.read_csv(kb_path).fillna("") if os.path.isfile(kb_path) else pd.DataFrame()
    return test_df, kb_df


@st.cache_data
def get_pdf_page_count(pdf_filename):
    pdf_path = os.path.join(BASE_DIR, "data", "SGK_PDF", os.path.basename(pdf_filename))
    if not os.path.isfile(pdf_path):
        return 0
    doc = pymupdf.open(pdf_path)
    try:
        return len(doc)
    finally:
        doc.close()


@st.cache_data(show_spinner=False)
def cached_pdf_page_bytes(pdf_filename, page_number, dpi=140):
    img = render_pdf_page_image(pdf_filename, page_number, dpi=dpi)
    if img is None:
        return None
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def extract_citation_ref(citation_str, sgk_items=None):
    """Phân tích tên file PDF và số trang từ chuỗi trích dẫn để mở đúng trang SGK."""
    txt = str(citation_str or "")
    pdf_match = re.search(r"(SGK_[A-Za-z0-9_]+\.pdf)", txt, flags=re.IGNORECASE)
    page_match = re.search(r"(?:trang|tr\.|p\.)\s*(\d+)", txt, flags=re.IGNORECASE)
    if pdf_match and page_match:
        return pdf_match.group(1), int(page_match.group(1))
    if sgk_items:
        return sgk_items[0]["source"], int(sgk_items[0]["page"])
    return None, None


def detect_answer_letter(dap_an_str):
    m = re.match(r"^\s*([A-Da-d])(?:\b|[\.\:\)])", str(dap_an_str or ""))
    return m.group(1).upper() if m else ""


def format_crop_label(crop_path, idx):
    base = os.path.splitext(os.path.basename(crop_path))[0]
    cleaned = re.sub(r"^STT\d+_crop_\d+_?", "", base, flags=re.IGNORECASE)
    cleaned = cleaned.replace("_", " ").strip()
    return f"Crop {idx + 1}: {cleaned}" if cleaned else f"Crop {idx + 1}"


def save_to_bank(detail, lop, source_tag):
    mcq = detail["mcq"]
    q_text = mcq.get("cau_hoi", "").strip()
    for existing in st.session_state["question_bank"]:
        if existing.get("source_tag") == source_tag and existing.get("cau_hoi", "").strip() == q_text:
            return False
    entry = {
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_tag": source_tag,
        "lop": int(lop),
        "model": detail.get("used_model", ""),
        "muc_do": mcq.get("muc_do_nhan_thuc", ""),
        "cau_hoi": q_text,
        "phuong_an_a": mcq.get("phuong_an_a", ""),
        "phuong_an_b": mcq.get("phuong_an_b", ""),
        "phuong_an_c": mcq.get("phuong_an_c", ""),
        "phuong_an_d": mcq.get("phuong_an_d", ""),
        "dap_an_dung": mcq.get("dap_an_dung", ""),
        "giai_thich": mcq.get("giai_thich", ""),
        "nguon_trich_dan": mcq.get("nguon_trich_dan", ""),
    }
    st.session_state["question_bank"].append(entry)
    return True


def render_mcq_result(detail, key_prefix, lop, source_tag, gt_q="", gt_a=""):
    """Hiển thị đầy đủ thẻ câu hỏi trắc nghiệm, chế độ tự làm bài, 3 nhịp RAG, xem trang SGK & đối chiếu."""
    mcq = detail["mcq"]
    timing = detail.get("timing", {})
    used_model = detail.get("used_model", MODEL_NAME)
    sgk_items = detail.get("sgk_items", [])
    kb_items = detail.get("kb_items", [])
    correct_letter = detect_answer_letter(mcq.get("dap_an_dung", ""))

    # Thanh badge thông tin phiên sinh
    level_txt = mcq.get("muc_do_nhan_thuc") or "Chuẩn sư phạm"
    st.markdown(
        f"<div>"
        f"<span class='badge-chip badge-teal'>🤖 {used_model}</span>"
        f"<span class='badge-chip badge-blue'>🎯 Mức độ: {level_txt}</span>"
        f"<span class='badge-chip badge-amber'>🖼️ Crop sử dụng: {detail.get('loaded_crops', 0)}</span>"
        f"<span class='badge-chip badge-slate'>⏱️ {timing.get('total_s', 0)}s "
        f"(Nhìn {timing.get('vision_s', 0)}s · RAG {timing.get('retrieval_s', 0)}s · Sinh {timing.get('generation_s', 0)}s)</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Tùy chọn tương tác làm bài vs xem đáp án ngay
    quiz_mode = st.toggle(
        "Chế độ tự làm bài (ẩn đáp án)",
        value=False,
        key=f"{key_prefix}_quiz_mode",
    )

    options_map = {
        "A": mcq.get("phuong_an_a", ""),
        "B": mcq.get("phuong_an_b", ""),
        "C": mcq.get("phuong_an_c", ""),
        "D": mcq.get("phuong_an_d", ""),
    }

    if not quiz_mode:
        # Hiển thị thẻ câu hỏi đầy đủ + tô nổi đáp án đúng
        opts_html = ""
        for letter, text in options_map.items():
            css_cls = "option-box-correct" if letter == correct_letter else "option-box"
            check_icon = "✅ " if letter == correct_letter else ""
            opts_html += f"<div class='{css_cls}'>{check_icon}<strong>{letter}.</strong> {text}</div>"

        st.markdown(
            f"<div class='mcq-card'>"
            f"<div class='mcq-question'>❓ {mcq.get('cau_hoi', '')}</div>"
            f"{opts_html}"
            f"</div>",
            unsafe_allow_html=True,
        )
        st.success(
            f"**Đáp án đúng:** {mcq.get('dap_an_dung', '')}\n\n"
            f"**Giải thích chi tiết:** {mcq.get('giai_thich', '')}\n\n"
            f"**Nguồn trích dẫn SGK:** `{mcq.get('nguon_trich_dan', 'Không có')}`"
        )
    else:
        st.markdown(
            f"<div class='mcq-card'><div class='mcq-question'>❓ {mcq.get('cau_hoi', '')}</div></div>",
            unsafe_allow_html=True,
        )
        choice = st.radio(
            "Chọn phương án trả lời của bạn:",
            ["A", "B", "C", "D"],
            format_func=lambda k: f"{k}. {options_map[k]}",
            key=f"{key_prefix}_radio",
        )
        if st.button("✅ Kiểm tra đáp án", key=f"{key_prefix}_check_btn", type="primary"):
            if choice == correct_letter:
                st.success(f"🎉 Chính xác! Đáp án đúng là **{mcq.get('dap_an_dung', '')}**.")
            else:
                st.error(f"❌ Chưa chính xác. Bạn chọn **{choice}**, đáp án đúng là **{mcq.get('dap_an_dung', '')}**.")
            st.info(
                f"**Giải thích:** {mcq.get('giai_thich', '')}\n\n"
                f"**Nguồn trích dẫn:** `{mcq.get('nguon_trich_dan', '')}`"
            )

    # Nút lưu ngân hàng & tải JSON
    act_c1, act_c2 = st.columns(2)
    with act_c1:
        if st.button("💾 Lưu vào Ngân hàng đề", key=f"{key_prefix}_save", width="stretch"):
            added = save_to_bank(detail, lop=lop, source_tag=source_tag)
            if added:
                st.toast("Đã lưu câu hỏi vào Ngân hàng đề thi!", icon="✅")
                st.rerun()
            else:
                st.toast("Câu hỏi này đã có trong Ngân hàng đề thi!", icon="ℹ️")
    with act_c2:
        st.download_button(
            "⬇️ Tải kết quả JSON",
            data=json.dumps(mcq, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name=f"mcq_{source_tag}_lop{lop}.json",
            mime="application/json",
            key=f"{key_prefix}_dl_json",
            width="stretch",
        )

    # Đối chiếu chỉ số đánh giá nếu có Ground Truth (Tập Test 20%)
    if gt_q:
        metrics = compute_eval_metrics(mcq, gt_q, gt_a)
        cite_label = "Đạt ✅" if metrics["citation_ok"] >= 100 else "Thiếu ⚠️"
        st.markdown("##### 📈 Chỉ số đối chiếu nhanh với đề chuẩn ViVQA-MMKG")
        st.markdown(
            f"<div class='kpi-grid'>"
            f"<div class='kpi-card'><div class='kpi-label'>Tương đồng Câu hỏi</div><div class='kpi-value'>{metrics['q_sim']}%</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Tương đồng Đáp án</div><div class='kpi-value'>{metrics['a_sim']}%</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Từ khóa Token F1</div><div class='kpi-value'>{metrics['token_f1']}%</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Trích dẫn SGK</div><div class='kpi-value'>{cite_label}</div></div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    # Phân tích chi tiết 3 nhịp Multimodal RAG + Xem trang SGK gốc
    with st.expander("🔬 Khám phá chi tiết luồng Multimodal RAG 3 nhịp & Trang SGK gốc", expanded=False):
        p_tab1, p_tab2, p_tab3, p_tab4 = st.tabs([
            "👁️ Nhịp 1: Nhận diện Ảnh",
            "📚 Nhịp 2: SGK & Mẫu chuẩn",
            "📖 Xem trang SGK gốc",
            "🧾 Nhịp 3: JSON thô",
        ])

        with p_tab1:
            st.markdown(detail.get("visual_keywords", ""))

        with p_tab2:
            if sgk_items:
                st.markdown("**Đoạn kiến thức Sách giáo khoa PDF truy xuất từ ChromaDB:**")
                for idx, item in enumerate(sgk_items, start=1):
                    st.markdown(
                        f"<div class='chunk-card'>"
                        f"<strong>#{idx} · {item['source']} — Trang {item['page']}</strong> "
                        f"<span class='badge-chip badge-teal'>Liên quan: {item['relevance_pct']}%</span><br/>"
                        f"<span style='font-size:0.9rem;color:#334155;'>{item['text']}</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.info("Chế độ RAG đang tắt — không truy xuất tài liệu SGK.")

            if kb_items:
                st.markdown("**Mẫu câu hỏi chuẩn ViVQA tương tự (Few-shot):**")
                for idx, item in enumerate(kb_items, start=1):
                    st.markdown(
                        f"<div class='chunk-card'>"
                        f"<strong>Mẫu #{idx} (STT{item['stt']} · Lớp {item['lop']})</strong> "
                        f"<span class='badge-chip badge-blue'>Liên quan: {item['relevance_pct']}%</span><br/>"
                        f"<strong>Hỏi:</strong> {item['cau_hoi']}<br/>"
                        f"<span style='font-size:0.88rem;color:#475569;'>{item['cac_phuong_an']}</span><br/>"
                        f"<strong>Đáp án:</strong> {item['dap_an_dung']}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

        with p_tab3:
            cite_pdf, cite_page = extract_citation_ref(mcq.get("nguon_trich_dan", ""), sgk_items)
            page_choices = []
            if cite_pdf and cite_page:
                page_choices.append((f"Nguồn trích dẫn chính: {cite_pdf} - Trang {cite_page}", cite_pdf, cite_page))
            for item in sgk_items:
                cand = (f"SGK truy xuất: {item['source']} - Trang {item['page']}", item["source"], int(item["page"]))
                if all((c[1], c[2]) != (cand[1], cand[2]) for c in page_choices):
                    page_choices.append(cand)

            if page_choices:
                sel_page_idx = st.selectbox(
                    "Chọn trang Sách giáo khoa muốn đối chiếu:",
                    range(len(page_choices)),
                    format_func=lambda i: page_choices[i][0],
                    key=f"{key_prefix}_pdf_sel",
                )
                target_pdf, target_pg = page_choices[sel_page_idx][1], page_choices[sel_page_idx][2]
                img_bytes = cached_pdf_page_bytes(target_pdf, target_pg, dpi=140)
                if img_bytes:
                    st.image(img_bytes, caption=f"{target_pdf} — Trang {target_pg}", width="stretch")
                else:
                    st.warning(f"Không tìm thấy trang {target_pg} trong tệp `{target_pdf}`.")
            else:
                st.info("Chưa có trích dẫn trang SGK để hiển thị.")

        with p_tab4:
            st.json(mcq)


# ==============================================================================
# NẠP TRẠNG THÁI & DỮ LIỆU CHÍNH
# ==============================================================================
sys_status = get_system_status()
test_df, kb_df = load_datasets()
all_df = pd.concat([kb_df, test_df], ignore_index=True) if not test_df.empty and not kb_df.empty else test_df

col_cauhoi = find_col(test_df, ["câu hỏi"]) if not test_df.empty else None
col_phuongan = find_col(test_df, ["các phương án"]) if not test_df.empty else None
col_dapan = find_col(test_df, ["đáp án đúng", "đáp án"]) if not test_df.empty else None
col_giaithich = find_col(test_df, ["giải thích"]) if not test_df.empty else None
col_chude = find_col(test_df, ["chủ đề"]) if not test_df.empty else None
col_nguon = find_col(test_df, ["tên nguồn"]) if not test_df.empty else None

# ==============================================================================
# SIDEBAR: CẤU HÌNH HỆ THỐNG & THAM SỐ RAG
# ==============================================================================
with st.sidebar:
    st.markdown("## ⚙️ Cấu hình Hệ thống")
    st.caption("Điều chỉnh mô hình Gemini Vision, tham số RAG và kết nối API.")

    selected_model = st.selectbox(
        "Mô hình Gemini Vision:",
        FALLBACK_MODELS,
        index=0,
        help="Mặc định dùng gemini-3.5-flash-lite theo tài liệu PDF. Nếu quá tải 503/429 hệ thống tự động dự phòng sang gemini-3.5-flash.",
    )
    st.caption("🛡️ *Tự động dự phòng sang `gemini-3.5-flash` khi gặp lỗi 503/429.*")

    with st.expander("🔑 Khóa API (GEMINI_API_KEY)", expanded=(not sys_status["api_key_configured"])):
        if sys_status["api_key_configured"]:
            st.success("Đã nạp API Key từ tệp `.env`")
        else:
            st.warning("Chưa có API Key! Dán khóa từ aistudio.google.com rồi bấm Lưu bên dưới.")
        custom_api_key = st.text_input(
            "Nhập / cập nhật GEMINI_API_KEY:",
            type="password",
            placeholder="Dán API Key mới nếu muốn lưu hoặc ghi đè",
        )
        api_btn1, api_btn2 = st.columns(2)
        with api_btn1:
            if st.button("💾 Lưu vào .env", width="stretch"):
                if custom_api_key.strip():
                    save_api_key_to_env(custom_api_key)
                    st.success("✅ Đã lưu API Key vào `.env`!")
                    st.rerun()
                else:
                    st.error("Vui lòng nhập API Key trước khi lưu.")
        with api_btn2:
            test_api_clicked = st.button("🔌 Kiểm tra", width="stretch")

        if test_api_clicked:
            with st.spinner("Đang gọi thử Gemini API..."):
                try:
                    c_test = get_client(custom_api_key)
                    r_test = c_test.models.generate_content(
                        model=selected_model,
                        contents="Trả lời đúng 1 câu ngắn tiếng Việt: Bào quan nào thực hiện quang hợp?",
                    )
                    st.success(f"✅ Kết nối `{selected_model}` OK: {r_test.text.strip()}")
                except Exception as exc:
                    st.warning(f"⚠️ `{selected_model}` tạm bận ({str(exc)[:80]}). Thử `gemini-3.5-flash`...")
                    try:
                        r_fb = get_client(custom_api_key).models.generate_content(
                            model="gemini-3.5-flash",
                            contents="Trả lời đúng 1 câu ngắn tiếng Việt: Bào quan nào thực hiện quang hợp?",
                        )
                        st.success(f"✅ Dự phòng `gemini-3.5-flash` OK: {r_fb.text.strip()}")
                    except Exception as exc2:
                        st.error(f"❌ Lỗi kết nối: {exc2}")

    st.divider()
    st.markdown("### 🎛️ Tham số Multimodal RAG")
    top_k_sgk = st.slider("Số đoạn SGK truy xuất (Top-K):", min_value=1, max_value=6, value=3)
    top_k_kb = st.slider("Số mẫu chuẩn Few-shot (Top-K):", min_value=1, max_value=5, value=2)
    temperature = st.slider("Độ sáng tạo (Temperature):", min_value=0.0, max_value=0.7, value=0.1, step=0.05)
    difficulty = st.selectbox(
        "Mức độ nhận thức câu hỏi:",
        ["Tự động", "Nhận biết", "Thông hiểu", "Vận dụng"],
        index=0,
    )

    st.divider()
    st.markdown("### 📡 Trạng thái Kho tri thức")
    st.markdown(
        f"- **Thiết bị nhúng:** `{sys_status['device']}` ({sys_status['gpu_info']})\n"
        f"- **Đoạn SGK PDF:** `{sys_status['sgk_chunks']:,}` đoạn (`{len(sys_status['pdf_files'])}` sách)\n"
        f"- **Mẫu chuẩn ViVQA:** `{sys_status['kb_samples']:,}` mẫu Train\n"
        f"- **Tập kiểm thử Test:** `{len(test_df):,}` mẫu (20%)\n"
        f"- **Đã lưu phiên này:** `{len(st.session_state['question_bank'])}` câu hỏi"
    )

# ==============================================================================
# HERO HEADER BANNER
# ==============================================================================
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">🧬 Hệ thống Multimodal RAG tự động tạo câu hỏi trắc nghiệm Sinh học (Lớp 6 – 12)</div>
        <div class="hero-subtitle">
            Kết hợp nhận diện hình ảnh đa mức độ (<strong>Image toàn cảnh + Crop vùng cắt trọng tâm</strong>),
            kho tri thức vector ngoại tuyến (<strong>ChromaDB — 7 đầu SGK PDF & 530 mẫu ViVQA</strong>)
            và mô hình ngôn ngữ thị giác <strong>Gemini Vision</strong> kèm trích dẫn số trang chính xác.
        </div>
        <div class="pill-row">
            <span class="status-pill">✅ API Key: {'Đã kết nối' if sys_status['api_key_configured'] else 'Chưa cấu hình'}</span>
            <span class="status-pill">📚 {sys_status['sgk_chunks']:,} đoạn SGK PDF (7 đầu sách)</span>
            <span class="status-pill">🗂️ {len(all_df):,} mẫu ViVQA-MMKG (80/20)</span>
            <span class="status-pill">⚙️ Embedding: {sys_status['device']} · MiniLM-L12-v2</span>
            <span class="status-pill">🤖 Model: {selected_model}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Thanh sơ đồ luồng 3 nhịp trực quan
ps1, ps2, ps3, ps4 = st.columns(4)
ps1.markdown("<div class='pipeline-step'><div class='pipeline-step-num'>Đầu vào đa phương thức</div><div class='pipeline-step-title'>🖼️ Image toàn cảnh + Crop</div></div>", unsafe_allow_html=True)
ps2.markdown("<div class='pipeline-step'><div class='pipeline-step-num'>Nhịp 1 · Thị giác</div><div class='pipeline-step-title'>👁️ Nhận diện cấu trúc Sinh học</div></div>", unsafe_allow_html=True)
ps3.markdown("<div class='pipeline-step'><div class='pipeline-step-num'>Nhịp 2 · ChromaDB Offline</div><div class='pipeline-step-title'>📚 Tra cứu SGK PDF + Few-shot</div></div>", unsafe_allow_html=True)
ps4.markdown("<div class='pipeline-step'><div class='pipeline-step-num'>Nhịp 3 · Sinh kiểm soát</div><div class='pipeline-step-title'>📝 MCQ 4 lựa chọn + Số trang</div></div>", unsafe_allow_html=True)
st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

# ==============================================================================
# 5 TAB CHỨC NĂNG ĐẦY ĐỦ
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🧪 1. Kiểm thử Tập Test 20%",
    "📤 2. Tạo câu hỏi từ Ảnh tải lên",
    "📚 3. Khám phá SGK & Kho dữ liệu",
    "📊 4. Thực nghiệm 3 Kịch bản",
    "🗂️ 5. Ngân hàng đề & Quản trị",
])

# ==============================================================================
# TAB 1: KIỂM THỬ TRÊN TẬP TEST 20% (133 MẪU ĐỐI CHIẾU)
# ==============================================================================
with tab1:
    if test_df.empty:
        st.error("Chưa tìm thấy tệp `outputs/vivqa_test_20pct.csv`. Hãy vào Tab 5 để chạy `step1_prepare_data.py`.")
    else:
        c_f1, c_f2, c_f3, c_f4 = st.columns([1, 1.4, 2.2, 1.6])
        grades = sorted(test_df["Lớp"].unique().tolist())
        default_grade_idx = grades.index(11) if 11 in grades else 0

        with c_f1:
            selected_grade = st.selectbox("Khối lớp:", grades, index=default_grade_idx, format_func=lambda g: f"Lớp {g}")

        grade_df = test_df[test_df["Lớp"] == selected_grade].copy()

        with c_f2:
            topics = ["Tất cả chủ đề"] + sorted([t for t in grade_df[col_chude].unique().tolist() if str(t).strip()]) if col_chude else ["Tất cả chủ đề"]
            selected_topic = st.selectbox("Lọc theo chủ đề:", topics)

        if selected_topic != "Tất cả chủ đề" and col_chude:
            subset_df = grade_df[grade_df[col_chude] == selected_topic].copy()
        else:
            subset_df = grade_df

        with c_f3:
            def _fmt_stt(stt_val):
                r = subset_df[subset_df["STT"] == stt_val].iloc[0]
                chude_s = str(r[col_chude])[:36] if col_chude else ""
                crops_n = int(r["num_crops"])
                return f"STT{stt_val} · {chude_s} ({crops_n} Crop)"

            selected_stt = st.selectbox("Chọn mẫu kiểm thử (STT):", subset_df["STT"].tolist(), format_func=_fmt_stt)

        with c_f4:
            use_crop_opt = st.checkbox("Sử dụng vùng cắt chi tiết (Crop)", value=True)
            use_rag_opt = st.checkbox("Tra cứu tri thức SGK PDF (RAG)", value=True)

        custom_hint_t1 = st.text_input(
            "Yêu cầu bổ sung cho AI (tùy chọn):",
            placeholder="Ví dụ: Tập trung hỏi vào chức năng của vùng cắt Crop 1, hoặc hỏi ở mức vận dụng...",
            key="t1_hint",
        )

        sample = subset_df[subset_df["STT"] == selected_stt].iloc[0]
        img_abs_path = resolve_path(sample["local_img_path"])
        crop_list = [
            resolve_path(p)
            for p in str(sample["local_crop_paths"]).split(";")
            if p and os.path.isfile(resolve_path(p))
        ]

        left_col, right_col = st.columns([1.0, 1.35], gap="large")

        with left_col:
            st.subheader("🖼️ Dữ liệu hình ảnh đầu vào")
            # Thông tin siêu dữ liệu mẫu
            meta_badges = f"<span class='badge-chip badge-teal'>Lớp {selected_grade}</span>"
            if col_chude and sample[col_chude]:
                meta_badges += f"<span class='badge-chip badge-blue'>{sample[col_chude]}</span>"
            if col_nguon and sample[col_nguon]:
                meta_badges += f"<span class='badge-chip badge-slate'>{sample[col_nguon]}</span>"
            st.markdown(meta_badges, unsafe_allow_html=True)

            if os.path.isfile(img_abs_path):
                st.image(
                    Image.open(img_abs_path),
                    caption=f"Ảnh toàn cảnh (Image): {os.path.basename(img_abs_path)}",
                    width="stretch",
                )
            else:
                st.warning(f"Không tìm thấy tệp ảnh: {img_abs_path}")

            if crop_list:
                st.markdown(f"**Vùng đối tượng cắt trọng tâm (`Crop` — {len(crop_list)} mảnh):**")
                n_cols = min(len(crop_list), 2)
                crop_cols = st.columns(n_cols)
                for idx, cp in enumerate(crop_list):
                    with crop_cols[idx % n_cols]:
                        st.image(Image.open(cp), caption=format_crop_label(cp, idx), width="stretch")
            else:
                st.info("Mẫu này không có vùng cắt Crop đi kèm.")

            # Thẻ đối chiếu câu hỏi gốc ViVQA-MMKG
            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
            gt_q_text = str(sample[col_cauhoi]) if col_cauhoi else ""
            gt_opts_text = str(sample[col_phuongan]) if col_phuongan else ""
            gt_a_text = str(sample[col_dapan]) if col_dapan else ""
            gt_exp_text = str(sample[col_giaithich]) if col_giaithich else ""

            st.markdown(
                f"<div class='gt-card'>"
                f"<strong>📋 Câu hỏi chuẩn trong bộ dữ liệu ViVQA-MMKG (STT{selected_stt})</strong><br/><br/>"
                f"<strong>Câu hỏi gốc:</strong> {gt_q_text}<br/>"
                f"{('<strong>Các phương án:</strong> ' + gt_opts_text + '<br/>') if gt_opts_text else ''}"
                f"<strong>Đáp án đúng:</strong> {gt_a_text}<br/>"
                f"{('<strong>Giải thích gốc:</strong> ' + gt_exp_text) if gt_exp_text else ''}"
                f"</div>",
                unsafe_allow_html=True,
            )

        with right_col:
            st.subheader("🤖 Sinh câu hỏi tự động bằng Multimodal RAG")
            btn_c1, btn_c2 = st.columns([1.2, 1])
            with btn_c1:
                run_single = st.button(
                    "🚀 Sinh câu hỏi RAG",
                    type="primary",
                    width="stretch",
                )
            with btn_c2:
                run_compare3 = st.button(
                    "⚔️ So sánh 3 kịch bản",
                    width="stretch",
                    help="Chạy đồng thời Baseline 1 (Chỉ Image), Baseline 2 (Image + SGK) và Đề xuất (Image + Crop + SGK + Mẫu) trên mẫu này.",
                )

            if run_single:
                try:
                    with st.spinner("Đang thực thi 3 nhịp Multimodal RAG (Nhận diện ảnh -> Tra cứu ChromaDB -> Biên soạn MCQ)..."):
                        detail = generate_biology_mcq_detailed(
                            img_path=img_abs_path,
                            crop_paths=crop_list,
                            lop=int(selected_grade),
                            use_crops=use_crop_opt,
                            use_rag=use_rag_opt,
                            top_k_sgk=top_k_sgk,
                            top_k_kb=top_k_kb,
                            temperature=temperature,
                            difficulty=difficulty,
                            custom_instruction=custom_hint_t1,
                            model_name=selected_model,
                            api_key=custom_api_key,
                        )
                    st.session_state["tab1_last_result"] = {
                        "stt": selected_stt,
                        "lop": int(selected_grade),
                        "detail": detail,
                        "gt_q": gt_q_text,
                        "gt_a": gt_a_text,
                    }
                    st.session_state["tab1_compare_results"] = None
                except Exception as e:
                    st.error(f"❌ Đã xảy ra lỗi khi sinh câu hỏi: {e}")

            if run_compare3:
                scenarios_3 = [
                    ("1. Chỉ ảnh Image (Baseline 1)", False, False),
                    ("2. Image + SGK PDF (Baseline 2)", False, True),
                    ("3. Image + Crop + SGK + Mẫu (Đề xuất)", True, True),
                ]
                cmp_list = []
                prog = st.progress(0, text="Đang chạy kịch bản 1/3...")
                try:
                    for i, (sc_label, sc_crop, sc_rag) in enumerate(scenarios_3):
                        prog.progress(int((i / 3) * 100), text=f"Đang chạy {sc_label}...")
                        d_sc = generate_biology_mcq_detailed(
                            img_path=img_abs_path,
                            crop_paths=crop_list,
                            lop=int(selected_grade),
                            use_crops=sc_crop,
                            use_rag=sc_rag,
                            top_k_sgk=top_k_sgk,
                            top_k_kb=top_k_kb,
                            temperature=temperature,
                            difficulty=difficulty,
                            model_name=selected_model,
                            api_key=custom_api_key,
                        )
                        m_sc = compute_eval_metrics(d_sc["mcq"], gt_q_text, gt_a_text)
                        cmp_list.append({"label": sc_label, "detail": d_sc, "metrics": m_sc})
                    prog.progress(100, text="Hoàn tất so sánh 3 kịch bản!")
                    st.session_state["tab1_compare_results"] = {
                        "stt": selected_stt,
                        "lop": int(selected_grade),
                        "items": cmp_list,
                    }
                except Exception as e:
                    st.error(f"❌ Lỗi khi chạy đối chứng 3 kịch bản: {e}")

            # Hiển thị kết quả sinh đơn lẻ gần nhất cho mẫu đang chọn
            last_t1 = st.session_state.get("tab1_last_result")
            if last_t1 and last_t1["stt"] == selected_stt:
                render_mcq_result(
                    detail=last_t1["detail"],
                    key_prefix=f"t1_{selected_stt}",
                    lop=last_t1["lop"],
                    source_tag=f"STT{selected_stt}",
                    gt_q=last_t1["gt_q"],
                    gt_a=last_t1["gt_a"],
                )
            elif not st.session_state.get("tab1_compare_results"):
                st.info("👆 Nhấn **\"🚀 Sinh câu hỏi trắc nghiệm\"** để chạy luồng Multimodal RAG 3 nhịp trên mẫu này, hoặc **\"⚔️ So sánh nhanh 3 kịch bản\"** để đối chiếu trực tiếp.")

            # Hiển thị kết quả so sánh 3 kịch bản nếu có
            cmp_t1 = st.session_state.get("tab1_compare_results")
            if cmp_t1 and cmp_t1["stt"] == selected_stt:
                st.divider()
                st.markdown(f"#### ⚔️ Kết quả đối chứng 3 kịch bản trên mẫu `STT{selected_stt}`")
                cmp_rows = []
                for it in cmp_t1["items"]:
                    cmp_rows.append({
                        "Kịch bản": it["label"],
                        "Sim Câu hỏi (%)": it["metrics"]["q_sim"],
                        "Sim Đáp án (%)": it["metrics"]["a_sim"],
                        "Token F1 (%)": it["metrics"]["token_f1"],
                        "Trích dẫn SGK (%)": it["metrics"]["citation_ok"],
                        "Thời gian (s)": it["detail"]["timing"]["total_s"],
                    })
                st.dataframe(pd.DataFrame(cmp_rows), width="stretch", hide_index=True)

                sc_tabs = st.tabs([it["label"] for it in cmp_t1["items"]])
                for idx_sc, (s_tab, it) in enumerate(zip(sc_tabs, cmp_t1["items"])):
                    with s_tab:
                        render_mcq_result(
                            detail=it["detail"],
                            key_prefix=f"t1_cmp_{selected_stt}_{idx_sc}",
                            lop=cmp_t1["lop"],
                            source_tag=f"STT{selected_stt}_KB{idx_sc+1}",
                            gt_q=gt_q_text,
                            gt_a=gt_a_text,
                        )

# ==============================================================================
# TAB 2: TẢI LÊN ẢNH SƠ ĐỒ SINH HỌC BẤT KỲ (+ TÙY CHỌN ẢNH CROP)
# ==============================================================================
with tab2:
    up_col1, up_col2 = st.columns([1.0, 1.35], gap="large")
    with up_col1:
        st.subheader("📤 Tải ảnh sơ đồ Sinh học mới")
        custom_grade = st.selectbox(
            "Chọn khối lớp của hình ảnh:",
            [6, 7, 8, 9, 10, 11, 12],
            index=5,
            format_func=lambda g: f"Lớp {g}",
            key="up_grade",
        )
        uploaded_main = st.file_uploader(
            "Ảnh toàn cảnh sơ đồ Sinh học (PNG, JPG, JPEG):",
            type=["png", "jpg", "jpeg"],
            key="up_main",
        )
        uploaded_crops = st.file_uploader(
            "Tải thêm tối đa 4 ảnh vùng cắt chi tiết Crop (tùy chọn):",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="up_crops",
        )
        up_use_rag = st.checkbox("Tra cứu tri thức SGK PDF (RAG)", value=True, key="up_rag")
        custom_hint_t2 = st.text_area(
            "Ghi chú / định hướng câu hỏi cho AI (tùy chọn):",
            placeholder="Ví dụ: Hãy hỏi về mối quan hệ giữa các thành phần được đánh số trong sơ đồ...",
            height=80,
            key="t2_hint",
        )

        if uploaded_main:
            st.image(uploaded_main, caption=f"Ảnh toàn cảnh: {uploaded_main.name}", width="stretch")
        if uploaded_crops:
            st.markdown(f"**Ảnh vùng cắt Crop tải lên ({min(len(uploaded_crops), 4)} mảnh):**")
            uc_cols = st.columns(min(len(uploaded_crops), 4))
            for idx, cf in enumerate(uploaded_crops[:4]):
                with uc_cols[idx]:
                    st.image(cf, caption=f"Crop {idx+1}", width="stretch")

    with up_col2:
        st.subheader("✨ Kết quả biên soạn câu hỏi mới")
        if uploaded_main:
            if st.button("✨ Tạo câu hỏi trắc nghiệm từ ảnh tải lên", type="primary", width="stretch"):
                tmp_paths = []
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_main:
                        tmp_main.write(uploaded_main.getvalue())
                        main_tmp_path = tmp_main.name
                        tmp_paths.append(main_tmp_path)

                    crop_tmp_paths = []
                    for cf in (uploaded_crops or [])[:4]:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_c:
                            tmp_c.write(cf.getvalue())
                            crop_tmp_paths.append(tmp_c.name)
                            tmp_paths.append(tmp_c.name)

                    with st.spinner("Đang phân tích ảnh tải lên, tra cứu SGK trong ChromaDB và biên soạn câu hỏi..."):
                        detail_up = generate_biology_mcq_detailed(
                            img_path=main_tmp_path,
                            crop_paths=crop_tmp_paths,
                            lop=int(custom_grade),
                            use_crops=bool(crop_tmp_paths),
                            use_rag=up_use_rag,
                            top_k_sgk=top_k_sgk,
                            top_k_kb=top_k_kb,
                            temperature=temperature,
                            difficulty=difficulty,
                            custom_instruction=custom_hint_t2,
                            model_name=selected_model,
                            api_key=custom_api_key,
                        )
                    st.session_state["tab2_last_result"] = {
                        "name": uploaded_main.name,
                        "lop": int(custom_grade),
                        "detail": detail_up,
                    }
                except Exception as e:
                    st.error(f"❌ Lỗi xử lý ảnh tải lên: {e}")
                finally:
                    for p in tmp_paths:
                        if os.path.exists(p):
                            try:
                                os.remove(p)
                            except OSError:
                                pass

            last_t2 = st.session_state.get("tab2_last_result")
            if last_t2:
                render_mcq_result(
                    detail=last_t2["detail"],
                    key_prefix="t2_custom",
                    lop=last_t2["lop"],
                    source_tag=f"Upload_{os.path.splitext(last_t2['name'])[0]}",
                )
        else:
            st.info("👈 Vui lòng tải lên một ảnh sơ đồ Sinh học ở cột bên trái để bắt đầu biên soạn câu hỏi tự động.")

# ==============================================================================
# TAB 3: KHÁM PHÁ KHO TRI THỨC SGK PDF & BỘ DỮ LIỆU VIVQA-MMKG
# ==============================================================================
with tab3:
    sub_t3a, sub_t3b, sub_t3c = st.tabs([
        "🔍 Tra cứu ngữ nghĩa ChromaDB (Offline)",
        "📖 Trình xem 7 đầu Sách giáo khoa PDF",
        "📈 Thống kê Bộ dữ liệu 663 mẫu ViVQA",
    ])

    with sub_t3a:
        st.markdown("#### 🔍 Tìm kiếm ngữ nghĩa tiếng Việt hoàn toàn ngoại tuyến (ChromaDB + MiniLM-L12-v2)")
        q_col1, q_col2, q_col3 = st.columns([2.6, 1, 1])
        with q_col1:
            search_query = st.text_input(
                "Nhập từ khóa hoặc câu hỏi Sinh học tiếng Việt:",
                value="lá cây thiếu nguyên tố khoáng chuyển màu tím sẫm",
            )
        with q_col2:
            search_grade = st.selectbox(
                "Lọc khối lớp:",
                ["Tất cả", 6, 7, 8, 9, 10, 11, 12],
                format_func=lambda x: "Tất cả các lớp" if x == "Tất cả" else f"Lớp {x}",
                key="rag_search_grade",
            )
        with q_col3:
            search_topk = st.number_input("Số kết quả Top-K:", min_value=1, max_value=10, value=4)

        if st.button("🔎 Tra cứu ngay trong ChromaDB", type="primary") or search_query:
            lop_filter = None if search_grade == "Tất cả" else int(search_grade)
            sgk_hits = search_sgk(search_query, lop=lop_filter, top_k=int(search_topk))
            kb_hits = search_kb(search_query, lop=lop_filter, top_k=int(search_topk))

            res_c1, res_c2 = st.columns([1.2, 1], gap="large")
            with res_c1:
                st.markdown(f"##### 📚 Kết quả trong 7 cuốn SGK PDF ({len(sgk_hits)} đoạn)")
                for i, hit in enumerate(sgk_hits, start=1):
                    st.markdown(
                        f"<div class='chunk-card'>"
                        f"<strong>#{i} · {hit['source']} — Trang {hit['page']} (Lớp {hit['lop']})</strong> "
                        f"<span class='badge-chip badge-teal'>Độ liên quan: {hit['relevance_pct']}%</span><br/>"
                        f"<span style='font-size:0.9rem;color:#334155;'>{hit['text']}</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    with st.expander(f"👁️ Xem trang {hit['page']} của {hit['source']}"):
                        pb = cached_pdf_page_bytes(hit["source"], hit["page"], dpi=135)
                        if pb:
                            st.image(pb, caption=f"{hit['source']} - Trang {hit['page']}", width="stretch")

            with res_c2:
                st.markdown(f"##### 🗂️ Kết quả trong 530 mẫu chuẩn ViVQA ({len(kb_hits)} mẫu)")
                for i, hit in enumerate(kb_hits, start=1):
                    st.markdown(
                        f"<div class='chunk-card'>"
                        f"<strong>#{i} · STT{hit['stt']} (Lớp {hit['lop']})</strong> "
                        f"<span class='badge-chip badge-blue'>Độ liên quan: {hit['relevance_pct']}%</span><br/>"
                        f"<strong>Câu hỏi:</strong> {hit['cau_hoi']}<br/>"
                        f"<span style='font-size:0.86rem;color:#475569;'>{hit['cac_phuong_an']}</span><br/>"
                        f"<strong>Đáp án:</strong> {hit['dap_an_dung']}<br/>"
                        f"<span style='font-size:0.85rem;color:#0F766E;'><em>Giải thích:</em> {hit['giai_thich']}</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

    with sub_t3b:
        st.markdown("#### 📖 Duyệt trực tiếp 7 đầu Sách giáo khoa PDF (KHTN 6–9 & Sinh học 10–12)")
        pdf_files = sys_status["pdf_files"]
        if not pdf_files:
            st.warning("Chưa tìm thấy tệp PDF trong thư mục `data/SGK_PDF/`.")
        else:
            p_c1, p_c2, p_c3 = st.columns([2, 1, 1])
            with p_c1:
                chosen_pdf = st.selectbox("Chọn đầu sách giáo khoa:", pdf_files)
            max_pg = get_pdf_page_count(chosen_pdf)
            with p_c2:
                chosen_page = st.number_input("Số trang:", min_value=1, max_value=max(1, max_pg), value=min(10, max(1, max_pg)))
            with p_c3:
                render_dpi = st.selectbox("Độ nét hiển thị (DPI):", [110, 140, 180], index=1)

            st.caption(f"Tệp `{chosen_pdf}` gồm **{max_pg}** trang.")
            pg_bytes = cached_pdf_page_bytes(chosen_pdf, int(chosen_page), dpi=int(render_dpi))
            if pg_bytes:
                vc1, vc2, vc3 = st.columns([0.5, 2.5, 0.5])
                with vc2:
                    st.image(pg_bytes, caption=f"{chosen_pdf} — Trang {chosen_page}/{max_pg}", width="stretch")

    with sub_t3c:
        st.markdown("#### 📈 Tổng quan Bộ dữ liệu chuẩn hóa ViVQA-MMKG (663 mẫu, chia tầng 80/20)")
        if not all_df.empty:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Tổng số mẫu chuẩn", f"{len(all_df)}")
            k2.metric("Tập Train (Kho mẫu 80%)", f"{len(kb_df)}")
            k3.metric("Tập Test (Kiểm thử 20%)", f"{len(test_df)}")
            k4.metric("Tỷ lệ có ảnh Crop", f"{round((all_df['num_crops'] > 0).mean() * 100, 1)}%")

            kb_plot = kb_df.copy()
            kb_plot["Phân tập"] = "Train (80%)"
            test_plot = test_df.copy()
            test_plot["Phân tập"] = "Test (20%)"
            comb_plot = pd.concat([kb_plot, test_plot], ignore_index=True)

            dist_df = comb_plot.groupby(["Lớp", "Phân tập"]).size().reset_index(name="Số mẫu")
            dist_df["Khối lớp"] = dist_df["Lớp"].apply(lambda x: f"Lớp {int(x)}")

            ch1, ch2 = st.columns([1.2, 1])
            with ch1:
                fig_grade = px.bar(
                    dist_df,
                    x="Khối lớp",
                    y="Số mẫu",
                    color="Phân tập",
                    barmode="stack",
                    text_auto=True,
                    title="Phân bố 663 mẫu dữ liệu theo từng khối lớp (Train 80% / Test 20%)",
                    color_discrete_map={"Train (80%)": "#0F766E", "Test (20%)": "#0284C7"},
                )
                fig_grade.update_layout(height=380, margin=dict(l=20, r=20, t=50, b=20))
                st.plotly_chart(fig_grade, width="stretch")

            with ch2:
                if col_chude:
                    top_topics = (
                        all_df[col_chude]
                        .value_counts()
                        .head(10)
                        .reset_index()
                    )
                    top_topics.columns = ["Chủ đề", "Số mẫu"]
                    fig_topic = px.bar(
                        top_topics.sort_values("Số mẫu"),
                        x="Số mẫu",
                        y="Chủ đề",
                        orientation="h",
                        text_auto=True,
                        title="Top 10 Chủ đề Sinh học phổ biến nhất",
                        color_discrete_sequence=["#0D9488"],
                    )
                    fig_topic.update_layout(height=380, margin=dict(l=20, r=20, t=50, b=20))
                    st.plotly_chart(fig_topic, width="stretch")

            with st.expander("📋 Xem bảng dữ liệu chi tiết tập Test 20% (133 mẫu)"):
                show_cols = [c for c in ["STT", "Lớp", col_chude, col_cauhoi, col_dapan, "num_crops"] if c and c in test_df.columns]
                st.dataframe(test_df[show_cols], width="stretch", hide_index=True)

# ==============================================================================
# TAB 4: THỰC NGHIỆM ĐỐI CHỨNG 3 KỊCH BẢN (STEP 4 EVALUATION)
# ==============================================================================
with tab4:
    st.markdown("#### 📊 Thực nghiệm Đối chứng 3 Kịch bản & Xuất Báo cáo Chương 4")
    st.caption(
        "Đánh giá định lượng theo 4 chỉ số: Độ tương đồng ngữ nghĩa Câu hỏi (%), Độ tương đồng Đáp án (%), "
        "Trùng khớp từ khóa Token F1 (%) và Tỷ lệ trích dẫn chuẩn tên SGK + số trang (%)."
    )

    eval_csv_path = os.path.join(BASE_DIR, "outputs", "eval_3_scenarios_raw.csv")
    eval_xlsx_path = os.path.join(BASE_DIR, "outputs", "Bao_Cao_Thuc_Nghiem_3_Kich_Ban.xlsx")

    ev_c1, ev_c2, ev_c3 = st.columns([1.2, 1.4, 1.2])
    with ev_c1:
        n_per_grade = st.number_input(
            "Số mẫu kiểm thử mỗi khối lớp:",
            min_value=1,
            max_value=10,
            value=1,
            help="1 mẫu/lớp x 7 lớp = 7 mẫu (21 lượt sinh, ~2-3 phút). Đặt 5 mẫu/lớp để khớp cấu hình mặc định step4_evaluate.py (35 mẫu).",
        )
    with ev_c2:
        delay_sec = st.slider("Độ trễ giữa các lượt gọi API (giây):", min_value=0.5, max_value=5.0, value=1.5, step=0.5)
    with ev_c3:
        st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
        start_eval_btn = st.button("▶️ Chạy thực nghiệm 3 kịch bản ngay", type="primary", width="stretch")

    if start_eval_btn and not test_df.empty:
        valid_test = test_df[test_df["num_crops"] > 0].copy()
        eval_sample_df = pd.concat(
            [
                g.sample(n=min(len(g), int(n_per_grade)), random_state=42)
                for _, g in valid_test.groupby("Lớp")
            ],
            ignore_index=True,
        )

        if os.path.isfile(eval_csv_path):
            prev_df = pd.read_csv(eval_csv_path)
            done_keys = set(zip(prev_df["STT"].astype(str), prev_df["Kich_ban"]))
            records = prev_df.to_dict("records")
        else:
            done_keys = set()
            records = []

        scenarios = [
            ("1. Chỉ ảnh Image (Baseline 1)", False, False),
            ("2. Image + SGK PDF (Baseline 2)", False, True),
            ("3. Image + Crop + SGK + Mẫu (Đề xuất)", True, True),
        ]

        total_tasks = len(eval_sample_df) * len(scenarios)
        done_count = 0
        progress_bar = st.progress(0, text="Đang khởi động thực nghiệm đối chứng...")
        status_log = st.empty()

        for _, row in eval_sample_df.iterrows():
            stt = str(row["STT"])
            lop = int(row["Lớp"])
            img_p = resolve_path(row["local_img_path"])
            crops_p = [resolve_path(p) for p in str(row["local_crop_paths"]).split(";") if p and os.path.isfile(resolve_path(p))]
            gt_q_ev = str(row[col_cauhoi]) if col_cauhoi else ""
            gt_a_ev = str(row[col_dapan]) if col_dapan else ""

            for sc_name, sc_crop, sc_rag in scenarios:
                done_count += 1
                if (stt, sc_name) in done_keys:
                    progress_bar.progress(int(done_count / total_tasks * 100), text=f"Bỏ qua mẫu đã có: STT{stt} · {sc_name}")
                    continue

                status_log.info(f"[{done_count}/{total_tasks}] Đang chạy **STT{stt} (Lớp {lop})** — `{sc_name}`...")
                try:
                    d_ev = generate_biology_mcq_detailed(
                        img_path=img_p,
                        crop_paths=crops_p,
                        lop=lop,
                        use_crops=sc_crop,
                        use_rag=sc_rag,
                        top_k_sgk=top_k_sgk,
                        top_k_kb=top_k_kb,
                        temperature=temperature,
                        model_name=selected_model,
                        api_key=custom_api_key,
                    )
                    m_ev = compute_eval_metrics(d_ev["mcq"], gt_q_ev, gt_a_ev)
                    records.append({
                        "STT": stt,
                        "Lớp": lop,
                        "Kich_ban": sc_name,
                        "Cau_hoi_goc": gt_q_ev,
                        "Cau_hoi_AI": d_ev["mcq"].get("cau_hoi", ""),
                        "Dap_an_goc": gt_a_ev,
                        "Dap_an_AI": d_ev["mcq"].get("dap_an_dung", ""),
                        "Nguon_trich_dan": d_ev["mcq"].get("nguon_trich_dan", ""),
                        "Tuong_dong_Cau_hoi_%": m_ev["q_sim"],
                        "Tuong_dong_Dap_an_%": m_ev["a_sim"],
                        "Trung_khop_Tu_khoa_F1_%": m_ev["token_f1"],
                        "Trich_dan_chuan_%": m_ev["citation_ok"],
                    })
                    pd.DataFrame(records).to_csv(eval_csv_path, index=False, encoding="utf-8-sig")
                    time.sleep(float(delay_sec))
                except Exception as exc:
                    st.warning(f"Bỏ qua STT{stt} ({sc_name}) do lỗi: {exc}")

                progress_bar.progress(int(done_count / total_tasks * 100), text=f"Hoàn thành {done_count}/{total_tasks} lượt...")

        if records:
            final_ev_df = pd.DataFrame(records)
            summary_ev_df = (
                final_ev_df.groupby("Kich_ban", as_index=False)
                .agg(
                    So_mau_danh_gia=("STT", "count"),
                    Tuong_dong_Cau_hoi_TB=("Tuong_dong_Cau_hoi_%", "mean"),
                    Tuong_dong_Dap_an_TB=("Tuong_dong_Dap_an_%", "mean"),
                    Token_F1_TB=("Trung_khop_Tu_khoa_F1_%", "mean"),
                    Ty_le_trich_dan_SGK=("Trich_dan_chuan_%", "mean"),
                )
                .round(2)
            )
            with pd.ExcelWriter(eval_xlsx_path, engine="openpyxl") as writer:
                summary_ev_df.to_excel(writer, sheet_name="Bang_Tong_Hop_3_Kich_Ban", index=False)
                final_ev_df.to_excel(writer, sheet_name="Chi_Tiet_Tung_Cau", index=False)
            status_log.success(f"✅ Đã hoàn tất thực nghiệm và xuất báo cáo Excel tại `outputs/Bao_Cao_Thuc_Nghiem_3_Kich_Ban.xlsx`!")

    # Hiển thị bảng & biểu đồ kết quả nếu đã có tệp eval_3_scenarios_raw.csv
    if os.path.isfile(eval_csv_path):
        eval_raw_df = pd.read_csv(eval_csv_path).fillna("")
        if not eval_raw_df.empty:
            summary_df = (
                eval_raw_df.groupby("Kich_ban", as_index=False)
                .agg(
                    So_mau=("STT", "count"),
                    Tuong_dong_Cau_hoi_TB=("Tuong_dong_Cau_hoi_%", "mean"),
                    Tuong_dong_Dap_an_TB=("Tuong_dong_Dap_an_%", "mean"),
                    Token_F1_TB=("Trung_khop_Tu_khoa_F1_%", "mean"),
                    Ty_le_trich_dan_SGK=("Trich_dan_chuan_%", "mean"),
                )
                .round(2)
            )
            st.markdown("##### 📋 Bảng tổng hợp kết quả thực nghiệm đối chứng")
            st.dataframe(summary_df, width="stretch", hide_index=True)

            melted = summary_df.melt(
                id_vars=["Kich_ban"],
                value_vars=[
                    "Tuong_dong_Cau_hoi_TB",
                    "Tuong_dong_Dap_an_TB",
                    "Token_F1_TB",
                    "Ty_le_trich_dan_SGK",
                ],
                var_name="Chỉ số",
                value_name="Điểm (%)",
            )
            label_map = {
                "Tuong_dong_Cau_hoi_TB": "Tương đồng Câu hỏi (%)",
                "Tuong_dong_Dap_an_TB": "Tương đồng Đáp án (%)",
                "Token_F1_TB": "Token F1 (%)",
                "Ty_le_trich_dan_SGK": "Trích dẫn SGK chuẩn (%)",
            }
            melted["Chỉ số"] = melted["Chỉ số"].map(label_map)

            fig_eval = px.bar(
                melted,
                x="Chỉ số",
                y="Điểm (%)",
                color="Kich_ban",
                barmode="group",
                text_auto=".1f",
                title="So sánh hiệu năng 3 kịch bản Multimodal RAG (%)",
                color_discrete_sequence=["#94A3B8", "#0284C7", "#0F766E"],
            )
            fig_eval.update_layout(yaxis_range=[0, 108], height=420)
            st.plotly_chart(fig_eval, width="stretch")

            dl_e1, dl_e2 = st.columns(2)
            with dl_e1:
                st.download_button(
                    "⬇️ Tải dữ liệu thô CSV",
                    data=eval_raw_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="eval_3_scenarios_raw.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with dl_e2:
                if os.path.isfile(eval_xlsx_path):
                    with open(eval_xlsx_path, "rb") as xf:
                        st.download_button(
                            "⬇️ Tải Báo cáo Excel (Chương 4)",
                            data=xf.read(),
                            file_name="Bao_Cao_Thuc_Nghiem_3_Kich_Ban.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            width="stretch",
                        )

            with st.expander("🔍 Xem chi tiết từng câu hỏi đã đánh giá"):
                st.dataframe(eval_raw_df, width="stretch", hide_index=True)
    else:
        st.info(
            "Chưa có kết quả thực nghiệm lưu sẵn trong `outputs/eval_3_scenarios_raw.csv`. "
            "Nhấn **\"▶️ Chạy thực nghiệm 3 kịch bản ngay\"** ở trên (hoặc chạy `python src/step4_evaluate.py` trong Terminal) để tạo bảng đối chứng và biểu đồ."
        )

# ==============================================================================
# TAB 5: NGÂN HÀNG CÂU HỎI ĐÃ TẠO & QUẢN TRỊ HỆ THỐNG
# ==============================================================================
with tab5:
    sub_b1, sub_b2 = st.tabs([
        f"🗂️ Ngân hàng Câu hỏi đã tạo ({len(st.session_state['question_bank'])})",
        "🛠️ Kiểm tra & Quản trị Hệ thống",
    ])

    with sub_b1:
        bank = st.session_state["question_bank"]
        if not bank:
            st.info("Chưa có câu hỏi nào được lưu trong phiên này. Hãy tạo câu hỏi ở Tab 1 hoặc Tab 2 rồi nhấn **\"💾 Lưu vào Ngân hàng câu hỏi\"**.")
        else:
            bank_df = pd.DataFrame(bank)
            st.dataframe(
                bank_df[["saved_at", "source_tag", "lop", "muc_do", "cau_hoi", "dap_an_dung", "nguon_trich_dan"]],
                width="stretch",
                hide_index=True,
            )

            # Tạo đề thi định dạng Markdown/Text có đáp án cuối đề
            exam_lines = [
                "# ĐỀ KIỂM TRA TRẮC NGHIỆM SINH HỌC (SINH TỰ ĐỘNG BẰNG MULTIMODAL RAG)",
                f"Ngày xuất: {datetime.now().strftime('%d/%m/%Y %H:%M')}",
                "",
                "## PHẦN I: CÂU HỎI TRẮC NGHIỆM",
                "",
            ]
            for i, q in enumerate(bank, start=1):
                exam_lines.extend([
                    f"**Câu {i} (Lớp {q['lop']} - {q['muc_do'] or 'Chuẩn'}):** {q['cau_hoi']}",
                    f"- A. {q['phuong_an_a']}",
                    f"- B. {q['phuong_an_b']}",
                    f"- C. {q['phuong_an_c']}",
                    f"- D. {q['phuong_an_d']}",
                    "",
                ])
            exam_lines.extend(["---", "## PHẦN II: ĐÁP ÁN & GIẢI THÍCH CHI TIẾT", ""])
            for i, q in enumerate(bank, start=1):
                exam_lines.extend([
                    f"**Câu {i}:** {q['dap_an_dung']}",
                    f"- *Giải thích:* {q['giai_thich']}",
                    f"- *Nguồn SGK:* {q['nguon_trich_dan']}",
                    "",
                ])
            exam_md = "\n".join(exam_lines)

            ex1, ex2, ex3, ex4 = st.columns(4)
            with ex1:
                st.download_button(
                    "📄 Xuất Đề thi (.md)",
                    data=exam_md.encode("utf-8"),
                    file_name="De_Trac_Nghiem_Sinh_Hoc_RAG.md",
                    mime="text/markdown",
                    width="stretch",
                )
            with ex2:
                st.download_button(
                    "📊 Xuất bảng CSV",
                    data=bank_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="Ngan_Hang_Cau_Hoi_RAG.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with ex3:
                st.download_button(
                    "🧾 Xuất JSON",
                    data=json.dumps(bank, ensure_ascii=False, indent=2).encode("utf-8"),
                    file_name="Ngan_Hang_Cau_Hoi_RAG.json",
                    mime="application/json",
                    width="stretch",
                )
            with ex4:
                if st.button("🗑️ Xóa toàn bộ danh sách", width="stretch"):
                    st.session_state["question_bank"] = []
                    st.rerun()

    with sub_b2:
        st.markdown("#### 🛠️ Chẩn đoán tình trạng Dự án (Theo tài liệu Hướng dẫn)")
        diag_rows = [
            {"Thành phần": "Tệp cấu hình `.env` (GEMINI_API_KEY)", "Trạng thái": "✅ Đã sẵn sàng" if sys_status["api_key_configured"] else "❌ Thiếu", "Chi tiết": os.path.join(BASE_DIR, ".env")},
            {"Thành phần": "Bảng dữ liệu gốc 663 mẫu Excel", "Trạng thái": "✅ Đã sẵn sàng" if os.path.isfile(os.path.join(BASE_DIR, "data", "SINH_Data_DongBo_ChuanHoa_v2.xlsx")) else "❌ Thiếu", "Chi tiết": "data/SINH_Data_DongBo_ChuanHoa_v2.xlsx"},
            {"Thành phần": "Tập Train 80% / Test 20% (Step 1)", "Trạng thái": "✅ Đã sẵn sàng" if (not kb_df.empty and not test_df.empty) else "❌ Chưa chạy", "Chi tiết": f"Train: {len(kb_df)} mẫu | Test: {len(test_df)} mẫu"},
            {"Thành phần": "Kho vector ChromaDB — SGK PDF (Step 2)", "Trạng thái": "✅ Đã sẵn sàng" if sys_status["sgk_chunks"] > 0 else "❌ Trống", "Chi tiết": f"{sys_status['sgk_chunks']:,} đoạn văn bản từ {len(sys_status['pdf_files'])} tệp PDF"},
            {"Thành phần": "Kho vector ChromaDB — Mẫu ViVQA (Step 2)", "Trạng thái": "✅ Đã sẵn sàng" if sys_status["kb_samples"] > 0 else "❌ Trống", "Chi tiết": f"{sys_status['kb_samples']:,} mẫu chuẩn Few-shot"},
            {"Thành phần": "Mô hình nhúng Offline", "Trạng thái": "✅ Đang hoạt động", "Chi tiết": f"{sys_status['embed_model_name']} trên {sys_status['device']} ({sys_status['gpu_info']})"},
        ]
        st.dataframe(pd.DataFrame(diag_rows), width="stretch", hide_index=True)

        st.markdown("##### 🔄 Tác vụ bảo trì dữ liệu")
        m_btn1, m_btn2 = st.columns(2)
        with m_btn1:
            if st.button("🔄 Chạy lại Step 1 (Kiểm kê ảnh & Chia tập 80/20)", width="stretch"):
                with st.spinner("Đang chạy src/step1_prepare_data.py..."):
                    proc = subprocess.run(
                        [sys.executable, os.path.join(SRC_DIR, "step1_prepare_data.py")],
                        cwd=BASE_DIR,
                        capture_output=True,
                        text=True,
                    )
                if proc.returncode == 0:
                    st.success("✅ Chạy Step 1 thành công!")
                    st.code(proc.stdout)
                    st.cache_data.clear()
                else:
                    st.error(f"❌ Lỗi Step 1:\n{proc.stderr}")

        with m_btn2:
            if st.button("🧱 Chạy lại Step 2 (Xây dựng lại ChromaDB)", width="stretch"):
                with st.spinner("Đang mã hóa 7 cuốn SGK PDF và 530 mẫu ViVQA vào ChromaDB (có thể mất 1-3 phút)..."):
                    proc2 = subprocess.run(
                        [sys.executable, os.path.join(SRC_DIR, "step2_build_vectordb.py")],
                        cwd=BASE_DIR,
                        capture_output=True,
                        text=True,
                    )
                if proc2.returncode == 0:
                    sgk_c, kb_c = reload_chroma_collections()
                    st.success(f"✅ Xây dựng lại ChromaDB thành công ({sgk_c:,} đoạn SGK | {kb_c:,} mẫu ViVQA)!")
                    st.code(proc2.stdout[-1500:])
                    st.cache_data.clear()
                else:
                    st.error(f"❌ Lỗi Step 2:\n{proc2.stderr}")
