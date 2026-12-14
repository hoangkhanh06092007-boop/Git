# 🧬 Hệ thống Multimodal RAG tự động tạo câu hỏi trắc nghiệm Sinh học (Lớp 6 – 12)

Hệ thống kết hợp nhận diện hình ảnh đa mức độ (**Image toàn cảnh + Crop vùng cắt trọng tâm**), cơ sở dữ liệu vector ngoại tuyến (**ChromaDB** lưu trữ 7 đầu sách giáo khoa PDF) và mô hình ngôn ngữ thị giác (**Gemini 3.5 Flash Lite**) để tự động biên soạn câu hỏi trắc nghiệm Sinh học chuẩn sư phạm kèm giải thích và trích dẫn số trang.

---

## 📁 1. Cấu trúc thư mục dự án

Đảm bảo thư mục `Do_An_ViVQA_RAG/` trên máy của bạn có đầy đủ cấu trúc sau:

```text
Do_An_ViVQA_RAG/
├── data/
│   ├── SINH_Data_DongBo_ChuanHoa_v2.xlsx    # Bảng siêu dữ liệu 663 mẫu chuẩn
│   ├── Image/                               # Ảnh gốc Lớp 6 -> Lớp 12 (STTxxxx.PNG)
│   ├── Crop/                                # Thư mục vùng cắt Lớp 6 -> Lớp 12 (STTxxxx/)
│   └── SGK_PDF/                             # 7 tệp PDF Sách giáo khoa (KHTN 6-9, Sinh 10-12)
├── src/
│   ├── step1_prepare_data.py                # Kiểm kê ảnh & chia tập 80/20 (Train/Test)
│   ├── step2_build_vectordb.py              # Lập chỉ mục SGK & mẫu chuẩn vào ChromaDB
│   ├── step3_rag_generate.py                # Luồng xử lý lõi Multimodal RAG 3 nhịp
│   ├── step4_evaluate.py                    # Thực nghiệm đối chứng 3 kịch bản & chấm điểm
│   └── app_demo.py                          # Giao diện Web tương tác bằng Streamlit
├── chroma_db/                               # Kho vector offline (tự tạo khi chạy Step 2)
├── outputs/                                 # Kết quả thực nghiệm & biểu đồ đánh giá
├── requirements.txt                         # Danh sách thư viện Python cần thiết
├── .env                                     # Chứa GEMINI_API_KEY cá nhân (tự tạo)
└── README.md                                # Tài liệu hướng dẫn này
```

---

## ⚙️ 2. Hướng dẫn cài đặt môi trường (Chỉ làm 1 lần đầu)

### Bước 1: Kiểm tra phiên bản Python
Yêu cầu cài đặt **Python 3.10 hoặc 3.11** (không nên dùng Python 3.13+ để tránh lỗi biên dịch gói `chromadb`). Kiểm tra bằng lệnh:
```bash
python --version
```

### Bước 2: Tạo và kích hoạt môi trường ảo (`venv`)
Mở Terminal tại thư mục gốc `Do_An_ViVQA_RAG/` và chạy:
```bash
python -m venv venv
```
Kích hoạt môi trường ảo:
* **Trên Windows (PowerShell / CMD):**
  ```powershell
  .\venv\Scripts\activate
  ```
* **Trên macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```
*(Khi thấy chữ `(venv)` xuất hiện ở đầu dòng lệnh là đã kích hoạt thành công).*

### Bước 3: Cài đặt thư viện
```bash
pip install --upgrade pip
pip install -r requirements.txt
```
> **Lưu ý về GPU NVIDIA:** Nếu máy bạn có card rời NVIDIA (như RTX 3050) và muốn tăng tốc độ mã hóa vector, hãy cài bản PyTorch hỗ trợ CUDA tại [pytorch.org](https://pytorch.org/get-started/locally/). Nếu máy không có GPU rời, thư viện mặc định sẽ tự động chạy trên CPU bình thường.

### Bước 4: Cấu hình khóa API (`GEMINI_API_KEY`)
1. Truy cập [Google AI Studio](https://aistudio.google.com/) bằng tài khoản Google cá nhân và nhấn **Create API key** để lấy mã miễn phí.
2. Tạo một tệp tên là `.env` ngay tại thư mục gốc `Do_An_ViVQA_RAG/` với nội dung:
   ```env
   GEMINI_API_KEY=dan_ma_api_key_cua_ban_vao_day
   ```
   *(Lưu ý: Mỗi thành viên nên dùng API Key riêng để tránh lỗi giới hạn lượt gọi `429 Rate Limit` khi chạy đồng thời).*

---

## 🚀 3. Quy trình chạy hệ thống

### Giai đoạn A: Chuẩn bị dữ liệu & Kho tri thức (Bỏ qua nếu đã copy sẵn thư mục `chroma_db/`)
```bash
# 1. Kiểm tra toàn vẹn dữ liệu và chia tập Train 80% / Test 20%
python src/step1_prepare_data.py

# 2. Nạp 7 cuốn SGK PDF và 530 mẫu chuẩn vào ChromaDB
python src/step2_build_vectordb.py
```

### Giai đoạn B: Chạy thử nghiệm và Mở giao diện Web Demo
* **Chạy kiểm tra nhanh trên 1 mẫu câu hỏi:**
  ```bash
  python src/step3_rag_generate.py
  ```
* **Khởi động ứng dụng Web Streamlit:**
  ```bash
  streamlit run src/app_demo.py
  ```
  Trình duyệt sẽ tự động mở giao diện tại địa chỉ `http://localhost:8501`.

* **Chạy thực nghiệm đối chứng 3 kịch bản (Tùy chọn):**
  ```bash
  python src/step4_evaluate.py
  ```

---

## 🛠️ 4. Xử lý một số lỗi thường gặp

| Hiện tượng lỗi | Nguyên nhân | Cách khắc phục |
| :--- | :--- | :--- |
| `Error 429: Resource Exhausted` | Gọi API quá nhanh vượt hạn mức miễn phí/phút. | Chờ khoảng 30–60 giây rồi chạy lại, hoặc dùng API Key của tài khoản Google khác. |
| `No module named 'fitz'` | Chưa cài hoặc cài nhầm gói `fitz` cũ thay vì `PyMuPDF`. | Chạy lệnh: `pip uninstall fitz` sau đó `pip install pymupdf`. |
| `CUDA out of memory` hoặc không nhận GPU | Máy không có card NVIDIA hoặc thiếu driver CUDA. | Hệ thống tự chuyển sang chạy CPU; hoặc đặt `device="cpu"` trong file code. |
| Trang Web ngừng chạy khi tắt VS Code | Tiến trình Streamlit chạy trong Terminal của VS Code. | Không tắt VS Code khi đang mở Web; hoặc chạy lệnh trong cửa sổ PowerShell riêng bên ngoài. |