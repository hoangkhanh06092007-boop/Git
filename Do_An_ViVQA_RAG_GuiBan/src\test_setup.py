import os
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 1. Kiểm tra đọc API Key từ file .env
load_dotenv(os.path.join(BASE_DIR, ".env"))
api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
if api_key == "dan_ma_api_key_cua_ban_vao_day":
    api_key = ""
print("1. Trạng thái API Key:", "Đã nhận diện thành công!" if api_key else "LỖI: Chưa cấu hình GEMINI_API_KEY trong .env")

# 2. Kiểm tra đọc file Excel 663 mẫu
excel_path = os.path.join(BASE_DIR, "data", "SINH_Data_DongBo_ChuanHoa_v2.xlsx")
if os.path.exists(excel_path):
    df = pd.read_excel(excel_path, sheet_name="TongHop_663Mau")
    print(f"2. Trạng thái dữ liệu Excel: Đọc thành công {len(df)} câu hỏi chuẩn!")
else:
    print("2. LỖI: Chưa chép file SINH_Data_DongBo_ChuanHoa_v2.xlsx vào thư mục data/")

# 3. Kiểm tra kết nối tới bộ não AI Gemini (có tự động dự phòng nếu 503)
if api_key:
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=20000, retry_options=types.HttpRetryOptions(attempts=1)),
    )
    for model_id in ["gemini-3.5-flash-lite", "gemini-3.5-flash"]:
        try:
            response = client.models.generate_content(
                model=model_id,
                contents="Chào bạn, hãy trả lời ngắn gọn 1 câu bằng tiếng Việt: Bào quan nào thực hiện quang hợp ở thực vật?",
            )
            print(f"3. Phản hồi từ Gemini AI ({model_id}):", response.text.strip())
            break
        except Exception as exc:
            print(f"   [Thông báo] {model_id} tạm bận ({str(exc)[:80]}), thử mô hình dự phòng...")
