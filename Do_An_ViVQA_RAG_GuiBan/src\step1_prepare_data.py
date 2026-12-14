import os
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 1. Đọc file Excel 663 mẫu chuẩn hóa
excel_path = os.path.join(BASE_DIR, "data", "SINH_Data_DongBo_ChuanHoa_v2.xlsx")
df = pd.read_excel(excel_path, sheet_name="TongHop_663Mau")


def map_local_paths(row):
    """Kiểm tra và nối đường dẫn tương đối chuẩn (tương thích mọi máy)."""
    lop = int(row["Lớp"])
    stt = int(row["STT"])
    raw_name = str(row["Thư mục ảnh trên Drive"]).strip()

    img_dir_rel = os.path.join("data", "Image", f"Lớp {lop}")
    img_dir_abs = os.path.join(BASE_DIR, img_dir_rel)
    candidates = [
        raw_name,
        f"STT{stt}.PNG",
        f"STT{stt}.png",
        f"STT{stt}.jpg",
        f"STT{stt}.jpeg",
    ]
    img_path = ""
    img_found = False
    for name in candidates:
        full_abs = os.path.join(img_dir_abs, name)
        if os.path.isfile(full_abs):
            img_path = os.path.join(img_dir_rel, name).replace("\\", "/")
            img_found = True
            break

    crop_dir_rel = os.path.join("data", "Crop", f"Lớp {lop}", f"STT{stt}")
    crop_dir_abs = os.path.join(BASE_DIR, crop_dir_rel)
    crop_files = []
    if os.path.isdir(crop_dir_abs):
        crop_files = [
            os.path.join(crop_dir_rel, f).replace("\\", "/")
            for f in sorted(os.listdir(crop_dir_abs))
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

    return pd.Series([img_path, img_found, len(crop_files), ";".join(crop_files)])


df[["local_img_path", "img_found", "num_crops", "local_crop_paths"]] = df.apply(
    map_local_paths, axis=1
)

# 3. In báo cáo kiểm tra dữ liệu trên ổ cứng
print("=== BÁO CÁO KIỂM TRA DỮ LIỆU ẢNH TRÊN Ổ CỨNG ===")
print(f"- Tổng số dòng trong Excel: {len(df)}")
print(f"- Số mẫu tìm thấy ảnh gốc (Image): {df['img_found'].sum()}/{len(df)}")
print(f"- Số mẫu có thư mục ảnh cắt (Crop): {(df['num_crops'] > 0).sum()}/{len(df)}")

print("\nThống kê chi tiết theo từng khối lớp:")
summary = df.groupby("Lớp").agg(
    Tong_mau=("STT", "count"),
    Co_Image=("img_found", "sum"),
    Co_Crop=("num_crops", lambda x: (x > 0).sum()),
)
print(summary)

# 4. Chia dữ liệu 80% Kho mẫu (Train) - 20% Đề kiểm tra (Test) đều theo từng lớp
kb_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["Lớp"],
)

out_dir = os.path.join(BASE_DIR, "outputs")
os.makedirs(out_dir, exist_ok=True)
kb_path = os.path.join(out_dir, "vivqa_kb_80pct.csv")
test_path = os.path.join(out_dir, "vivqa_test_20pct.csv")

kb_df.to_csv(kb_path, index=False, encoding="utf-8-sig")
test_df.to_csv(test_path, index=False, encoding="utf-8-sig")

print("\n=== CHIA DỮ LIỆU THÀNH CÔNG ===")
print(f"- Tập Kho mẫu chuẩn (80%): {len(kb_df)} mẫu -> outputs/vivqa_kb_80pct.csv")
print(f"- Tập Đề thi sát hạch (20%): {len(test_df)} mẫu -> outputs/vivqa_test_20pct.csv")
