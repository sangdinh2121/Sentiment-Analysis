import pandas as pd
import re
import unicodedata
from pathlib import Path

# Thư viện tách từ ghép tiếng Việt pyvi
from pyvi import ViTokenizer
from label_utils import SENTIMENTS, encode_labels

BASE_DIR = Path(__file__).resolve().parent

input_dir = BASE_DIR / "data/raw"
output_dir = BASE_DIR / "data/processed"

output_dir.mkdir(parents=True, exist_ok=True)

files = ["Train.csv", "Dev.csv", "Test.csv"]

# 1. Từ điển chuẩn hóa tiếng Việt
TEENCODE_DICT = {
    # Phủ định
    "k": "không",
    "ko": "không",
    "kh": "không",
    "khong": "không",
    "khg": "không",
    "hok": "không",
    "hong": "không",
    "hông": "không",

    # Viết tắt
    "dc": "được",
    "đc": "được",
    "dk": "được",
    "đk": "được",
    "dt": "điện thoại",
    "dthoai": "điện thoại",
    "đt": "điện thoại",
    "sp": "sản phẩm",
    "tgdd": "thế giới di động",
    "nv": "nhân viên",
    "tks": "cảm ơn",
    "bt": "bình thường",
    "bth": "bình thường",

    # Khen / chê
    "ok": "tốt",
    "oke": "tốt",
    "oki": "tốt",
    "okay": "tốt",
    "lag": "giật",
    "sac": "sạc"
}

# 2. Làm sạch và chuẩn hóa văn bản
def clean_text(text):

    if pd.isna(text):
        return ""

    # Chuẩn hóa Unicode
    text = unicodedata.normalize("NFC", str(text))

    # Chuyển chữ thường
    text = text.lower()

    # Xóa URL
    text = re.sub(
        r"https?://\S+|www\.\S+", " ", text
    )

    # Xóa email
    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.\w+\b",
        " ",
        text
    )

    # Xóa số điện thoại
    text = re.sub(r"\b\d{10,11}\b", " ", text)

    # Rút gọn ký tự kéo dài
    text = re.sub(
        r"([a-zà-ỹ])\1{2,}", r"\1", text
    )

    # Xóa ký tự đặc biệt
    text = re.sub(r"[^\w\s]", " ", text)

    # Chuẩn hóa cụm từ
    text = re.sub(
        r"\bpin\s+trâu\b",
        "pin khỏe",
        text
    )

    # Chuẩn hóa teencode
    words = text.split()

    words = [
        TEENCODE_DICT.get(word, word)
        for word in words
    ]

    text = " ".join(words)

    # Tách từ tiếng Việt
    text = ViTokenizer.tokenize(text)

    # Chuẩn hóa khoảng trắng
    text = re.sub(r"\s+", " ", text).strip()

    return text

# 3. Xử lý từng file CSV
def main():

    for filename in files:

        df = pd.read_csv(input_dir / filename)

        print(f"\n========== {filename} ==========")

        print("Kích thước ban đầu:", df.shape)
        print("Giá trị thiếu:", df.isnull().sum().sum())
        print("Dòng trùng:", df.duplicated().sum())

        # Kiểm tra dữ liệu thay vì âm thầm loại bỏ
        if df["comment"].isna().any():
            raise ValueError(
                f"{filename} có comment bị thiếu"
            )

        if df["label"].isna().any():
            raise ValueError(
                f"{filename} có label bị thiếu"
            )

        # Làm sạch bình luận
        df["comment"] = df["comment"].apply(clean_text)

        # Giữ đủ số lượng dữ liệu
        # Dùng token thay thế nếu văn bản rỗng
        empty_count = (df["comment"] == "").sum()

        df.loc[
            df["comment"] == "", "comment"
        ] = "unk"

        # Mã hóa nhãn gốc thành 3 nhãn
        labels = encode_labels(df["label"])

        for i, sentiment in enumerate(SENTIMENTS):
            df[sentiment] = labels[:, i]

        # Lưu dữ liệu đã xử lý
        output_path = output_dir / filename

        df.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig"
        )

        print("Kích thước sau xử lý:", df.shape)
        print("Comment rỗng sau làm sạch:", empty_count)

        print("\nPhân bố cảm xúc:")

        print(df[list(SENTIMENTS)].sum())

        print("Đã lưu tại:", output_path)


if __name__ == "__main__":
    main()
