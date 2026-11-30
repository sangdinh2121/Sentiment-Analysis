# Lớp label_utils xử lý nhãn dùng chung
import re
import numpy as np
import pandas as pd

# Thứ tự nhãn thống nhất cho cả 3 mô hình
SENTIMENTS = ("Positive", "Negative", "Neutral")


# Trích xuất cảm xúc từ nhãn gốc
def extract_labels(label_text):
    if pd.isna(label_text):
        raise ValueError("Nhãn bị thiếu")

    label_text = str(label_text).strip()

    tags = re.findall(r"\{([^{}]+)\}", label_text)

    if not tags or not re.fullmatch(
        r"(?:\{[^{}]+\};?)+", label_text
    ):
        raise ValueError(f"Nhãn sai định dạng: {label_text}")

    sentiments = set()

    for tag in tags:
        # Không xem OTHERS là một nhãn cảm xúc
        if tag == "OTHERS":
            continue

        aspect, sep, sentiment = tag.rpartition("#")

        if not aspect or not sep or sentiment not in SENTIMENTS:
            raise ValueError(f"Nhãn không hợp lệ: {tag}")

        sentiments.add(sentiment)

    return [name for name in SENTIMENTS if name in sentiments]


# Chuyển một nhãn thành vector 3 phần tử
def encode_label(label_text):
    sentiments = extract_labels(label_text)

    return [
        int(name in sentiments)
        for name in SENTIMENTS
    ]


# Chuyển toàn bộ cột label thành ma trận nhãn
def encode_labels(labels):
    return np.asarray(
        [encode_label(label) for label in labels],
        dtype=np.int32
    )


# Chạy thử
if __name__ == "__main__":
    examples = [
        "{CAMERA#Positive};",
        "{BATTERY#Negative};",
        "{PRICE#Neutral};",
        "{CAMERA#Positive};{BATTERY#Negative};",
        "{OTHERS};"
    ]

    for example in examples:
        print(example, "->", encode_label(example))