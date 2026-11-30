
# Chạy bằng: %run /content/Sentiment-Analysis/phoBert.py
# Nhớ chạy preprocessing trước nha ae thiện lành , không thì không có data mà build đâu :D
import importlib.util
import subprocess
import sys
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from pyvi import ViTokenizer
from torch.utils.data import Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)


# CẤU HÌNH 

PROJECT_PATH = Path(__file__).resolve().parent
DATA_PATH = PROJECT_PATH / "data" / "processed"
MODEL_NAME = "vinai/phobert-base"

MODEL_OUTPUT_PATH = PROJECT_PATH / "phobert_model"
TRAIN_OUTPUT_PATH = PROJECT_PATH / "outputs"

MAX_LENGTH = 256
BATCH_SIZE = 16
EPOCHS = 8
LEARNING_RATE = 2e-5
SEED = 42

LABEL_COLUMNS = ["Positive", "Negative", "Neutral"]

# Các mức threshold dùng để thử nghiệm trên tập Dev
THRESHOLD_CANDIDATES = np.arange(0.10, 0.901, 0.025)


# ĐỌC DỮ LIỆU 

def load_data():
    """Đọc 3 tập dữ liệu và kiểm tra các cột cần thiết."""

    data = {}

    for split in ["Train", "Dev", "Test"]:
        path = DATA_PATH / f"{split}.csv"

        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {path}")

        df = pd.read_csv(path)

        required_columns = {"comment", *LABEL_COLUMNS}
        missing = required_columns - set(df.columns)

        if missing:
            raise ValueError(f"{split}.csv thiếu các cột: {missing}")

        # Kiểm tra nhãn chỉ chứa 0 và 1
        for label in LABEL_COLUMNS:
            df[label] = pd.to_numeric(df[label], errors="coerce")

            if df[label].isna().any() or not df[label].isin([0, 1]).all():
                raise ValueError(f"Dữ liệu nhãn {label} không hợp lệ.")

        data[split] = df

    return data["Train"], data["Dev"], data["Test"]


def prepare_labels(train_df, dev_df, test_df):
    """Chuyển các nhãn thành dạng multi-label."""

    y_train = train_df[LABEL_COLUMNS].to_numpy(dtype=np.float32)
    y_dev = dev_df[LABEL_COLUMNS].to_numpy(dtype=np.float32)
    y_test = test_df[LABEL_COLUMNS].to_numpy(dtype=np.float32)

    print("\n===== THỐNG KÊ DỮ LIỆU =====")

    for name, df, labels in [
        ("Train", train_df, y_train),
        ("Dev", dev_df, y_dev),
        ("Test", test_df, y_test)
    ]:
        print(f"\n{name}: {len(df):,} mẫu")

        for i, label in enumerate(LABEL_COLUMNS):
            print(f"{label}: {int(labels[:, i].sum()):,}")

    return y_train, y_dev, y_test


# TIỀN XỬ LÝ

class PhoBERTDataset(Dataset):

    def __init__(self, texts, labels, tokenizer):
        self.texts = [
            "" if pd.isna(text) else str(text)
            for text in texts
        ]
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Tách từ tiếng Việt trước khi đưa vào PhoBERT
        text = ViTokenizer.tokenize(self.texts[idx])

        encoded = self.tokenizer(
            text,
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        item = {
            key: value.squeeze(0)
            for key, value in encoded.items()
        }

        item["labels"] = self.labels[idx]

        return item


# ĐÁNH GIÁ MÔ HÌNH 

def sigmoid_np(logits):
    """Chuyển logits thành xác suất trong khoảng 0 đến 1."""

    logits = np.clip(logits, -50, 50)
    return 1 / (1 + np.exp(-logits))


def compute_metrics(eval_pred):
    """Tính các chỉ số đánh giá trong quá trình huấn luyện."""

    logits, labels = eval_pred

    if isinstance(logits, tuple):
        logits = logits[0]

    predictions = (sigmoid_np(logits) >= 0.5).astype(int)
    labels = np.asarray(labels).astype(int)

    return {
        "precision_micro": precision_score(
            labels, predictions, average="micro", zero_division=0
        ),
        "recall_micro": recall_score(
            labels, predictions, average="micro", zero_division=0
        ),
        "f1_micro": f1_score(
            labels, predictions, average="micro", zero_division=0
        ),
        "f1_macro": f1_score(
            labels, predictions, average="macro", zero_division=0
        ),
        "subset_accuracy": accuracy_score(labels, predictions)
    }


def optimize_thresholds(dev_probs, y_dev):
    """Tìm threshold tốt nhất cho từng nhãn dựa trên tập Dev."""

    thresholds = []

    for i, label in enumerate(LABEL_COLUMNS):

        best_threshold = 0.5
        best_f1 = -1

        # Nếu số mẫu dương quá ít thì giữ threshold mặc định
        if y_dev[:, i].sum() < 5:
            thresholds.append(best_threshold)
            continue

        for threshold in THRESHOLD_CANDIDATES:

            predictions = (dev_probs[:, i] >= threshold).astype(int)

            score = f1_score(
                y_dev[:, i],
                predictions,
                zero_division=0
            )

            if score > best_f1:
                best_f1 = score
                best_threshold = threshold

        thresholds.append(float(best_threshold))

        print(
            f"{label}: threshold = {best_threshold:.3f}, "
            f"Dev F1 = {best_f1:.4f}"
        )

    return np.array(thresholds)


def print_metrics(title, y_true, y_pred):
    """In các chỉ số đánh giá trên tập dữ liệu."""

    print(f"\n===== {title} =====")

    print("Precision Micro:",
          f"{precision_score(y_true, y_pred, average='micro', zero_division=0):.4f}")

    print("Recall Micro:   ",
          f"{recall_score(y_true, y_pred, average='micro', zero_division=0):.4f}")

    print("F1 Micro:       ",
          f"{f1_score(y_true, y_pred, average='micro', zero_division=0):.4f}")

    print("F1 Macro:       ",
          f"{f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}")

    print("Subset Accuracy:",
          f"{accuracy_score(y_true, y_pred):.4f}")


# HUẤN LUYỆN 

def main():

    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # Đọc dữ liệu
    train_df, dev_df, test_df = load_data()

    y_train, y_dev, y_test = prepare_labels(
        train_df, dev_df, test_df
    )

    # Khởi tạo tokenizer và mô hình PhoBERT
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=False
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_COLUMNS),
        problem_type="multi_label_classification",
        id2label={i: label for i, label in enumerate(LABEL_COLUMNS)},
        label2id={label: i for i, label in enumerate(LABEL_COLUMNS)}
    )

    # Chuẩn bị dữ liệu cho mô hình
    train_dataset = PhoBERTDataset(
        train_df["comment"], y_train, tokenizer
    )

    dev_dataset = PhoBERTDataset(
        dev_df["comment"], y_dev, tokenizer
    )

    test_dataset = PhoBERTDataset(
        test_df["comment"], y_test, tokenizer
    )

    # Cấu hình quá trình huấn luyện
    training_args = TrainingArguments(
        output_dir=str(TRAIN_OUTPUT_PATH),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        warmup_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=50,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=SEED,
        data_seed=SEED
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=2)
        ]
    )

    # Bắt đầu fine-tuning
    print("\n===== BẮT ĐẦU HUẤN LUYỆN =====")
    trainer.train()

    # Lưu mô hình và tokenizer
    MODEL_OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    trainer.save_model(str(MODEL_OUTPUT_PATH))
    tokenizer.save_pretrained(str(MODEL_OUTPUT_PATH))

    print("\nĐã lưu mô hình:", MODEL_OUTPUT_PATH)

    # Dự đoán trên Dev và Test
    dev_output = trainer.predict(dev_dataset)
    test_output = trainer.predict(test_dataset)

    dev_logits = dev_output.predictions
    test_logits = test_output.predictions

    if isinstance(dev_logits, tuple):
        dev_logits = dev_logits[0]

    if isinstance(test_logits, tuple):
        test_logits = test_logits[0]

    dev_probs = sigmoid_np(dev_logits)
    test_probs = sigmoid_np(test_logits)

    y_dev = y_dev.astype(int)
    y_test = y_test.astype(int)

    # Tối ưu threshold trên Dev
    print("\n===== TỐI ƯU THRESHOLD =====")

    thresholds = optimize_thresholds(dev_probs, y_dev)

    # So sánh hai cách dự đoán
    baseline_predictions = (test_probs >= 0.5).astype(int)

    tuned_predictions = (
        test_probs >= thresholds.reshape(1, -1)
    ).astype(int)

    print_metrics(
        "TEST - Threshold mặc định 0.5",
        y_test,
        baseline_predictions
    )

    print_metrics(
        "TEST - Threshold tối ưu trên Dev",
        y_test,
        tuned_predictions
    )

    # Báo cáo kết quả theo từng nhãn
    print("\n===== BÁO CÁO THEO TỪNG NHÃN =====")

    print(classification_report(
        y_test,
        tuned_predictions,
        target_names=LABEL_COLUMNS,
        zero_division=0,
        digits=4
    ))

    # Lưu threshold để sử dụng khi dự đoán dữ liệu mới
    thresholds_path = MODEL_OUTPUT_PATH / "thresholds.json"

    with open(thresholds_path, "w", encoding="utf-8") as f:
        json.dump(
            dict(zip(LABEL_COLUMNS, thresholds.tolist())),
            f,
            ensure_ascii=False,
            indent=4
        )

    print("Đã lưu threshold:", thresholds_path)


if __name__ == "__main__":
    main()
