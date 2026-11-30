from collections import Counter
from copy import deepcopy
from pathlib import Path
import re
import numpy as np
import pandas as pd
from pyvi import ViTokenizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import precision_score, recall_score, f1_score

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence

# 1. Đọc dữ liệu và mã hóa ba cảm xúc ở cấp bình luận
from label_utils import SENTIMENTS, encode_labels
from evaluate import (
    evaluate_model,
    plot_loss,
    save_predictions
)
MAX_WORDS = 10000


def read_split(path):
    frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    texts = frame["comment"].tolist()

    targets = encode_labels(
        frame["label"]
    ).astype(np.float32)

    if any(not text.strip() for text in texts):
        raise ValueError(
            f"{path.name} có bình luận rỗng"
        )
    # Kiểm tra kích thước dữ liệu và nhãn
    if len(texts) != len(targets):
        raise ValueError(
            f"{path.name}: số bình luận và số nhãn không khớp"
        )

    others_only = (
            targets.sum(axis=1) == 0
    ).sum()

    print(
        f"{path.name}: dùng "
        f"{len(texts)}/{len(frame)} bình luận, "
        f"trong đó có {others_only} dòng chỉ có OTHERS."
    )

    return texts, targets


def tokenize_vi(text):
    return text.lower().split()


# 2. Chuyển chuỗi từ thành PyTorch Tensor và DataLoader
def make_loader(texts, targets, vocab, shuffle=False):
    # Giữ toàn bộ từ của mỗi bình luận. ID 0 là padding, ID 1 là từ ngoài từ điển.
    sequences = [torch.tensor([vocab.get(word, 1) for word in words] or [1],dtype=torch.long) for words in texts]
    lengths = torch.tensor([len(seq) for seq in sequences])
    padded = nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0)
    dataset = TensorDataset(padded, lengths, torch.from_numpy(targets))
    return DataLoader(dataset, batch_size=64, shuffle=shuffle)

# Tìm Threshold tối ưu riêng cho từng cảm xúc trên tập Dev
def tune_thresholds(y_true, probabilities):

    # Kiểm tra các ngưỡng từ 0.05 đến 0.95
    threshold_range = np.arange(5, 96) / 100

    best_thresholds = []

    print("\n===== THRESHOLD TUNING =====")

    for i, sentiment in enumerate(SENTIMENTS):

        best_threshold = 0.5

        # F1-score tại ngưỡng mặc định
        baseline_predictions = (
            probabilities[:, i] >= 0.5
        ).astype(int)

        baseline_f1 = f1_score(
            y_true[:, i],
            baseline_predictions,
            zero_division=0
        )

        best_f1 = baseline_f1

        # Duyệt qua từng Threshold
        for threshold in threshold_range:

            predictions = (
                probabilities[:, i] >= threshold
            ).astype(int)

            score = f1_score(
                y_true[:, i],
                predictions,
                zero_division=0
            )

            # Lưu Threshold có F1-score cao nhất
            if score > best_f1:
                best_f1 = score
                best_threshold = threshold

            # Nếu F1 bằng nhau, ưu tiên ngưỡng gần 0.5
            elif np.isclose(score, best_f1):
                if abs(threshold - 0.5) < abs(best_threshold - 0.5):
                    best_threshold = threshold

        best_thresholds.append(best_threshold)

        print(f"\nCảm xúc: {sentiment}")
        print(f"Threshold mặc định: 0.50")
        print(f"Threshold tối ưu: {best_threshold:.2f}")
        print(f"F1 trước tinh chỉnh: {baseline_f1:.4f}")
        print(f"F1 sau tinh chỉnh: {best_f1:.4f}")
        print(f"Mức cải thiện: {best_f1 - baseline_f1:+.4f}")

    return np.asarray(best_thresholds)

# So sánh Precision, Recall và F1 trước và sau tinh chỉnh
def compare_thresholds(
    y_true,
    baseline_predictions,
    tuned_predictions,
    best_thresholds
):

    results = []

    for i, sentiment in enumerate(SENTIMENTS):

        true = y_true[:, i]
        baseline = baseline_predictions[:, i]
        tuned = tuned_predictions[:, i]

        results.append({
            "Sentiment": sentiment,
            "Default Threshold": 0.5,
            "Best Threshold": best_thresholds[i],

            "Precision Before": precision_score(
                true, baseline, zero_division=0
            ),

            "Precision After": precision_score(
                true, tuned, zero_division=0
            ),

            "Recall Before": recall_score(
                true, baseline, zero_division=0
            ),

            "Recall After": recall_score(
                true, tuned, zero_division=0
            ),

            "F1 Before": f1_score(
                true, baseline, zero_division=0
            ),

            "F1 After": f1_score(
                true, tuned, zero_division=0
            )
        })

    df = pd.DataFrame(results)

    df["F1 Improvement"] = (
        df["F1 After"] - df["F1 Before"]
    )

    print("\n===== THRESHOLD COMPARISON =====")
    print(df.round(4).to_string(index=False))

    result_dir = Path(__file__).resolve().parent / "results"
    result_dir.mkdir(exist_ok=True)

    df.to_csv(
        result_dir / "LSTM_GRU_threshold_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return df


# 3. Xây dựng mô hình LSTM + GRU kết hợp

class HybridLSTMGRU(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_classes=len(SENTIMENTS), dropout=0.3):
        super(HybridLSTMGRU, self).__init__()

        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embed_dim, padding_idx=0)

        # LSTM layer (trả về toàn bộ sequence)
        self.lstm = nn.LSTM(input_size=embed_dim, hidden_size=hidden_dim, batch_first=True)

        # GRU layer (nhận đầu vào là chuỗi từ LSTM)
        self.gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim, batch_first=True)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, lengths):
        # x: (batch_size, seq_len)
        x = x[:, :int(lengths.max())]
        out = self.embedding(x)  # -> (batch_size, seq_len, embed_dim)
        # Bỏ qua padding để hidden state cuối ứng với từ cuối của bình luận.
        out = pack_padded_sequence(out, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(out)  # -> (batch_size, seq_len, hidden_dim)
        out, hn = self.gru(out)  # -> out: (batch_size, seq_len, hidden_dim), hn: (1, batch_size, hidden_dim)

        # Lấy hidden state cuối cùng của GRU
        last_hidden = hn[-1]  # -> (batch_size, hidden_dim)

        out = self.dropout(last_hidden)
        logits = self.fc(out)  # -> (batch_size, num_classes)
        return logits


# Ưu tiên thư mục dữ liệu đã xử lý của dự án, sau đó xét thư mục chứa script.
splits = ("Train", "Dev", "Test")
script_dir = Path(__file__).resolve().parent
candidates = (Path("data/processed"), script_dir / "data/processed", script_dir)
data_dir = next((folder for folder in candidates
                 if all((folder / f"{split}.csv").is_file() for split in splits)), None)
if data_dir is None:
    raise FileNotFoundError("Cần đủ Train.csv, Dev.csv và Test.csv trong data/processed hoặc cạnh script.")

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train_texts, y_train = read_split(data_dir / "Train.csv")
dev_texts, y_dev = read_split(data_dir / "Dev.csv")
test_texts, y_test = read_split(data_dir / "Test.csv")
train_tokens = [tokenize_vi(text) for text in train_texts]

# Chỉ học từ điển trên Train để thông tin từ Dev và Test không lọt vào mô hình.
counts = Counter(word for words in train_tokens for word in words)
vocab = {word: i for i, (word, _) in enumerate(counts.most_common(MAX_WORDS - 2), start=2)}
train_loader = make_loader(train_tokens, y_train, vocab, shuffle=True)
dev_loader = make_loader([tokenize_vi(text) for text in dev_texts], y_dev, vocab)
test_loader = make_loader([tokenize_vi(text) for text in test_texts], y_test, vocab)
model = HybridLSTMGRU(vocab_size=len(vocab) + 2).to(device)

# 4. Định nghĩa hàm mất mát và bộ tối ưu hóa

criterion = nn.BCEWithLogitsLoss()  # Tích hợp sẵn Sigmoid + Binary Cross Entropy cho ổn định số học
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

EPOCHS = 10
PATIENCE = 3
best_val_loss = float("inf")
best_weights = None
patience_counter = 0
# Lưu lịch sử huấn luyện
train_losses = []
val_losses = []

# 5. Huấn luyện mô hình với Early Stopping

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    for inputs, lengths, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs, lengths)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * inputs.size(0)

    train_loss /= len(train_loader.dataset)

    # Đánh giá trên tập Dev
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for inputs, lengths, targets in dev_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs, lengths)
            loss = criterion(outputs, targets)
            val_loss += loss.item() * inputs.size(0)

    val_loss /= len(dev_loader.dataset)
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    print(f"Epoch {epoch + 1:02d}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    # Early Stopping check
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        best_weights = deepcopy(model.state_dict())
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print("Early stopping triggered!")
            break

# 6. Đánh giá mô hình trên tập Test

if best_weights is None:
    raise RuntimeError("Chưa ghi nhận được bộ trọng số tốt nhất trên tập Dev.")
model.load_state_dict(best_weights)
model.eval()

# 6.1. Dự đoán xác suất trên tập Dev
all_dev_probs = []

with torch.no_grad():
    for inputs, lengths, _ in dev_loader:

        inputs = inputs.to(device)

        logits = model(inputs, lengths)

        probs = torch.sigmoid(logits)

        all_dev_probs.append(
            probs.cpu().numpy()
        )

dev_probabilities = np.vstack(all_dev_probs)

# 6.2. Tìm Threshold tối ưu trên tập Dev
best_thresholds = tune_thresholds(
    y_dev,
    dev_probabilities
)

print("\n===== BEST THRESHOLDS =====")

for sentiment, threshold in zip(
    SENTIMENTS, best_thresholds
):
    print(f"{sentiment}: {threshold:.2f}")

# Tạo thư mục lưu mô hình
model_dir = script_dir / "saved_models"

model_dir.mkdir(exist_ok=True)

# Lưu trọng số và cấu hình mô hình

torch.save({
    "model_state_dict": model.state_dict(),
    "vocab": vocab,
    "sentiments": list(SENTIMENTS),
    "embed_dim": 128,
    "hidden_dim": 128,
    "dropout": 0.3,

    # Lưu ngưỡng mặc định
    "threshold": 0.5,

    # Lưu ngưỡng tối ưu của từng cảm xúc
    "thresholds": best_thresholds.tolist()

}, model_dir / "best_hybrid_lstm_gru.pt")


print("\nĐã lưu mô hình LSTM-GRU.")


# 7. Dự đoán trên tập Test
all_probs = []

with torch.no_grad():
    for inputs, lengths, _ in test_loader:
        inputs = inputs.to(device)

        logits = model(inputs, lengths)

        # Chuyển logits thành xác suất
        probs = torch.sigmoid(logits)

        all_probs.append(probs.cpu().numpy())

probabilities_hybrid = np.vstack(all_probs)

# 8. Dự đoán trước và sau Threshold Tuning

# Ngưỡng mặc định 0.5
predictions_baseline = (
    probabilities_hybrid >= 0.5
).astype(int)

# Ngưỡng tối ưu riêng cho từng cảm xúc
predictions_tuned = (
    probabilities_hybrid >= best_thresholds.reshape(1, -1)
).astype(int)

# 9. Đánh giá mô hình trước Threshold Tuning
evaluate_model(
    "LSTM_GRU",
    y_test,
    predictions_baseline
)

# Đánh giá mô hình sau Threshold Tuning
evaluate_model(
    "LSTM_GRU_Tuned",
    y_test,
    predictions_tuned
)

# 10. Lưu kết quả dự đoán trước Threshold Tuning
save_predictions(
    "LSTM_GRU",
    test_texts,
    y_test,
    probabilities_hybrid
)

# Lưu kết quả dự đoán sau Threshold Tuning
save_predictions(
    "LSTM_GRU_Tuned",
    test_texts,
    y_test,
    probabilities_hybrid,
    thresholds=best_thresholds
)

# 11. So sánh kết quả trước và sau tinh chỉnh
threshold_results = compare_thresholds(
    y_test,
    predictions_baseline,
    predictions_tuned,
    best_thresholds
)

# 12. Vẽ biểu đồ quá trình huấn luyện
if train_losses and val_losses:
    plot_loss(
        "LSTM_GRU",
        train_losses,
        val_losses
    )

print("\nĐã hoàn thành đánh giá LSTM-GRU.")
