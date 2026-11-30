from pathlib import Path
import pickle

import streamlit as st
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from label_utils import SENTIMENTS
from preprocessing import clean_text


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_models"


class HybridLSTMGRU(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=128,
        hidden_dim=128,
        num_classes=3,
        dropout=0.3
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=0
        )
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, lengths):
        x = x[:, :int(lengths.max())]
        output = self.embedding(x)

        output = pack_padded_sequence(
            output,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        output, _ = self.lstm(output)
        _, hidden = self.gru(output)

        output = self.dropout(hidden[-1])
        return self.fc(output)


@st.cache_resource
def load_naive_bayes():
    with open(MODEL_DIR / "naive_bayes.pkl", "rb") as file:
        model = pickle.load(file)

    with open(MODEL_DIR / "tfidf_vectorizer.pkl", "rb") as file:
        vectorizer = pickle.load(file)

    return model, vectorizer


@st.cache_resource
def load_lstm_gru():
    checkpoint = torch.load(
        MODEL_DIR / "best_hybrid_lstm_gru.pt",
        map_location="cpu",
        weights_only=False
    )

    model = HybridLSTMGRU(
        vocab_size=len(checkpoint["vocab"]) + 2,
        embed_dim=checkpoint["embed_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        num_classes=len(checkpoint["sentiments"]),
        dropout=checkpoint["dropout"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint["vocab"], checkpoint["thresholds"]


def predict_naive_bayes(text):
    model, vectorizer = load_naive_bayes()

    processed_text = clean_text(text) or "unk"
    vector = vectorizer.transform([processed_text])
    probabilities = model.predict_proba(vector)[0]

    return processed_text, probabilities, [0.5] * len(SENTIMENTS)


def predict_lstm_gru(text):
    model, vocab, thresholds = load_lstm_gru()

    processed_text = clean_text(text) or "unk"
    words = processed_text.lower().split()

    token_ids = [vocab.get(word, 1) for word in words] or [1]

    inputs = torch.tensor([token_ids], dtype=torch.long)
    lengths = torch.tensor([len(token_ids)], dtype=torch.long)

    with torch.no_grad():
        logits = model(inputs, lengths)
        probabilities = torch.sigmoid(logits).numpy()[0]

    return processed_text, probabilities, thresholds


st.set_page_config(
    page_title="Phân tích cảm xúc điện thoại",
    page_icon="📱",
    layout="centered"
)

st.title("📱 Phân tích cảm xúc review điện thoại")
st.write(
    "Dự đoán các nhãn cảm xúc: Positive, Negative và Neutral."
)

model_name = st.radio(
    "Chọn mô hình",
    ["Naive Bayes", "LSTM-GRU"],
    horizontal=True
)

review = st.text_area(
    "Nhập review",
    placeholder="Ví dụ: Máy đẹp, màn hình sáng nhưng pin khá yếu.",
    height=130
)

if st.button("Phân tích", type="primary", use_container_width=True):
    if not review.strip():
        st.warning("Vui lòng nhập một review.")
        st.stop()

    try:
        if model_name == "Naive Bayes":
            processed_text, probabilities, thresholds = predict_naive_bayes(review)
        else:
            processed_text, probabilities, thresholds = predict_lstm_gru(review)

        predicted_labels = [
            sentiment
            for sentiment, probability, threshold in zip(
                SENTIMENTS,
                probabilities,
                thresholds
            )
            if probability >= threshold
        ]

        st.subheader("Kết quả")

        if predicted_labels:
            st.success("Nhãn dự đoán: " + ", ".join(predicted_labels))
        else:
            st.info("Không có nhãn nào vượt ngưỡng dự đoán.")

        columns = st.columns(3)

        for column, sentiment, probability, threshold in zip(
            columns,
            SENTIMENTS,
            probabilities,
            thresholds
        ):
            column.metric(
                sentiment,
                f"{probability * 100:.2f}%"
            )
            column.caption(f"Ngưỡng: {threshold:.2f}")

        st.subheader("Xác suất từng nhãn")

        probability_data = {
            sentiment: float(probability)
            for sentiment, probability in zip(SENTIMENTS, probabilities)
        }

        st.bar_chart(probability_data)

        with st.expander("Văn bản sau tiền xử lý"):
            st.write(processed_text)

    except FileNotFoundError:
        st.error(
            "Không tìm thấy model. Hãy chạy train_naive_bayes.py "
            "và LSTM-GRU.py trước."
        )