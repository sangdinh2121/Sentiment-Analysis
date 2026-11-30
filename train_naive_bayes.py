import pandas as pd
import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score

from label_utils import SENTIMENTS, encode_labels
from preprocessing import clean_text
from evaluate import evaluate_model, save_predictions

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_models"

MODEL_DIR.mkdir(exist_ok=True)

# 1. Hàm dự đoán bình luận mới
def predict_review(text, model, tfidf):

    text = clean_text(text)

    if not text:
        text = "unk"

    text_vector = tfidf.transform([text])

    probabilities = model.predict_proba(
        text_vector
    )[0]

    return {
        name: float(probabilities[i])
        for i, name in enumerate(SENTIMENTS)
    }


def main():

    # 2. Đọc dữ liệu
    train = pd.read_csv(
        BASE_DIR / "data/processed/Train.csv"
    )

    dev = pd.read_csv(
        BASE_DIR / "data/processed/Dev.csv"
    )

    test = pd.read_csv(
        BASE_DIR / "data/processed/Test.csv"
    )

    # 3. Khởi tạo TF-IDF
    tfidf = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=10000
    )

    # Chỉ fit trên tập Train
    X_train = tfidf.fit_transform(
        train["comment"].astype(str)
    )

    X_dev = tfidf.transform(
        dev["comment"].astype(str)
    )

    X_test = tfidf.transform(
        test["comment"].astype(str)
    )

    print("Train:", X_train.shape)
    print("Dev:", X_dev.shape)
    print("Test:", X_test.shape)

    # 4. Mã hóa nhãn cảm xúc
    y_train = encode_labels(train["label"])
    y_dev = encode_labels(dev["label"])
    y_test = encode_labels(test["label"])

    # 5. Huấn luyện mô hình
    model = OneVsRestClassifier(
        MultinomialNB(alpha=0.5)
    )

    print("\nĐang huấn luyện Naive Bayes...")

    model.fit(X_train, y_train)

    # 6. Đánh giá trên Dev
    dev_probs = model.predict_proba(X_dev)

    dev_predictions = (
        dev_probs >= 0.5
    ).astype(int)

    print(
        "DEV Accuracy:",
        accuracy_score(y_dev, dev_predictions)
    )

    # 7. Đánh giá trên Test
    test_probs = model.predict_proba(X_test)

    test_predictions = (
        test_probs >= 0.5
    ).astype(int)

    evaluate_model(
        "Naive_Bayes",
        y_test,
        test_predictions
    )

    save_predictions(
        "Naive_Bayes",
        test["comment"].tolist(),
        y_test,
        test_probs
    )

    # 8. Lưu mô hình
    with open(
        MODEL_DIR / "naive_bayes.pkl", "wb"
    ) as file:
        pickle.dump(model, file)

    with open(
        MODEL_DIR / "tfidf_vectorizer.pkl", "wb"
    ) as file:
        pickle.dump(tfidf, file)

    print("\nĐã lưu Naive Bayes và TF-IDF.")

    # 9. Dự đoán thử
    review = "Điện thoại đẹp nhưng pin rất yếu"

    result = predict_review(
        review, model, tfidf
    )

    print("\nBình luận:", review)

    for name, probability in result.items():

        print(f"{name}: {probability * 100:.2f}%")

    predicted_labels = [
        name for name, probability in result.items()
        if probability >= 0.5
    ]

    print(
        "Nhãn dự đoán:",
        predicted_labels or ["Không có nhãn"]
    )


if __name__ == "__main__":
    main()