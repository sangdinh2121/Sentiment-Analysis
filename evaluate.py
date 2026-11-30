import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    multilabel_confusion_matrix,
    ConfusionMatrixDisplay,
    hamming_loss
)

from label_utils import SENTIMENTS


# Tạo thư mục lưu kết quả
BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"
FIGURE_DIR = BASE_DIR / "figures"

RESULT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)


# 1. Đánh giá mô hình
def evaluate_model(model_name, y_true, y_pred):

    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    metrics = {
        "Model": model_name,

        "Accuracy": accuracy_score(y_true, y_pred),

        "Precision": precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "Recall": recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "F1-score": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "Micro-F1": f1_score(
            y_true, y_pred,
            average="micro",
            zero_division=0
        ),

        "Hamming Loss": hamming_loss(y_true, y_pred)
    }

    print(f"\n===== KẾT QUẢ {model_name} =====")

    for key, value in metrics.items():
        if key != "Model":
            print(f"{key}: {value:.4f}")

    print("\nClassification Report:")

    print(classification_report(
        y_true,
        y_pred,
        target_names=SENTIMENTS,
        zero_division=0,
        digits=4
    ))

    # Lưu kết quả đánh giá
    with open(
        RESULT_DIR / f"{model_name}_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    # Lưu báo cáo chi tiết theo từng nhãn
    report = classification_report(
        y_true,
        y_pred,
        target_names=SENTIMENTS,
        zero_division=0,
        output_dict=True
    )

    pd.DataFrame(report).transpose().to_csv(
        RESULT_DIR / f"{model_name}_report.csv",
        encoding="utf-8-sig"
    )

    plot_confusion_matrix(
        model_name, y_true, y_pred
    )

    return metrics


# 2. Vẽ Confusion Matrix cho 3 nhãn
def plot_confusion_matrix(model_name, y_true, y_pred):

    matrices = multilabel_confusion_matrix(
        y_true, y_pred
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(12, 4)
    )

    for i, sentiment in enumerate(SENTIMENTS):

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrices[i],
            display_labels=["Absent", "Present"]
        )

        display.plot(
            ax=axes[i],
            cmap="Blues",
            colorbar=False,
            values_format="d"
        )

        axes[i].set_title(sentiment)

    fig.suptitle(f"Confusion Matrix - {model_name}")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"{model_name}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# 3. Vẽ biểu đồ Train Loss và Validation Loss
def plot_loss(model_name, train_losses, val_losses):

    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs, train_losses,
        marker="o",
        label="Train Loss"
    )

    plt.plot(
        epochs, val_losses,
        marker="s",
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Learning Curve - {model_name}")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"{model_name}_loss.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Lưu lịch sử huấn luyện
    pd.DataFrame({
        "Epoch": list(epochs),
        "Train Loss": train_losses,
        "Validation Loss": val_losses
    }).to_csv(
        RESULT_DIR / f"{model_name}_loss.csv",
        index=False
    )


# 4. Lưu kết quả dự đoán trên tập Test
def save_predictions(
    model_name,
    texts,
    y_true,
    probabilities,
    thresholds=0.5
):

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    predictions = (
            probabilities >= np.asarray(thresholds)
    ).astype(int)

    df = pd.DataFrame({
        "comment": texts
    })

    for i, name in enumerate(SENTIMENTS):

        df[f"True_{name}"] = y_true[:, i]

        df[f"Pred_{name}"] = predictions[:, i]

        df[f"Prob_{name}"] = probabilities[:, i]

    df.to_csv(
        RESULT_DIR / f"{model_name}_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )