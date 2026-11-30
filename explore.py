import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from label_utils import SENTIMENTS, encode_labels

train = pd.read_csv("data/raw/Train.csv")
dev = pd.read_csv("data/raw/Dev.csv")
test = pd.read_csv("data/raw/Test.csv")

datasets = {
    "Train": train,
    "Dev": dev,
    "Test": test
}

figure_dir = Path("figures")
figure_dir.mkdir(exist_ok=True)

statistics = {}

# 1. Khảo sát từng tập dữ liệu
for name, df in datasets.items():
    print(name)

    print("Kích thước:", df.shape)
    print("\nCác cột:")
    print(df.columns.tolist())

    print(df.head())

    print("\nGiá trị thiếu:")
    print(df.isnull().sum())

    print("\nSố dòng trùng:")
    print(df.duplicated().sum())
    # Thống kê nhãn cảm xúc
    labels = encode_labels(df["label"])

    statistics[name] = labels.sum(axis=0)

    print("\nPhân bố cảm xúc:")

    for i, sentiment in enumerate(SENTIMENTS):
        print(f"{sentiment}: {labels[:, i].sum()}")

    print(
        "Chỉ có OTHERS:",
        (labels.sum(axis=1) == 0).sum()
    )

    print(
        "Có nhiều cảm xúc:",
        (labels.sum(axis=1) > 1).sum()
    )

# 2. Biểu đồ phân bố Train / Dev / Test
plt.figure(figsize=(7, 5))

names = list(datasets.keys())
sizes = [len(df) for df in datasets.values()]

bars = plt.bar(
    names,
    sizes,
    color=["steelblue", "orange", "seagreen"]
)

plt.bar_label(bars)

plt.title("Dataset Distribution")
plt.ylabel("Number of Reviews")
plt.tight_layout()

plt.savefig(
    figure_dir / "dataset_distribution.png",
    dpi=300
)

plt.close()


# 3. Biểu đồ phân bố nhãn cảm xúc
label_df = pd.DataFrame(
    statistics,
    index=SENTIMENTS
)

ax = label_df.plot(
    kind="bar",
    figsize=(9, 5)
)

for container in ax.containers:
    ax.bar_label(container, fontsize=8)

plt.title("Sentiment Label Distribution")
plt.ylabel("Number of Reviews")
plt.xlabel("Sentiment")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    figure_dir / "sentiment_distribution.png",
    dpi=300
)

plt.close()


# 4. Biểu đồ độ dài bình luận
plt.figure(figsize=(9, 5))

for name, df in datasets.items():

    lengths = df["comment"].astype(str).apply(
        lambda text: len(text.split())
    )

    plt.hist(
        lengths,
        bins=40,
        alpha=0.5,
        label=name
    )

plt.title("Review Length Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()

plt.savefig(
    figure_dir / "review_length_distribution.png",
    dpi=300
)

plt.close()

print("\nĐã lưu các biểu đồ vào thư mục figures/")