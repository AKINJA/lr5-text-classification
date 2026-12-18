import io
import json
import platform
import re
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# пути к папкам проекта
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = ROOT / "plots"

# параметры датасета и токенизации
UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
LABELS = ["ham", "spam"]
LABEL_RU = {"ham": "Обычное (ham)", "spam": "Спам (spam)"}
SEED = 42
TEST_SIZE = 0.2
TOKEN_PATTERN = r"(?u)\b[a-zA-Z0-9]{2,}\b"


def load_or_prepare_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_csv = DATA_DIR / "train.csv"
    test_csv = DATA_DIR / "test.csv"
    info_json = DATA_DIR / "dataset_info.json"

    # если выборки уже сохранены, берем их с диска
    if train_csv.exists() and test_csv.exists() and info_json.exists():
        train_df = pd.read_csv(train_csv)
        test_df = pd.read_csv(test_csv)
        with open(info_json, "r", encoding="utf-8") as f:
            info = json.load(f)
        return train_df, test_df, info

    # скачивание и распаковка архива UCI
    with urllib.request.urlopen(UCI_URL, timeout=30) as resp:
        raw_bytes = resp.read()

    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        raw_text = zf.read("SMSSpamCollection").decode("utf-8", errors="replace")

    records = []
    for line in raw_text.splitlines():
        if "\t" not in line:
            continue
        label, text = line.split("\t", 1)
        label = label.strip().lower()
        text = text.strip()
        if label in LABELS and text:
            records.append({"label": label, "text": text})

    # удаление полных дубликатов до разбиения
    raw_count = len(records)
    df = pd.DataFrame(records)
    df_dedup = df.drop_duplicates(subset=["label", "text"]).reset_index(drop=True)
    dropped_dups = raw_count - len(df_dedup)

    # стратифицированное разбиение 80/20
    train_df, test_df = train_test_split(
        df_dedup,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=df_dedup["label"],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df.insert(0, "id", [f"train_{i + 1:04d}" for i in range(len(train_df))])
    test_df.insert(0, "id", [f"test_{i + 1:04d}" for i in range(len(test_df))])

    train_df.to_csv(train_csv, index=False, encoding="utf-8")
    test_df.to_csv(test_csv, index=False, encoding="utf-8")

    info = {
        "source": "UCI Machine Learning Repository: SMS Spam Collection (Almeida et al., 2011)",
        "url": UCI_URL,
        "labels": LABELS,
        "seed": SEED,
        "test_size": TEST_SIZE,
        "raw_count": raw_count,
        "dropped_duplicates": dropped_dups,
        "dedup_count": len(df_dedup),
        "train_count": len(train_df),
        "test_count": len(test_df),
        "train_class_counts": train_df["label"].value_counts().reindex(LABELS).to_dict(),
        "test_class_counts": test_df["label"].value_counts().reindex(LABELS).to_dict(),
    }
    with open(info_json, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    return train_df, test_df, info


def make_plots(metrics_a, metrics_b, cm_a, cm_b):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"

    # график 1: сравнение метрик
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=300)
    labels = ["Accuracy", "Macro-F1", "Precision (spam)", "Recall (spam)", "F1 (spam)"]
    vals_a = [
        metrics_a["accuracy"] * 100,
        metrics_a["macro_f1"] * 100,
        metrics_a["precision_spam"] * 100,
        metrics_a["recall_spam"] * 100,
        metrics_a["f1_spam"] * 100,
    ]
    vals_b = [
        metrics_b["accuracy"] * 100,
        metrics_b["macro_f1"] * 100,
        metrics_b["precision_spam"] * 100,
        metrics_b["recall_spam"] * 100,
        metrics_b["f1_spam"] * 100,
    ]

    x = np.arange(len(labels))
    width = 0.36
    bars_a = ax.bar(x - width / 2, vals_a, width, label="Вариант А: MultinomialNB", color="#4C78A8")
    bars_b = ax.bar(x + width / 2, vals_b, width, label="Вариант Б: LogisticRegression", color="#F58518")

    ax.set_ylabel("Значение метрики, %", fontsize=10)
    ax.set_title("Сравнение MultinomialNB и LogisticRegression на тестовой выборке", fontsize=11, pad=26)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(60, 106)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=9)

    for bar in bars_a:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    for bar in bars_b:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig1_metrics_comparison.png", dpi=300)
    plt.close(fig)

    # график 2: матрицы ошибок
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), dpi=300)
    short_names = [LABEL_RU[c] for c in LABELS]
    vmax = max(int(cm_a.max()), int(cm_b.max()))

    for ax, cm, title in zip(
        axes,
        [cm_a, cm_b],
        ["Вариант А: MultinomialNB", "Вариант Б: LogisticRegression"],
    ):
        ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(short_names)))
        ax.set_yticks(range(len(short_names)))
        ax.set_xticklabels(short_names, fontsize=9)
        ax.set_yticklabels(short_names, fontsize=9)
        ax.set_xlabel("Предсказанный класс", fontsize=9)
        ax.set_ylabel("Истинный класс", fontsize=9)

        thresh = vmax / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm[i, j] > thresh else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=11)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig2_confusion_matrices.png", dpi=300)
    plt.close(fig)


def main():
    # 1. загрузка train и test
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df, info = load_or_prepare_data()

    # 2. векторизация TF-IDF (словарь строится только по train)
    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=TOKEN_PATTERN,
        stop_words="english",
        min_df=2,
        sublinear_tf=False,
    )
    X_train = vectorizer.fit_transform(train_df["text"])
    X_test = vectorizer.transform(test_df["text"])
    y_train = train_df["label"].values
    y_test = test_df["label"].values

    # 3. обучение моделей А и Б и предсказание на тесте
    model_a = MultinomialNB(alpha=1.0)
    model_b = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)

    model_a.fit(X_train, y_train)
    model_b.fit(X_train, y_train)

    pred_a = model_a.predict(X_test)
    pred_b = model_b.predict(X_test)

    # 4. расчет метрик и матриц ошибок
    correct_a = (pred_a == y_test).astype(int)
    correct_b = (pred_b == y_test).astype(int)

    n_test = len(y_test)
    hits_a = int(correct_a.sum())
    hits_b = int(correct_b.sum())
    acc_a = accuracy_score(y_test, pred_a)
    acc_b = accuracy_score(y_test, pred_b)
    macro_f1_a = f1_score(y_test, pred_a, labels=LABELS, average="macro")
    macro_f1_b = f1_score(y_test, pred_b, labels=LABELS, average="macro")

    pa, ra, fa, supp = precision_recall_fscore_support(y_test, pred_a, labels=LABELS, zero_division=0)
    pb, rb, fb, _ = precision_recall_fscore_support(y_test, pred_b, labels=LABELS, zero_division=0)

    cm_a = confusion_matrix(y_test, pred_a, labels=LABELS)
    cm_b = confusion_matrix(y_test, pred_b, labels=LABELS)

    # 5. сохранение ответов по каждому примеру и сводных таблиц
    pred_df = pd.DataFrame({
        "id": test_df["id"],
        "text": test_df["text"],
        "true_label": y_test,
        "pred_A": pred_a,
        "pred_B": pred_b,
        "correct_A": correct_a,
        "correct_B": correct_b,
    })
    pred_df.to_csv(RESULTS_DIR / "predictions.csv", index=False, encoding="utf-8")

    metrics_a = {
        "accuracy": acc_a,
        "macro_f1": macro_f1_a,
        "precision_ham": float(pa[0]),
        "recall_ham": float(ra[0]),
        "f1_ham": float(fa[0]),
        "precision_spam": float(pa[1]),
        "recall_spam": float(ra[1]),
        "f1_spam": float(fa[1]),
    }
    metrics_b = {
        "accuracy": acc_b,
        "macro_f1": macro_f1_b,
        "precision_ham": float(pb[0]),
        "recall_ham": float(rb[0]),
        "f1_ham": float(fb[0]),
        "precision_spam": float(pb[1]),
        "recall_spam": float(rb[1]),
        "f1_spam": float(fb[1]),
    }

    summary_df = pd.DataFrame([
        {
            "variant": "A",
            "model": "MultinomialNB (alpha=1.0)",
            "correct": hits_a,
            "total": n_test,
            "accuracy": round(acc_a, 4),
            "accuracy_pct": round(acc_a * 100, 2),
            "macro_f1": round(macro_f1_a, 4),
            "precision_spam": round(float(pa[1]), 4),
            "recall_spam": round(float(ra[1]), 4),
            "f1_spam": round(float(fa[1]), 4),
            "fp_spam": int(cm_a[0, 1]),
            "fn_spam": int(cm_a[1, 0]),
        },
        {
            "variant": "B",
            "model": "LogisticRegression (C=1.0)",
            "correct": hits_b,
            "total": n_test,
            "accuracy": round(acc_b, 4),
            "accuracy_pct": round(acc_b * 100, 2),
            "macro_f1": round(macro_f1_b, 4),
            "precision_spam": round(float(pb[1]), 4),
            "recall_spam": round(float(rb[1]), 4),
            "f1_spam": round(float(fb[1]), 4),
            "fp_spam": int(cm_b[0, 1]),
            "fn_spam": int(cm_b[1, 0]),
        },
    ])
    summary_df.to_csv(RESULTS_DIR / "summary.csv", index=False, encoding="utf-8")

    disagree_df = pred_df[pred_df["pred_A"] != pred_df["pred_B"]].copy()
    disagree_df.to_csv(RESULTS_DIR / "disagreements.csv", index=False, encoding="utf-8")

    both_correct = int(((correct_a == 1) & (correct_b == 1)).sum())
    both_wrong = int(((correct_a == 0) & (correct_b == 0)).sum())
    a_only_correct = int(((correct_a == 1) & (correct_b == 0)).sum())
    b_only_correct = int(((correct_a == 0) & (correct_b == 1)).sum())

    metrics_full = {
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "dataset": info,
        "vectorizer": {
            "vocab_size": len(vectorizer.vocabulary_),
            "token_pattern": TOKEN_PATTERN,
            "stop_words": "english",
            "min_df": 2,
            "sublinear_tf": False,
        },
        "summary": {
            "n_test": n_test,
            "hits_A": hits_a,
            "hits_B": hits_b,
            "accuracy_A": round(acc_a, 4),
            "accuracy_B": round(acc_b, 4),
            "accuracy_diff_pp": round((acc_b - acc_a) * 100, 2),
            "macro_f1_A": round(macro_f1_a, 4),
            "macro_f1_B": round(macro_f1_b, 4),
            "macro_f1_diff_pp": round((macro_f1_b - macro_f1_a) * 100, 2),
            "metrics_A": {k: round(v, 4) for k, v in metrics_a.items()},
            "metrics_B": {k: round(v, 4) for k, v in metrics_b.items()},
        },
        "agreement": {
            "both_correct": both_correct,
            "both_wrong": both_wrong,
            "A_only_correct": a_only_correct,
            "B_only_correct": b_only_correct,
            "total_disagreements": int(len(disagree_df)),
        },
        "confusion_matrix_A": cm_a.tolist(),
        "confusion_matrix_B": cm_b.tolist(),
    }
    with open(RESULTS_DIR / "metrics_full.json", "w", encoding="utf-8") as f:
        json.dump(metrics_full, f, ensure_ascii=False, indent=2)

    # 6. построение графиков и вывод сводки
    make_plots(metrics_a, metrics_b, cm_a, cm_b)

    print(f"Raw: {info['raw_count']}, Dedup: {info['dedup_count']} (dropped {info['dropped_duplicates']})")
    print(f"Train: {len(train_df)} {info['train_class_counts']}")
    print(f"Test:  {n_test} {info['test_class_counts']}")
    print(f"Vocab size (train only): {len(vectorizer.vocabulary_)}")
    print(f"Variant A (MultinomialNB):      {hits_a}/{n_test} ({acc_a*100:.2f}%), Macro-F1: {macro_f1_a*100:.2f}%, Spam P/R/F1: {pa[1]*100:.2f}/{ra[1]*100:.2f}/{fa[1]*100:.2f}, FP={cm_a[0,1]}, FN={cm_a[1,0]}")
    print(f"Variant B (LogisticRegression): {hits_b}/{n_test} ({acc_b*100:.2f}%), Macro-F1: {macro_f1_b*100:.2f}%, Spam P/R/F1: {pb[1]*100:.2f}/{rb[1]*100:.2f}/{fb[1]*100:.2f}, FP={cm_b[0,1]}, FN={cm_b[1,0]}")
    print(f"Diff (B - A): Accuracy {(acc_b - acc_a)*100:+.2f} pp, Macro-F1 {(macro_f1_b - macro_f1_a)*100:+.2f} pp, Spam F1 {(fb[1] - fa[1])*100:+.2f} pp")
    print(f"Agreement: both_correct={both_correct}, both_wrong={both_wrong}, A_only={a_only_correct}, B_only={b_only_correct}")


if __name__ == "__main__":
    main()
