import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PRED_PATH = ROOT / "results" / "predictions.csv"


def main():
    # загрузка сохраненных ответов и пересчет Accuracy
    df = pd.read_csv(PRED_PATH)
    n = len(df)
    hits_a = int((df["pred_A"] == df["true_label"]).sum())
    hits_b = int((df["pred_B"] == df["true_label"]).sum())

    # подсчет TP, FP, FN по классу spam
    tp_a = int(((df["true_label"] == "spam") & (df["pred_A"] == "spam")).sum())
    fp_a = int(((df["true_label"] == "ham") & (df["pred_A"] == "spam")).sum())
    fn_a = int(((df["true_label"] == "spam") & (df["pred_A"] == "ham")).sum())

    tp_b = int(((df["true_label"] == "spam") & (df["pred_B"] == "spam")).sum())
    fp_b = int(((df["true_label"] == "ham") & (df["pred_B"] == "spam")).sum())
    fn_b = int(((df["true_label"] == "spam") & (df["pred_B"] == "ham")).sum())

    print(f"Всего тестовых примеров: {n}")
    print(f"Вариант А (MultinomialNB):      Accuracy = {hits_a}/{n} ({hits_a/n*100:.2f}%), TP={tp_a}, FP={fp_a}, FN={fn_a}")
    print(f"Вариант Б (LogisticRegression): Accuracy = {hits_b}/{n} ({hits_b/n*100:.2f}%), TP={tp_b}, FP={fp_b}, FN={fn_b}")
    print(f"Разница Accuracy (А - Б):       {(hits_a - hits_b)/n*100:+.2f} п. п.")

    # вывод выбранных примеров по ID
    ids = sys.argv[1:] if len(sys.argv) > 1 else ["test_0152", "test_0255", "test_0347", "test_0206"]
    print("\nПроверка примеров по ID:")
    for item_id in ids:
        row = df[df["id"] == item_id]
        if row.empty:
            print(f"  {item_id}: не найден")
            continue
        r = row.iloc[0]
        print(f"  {r['id']} | true={r['true_label']} | A={r['pred_A']} | B={r['pred_B']} | {r['text']}")


if __name__ == "__main__":
    main()
