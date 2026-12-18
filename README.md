# ЛР5. Сравнение Multinomial Naive Bayes и Logistic Regression в задаче фильтрации SMS-спама

## Вопрос исследования и варианты сравнения

**Исследовательский вопрос:** как различается качество классификации коротких SMS-сообщений (классы `ham` и `spam`) у мультиномиального наивного байесовского классификатора и логистической регрессии при обучении и проверке на одинаковых частотных признаках TF-IDF со стандартными параметрами?

- **Вариант А:** `MultinomialNB(alpha=1.0)`
- **Вариант Б:** `LogisticRegression(C=1.0, max_iter=1000, random_state=42)`
- **Общие условия:** корпус UCI SMS Spam Collection (5160 уникальных сообщений после удаления 414 дубликатов), стратифицированное разбиение 80/20 (`random_state=42`: 4128 обучающих, 1032 тестовых), единый `TfidfVectorizer` (`lowercase=True`, `token_pattern=r'(?u)\b[a-zA-Z0-9]{2,}\b'`, `stop_words='english'`, `min_df=2`), словарь из 3040 признаков построен строго по обучающей выборке.

## Статья

Полный текст статьи в PDF: [article/LR5_article.pdf](article/LR5_article.pdf)

## Структура репозитория

- `article/` — статья в формате PDF (`LR5_article.pdf`).
- `data/` — зафиксированные обучающая (`train.csv`) и тестовая (`test.csv`) выборки с идентификаторами `train_0001..train_4128`, `test_0001..test_1032`, а также метаданные (`dataset_info.json`).
- `scripts/` — скрипт эксперимента (`run_experiment.py`) и скрипт проверки/пересчета показателей и разбора примеров (`verify_results.py`).
- `results/` — ответы обоих классификаторов по каждому тестовому примеру (`predictions.csv`), расхождения (`disagreements.csv`), сводная таблица (`summary.csv`) и полные метрики (`metrics_full.json`).
- `plots/` — графики, включенные в статью (`fig1_metrics_comparison.png`, `fig2_confusion_matrices.png`).

## Воспроизведение эксперимента

Установка зависимостей (Python 3.10+):

```bash
pip install scikit-learn pandas numpy matplotlib
```

1. **Запуск эксперимента** (если папка `data/` пуста, скрипт автоматически скачает оригинальный архив UCI SMS Spam Collection и создаст `train.csv` / `test.csv`; если файлы уже есть в `data/`, используются именно они):

```bash
python scripts/run_experiment.py
```

2. **Пересчет итоговой таблицы по сохраненным ответам и проверка примеров по ID:**

```bash
python scripts/verify_results.py
python scripts/verify_results.py test_0152 test_0255 test_0347 test_0206
```

## Основные результаты (n = 1032)

| Показатель | Вариант А (MultinomialNB) | Вариант Б (LogisticRegression) | Разница (А − Б) |
|---|---:|---:|---:|
| Accuracy | 1004 / 1032 (97,29%) | 991 / 1032 (96,03%) | +1,26 п. п. |
| Macro-F1 | 93,15% | 89,44% | +3,71 п. п. |
| Precision (spam) | 101 / 102 (99,02%) | 88 / 89 (98,88%) | +0,14 п. п. |
| Recall (spam) | 101 / 128 (78,91%) | 88 / 128 (68,75%) | +10,16 п. п. |
| F1 (spam) | 87,83% | 81,11% | +6,72 п. п. |
| FP / FN (spam) | 1 / 27 | 1 / 40 | 0 / −13 |
