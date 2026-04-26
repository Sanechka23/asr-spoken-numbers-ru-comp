# ASR Spoken Numbers (Russian) — Решение для соревнования

Распознавание произнесенных чисел на русском языке (1 000 – 999 999) для **ASR-2026 Spoken Numbers Recognition Challenge**.
Этот репозиторий содержит полный пайплайн обучения, код модели и утилиты инференса для нашего решения.

> **Примечание:** Работу выполнили студенты Станиславчук-Абовский Дмитрий и Дорошкевич Александр.

- **Архитектура:** TinyConformer с CTC + структурированные вспомогательные головы (тысячи / остаток / поциферно), ≤ 5 млн параметров
- **Декодирование:** Генерация кандидатов из всех голов + точный CTC rescoring (веса подобраны через Optuna)
- **Лучшая метрика на dev:** `max(CER_inD, CER_ooD) = 0.0191`, `hmean_CER = 0.0061`
- **Kaggle public LB:** 0.717 (сабмит одной модели)

> Обучено с нуля только на предоставленном сплите `train/`. Без предобученных весов и внешних данных.

---

## Структура репозитория

```
.
├── src/                  # импортируемый Python пакет
│   ├── __init__.py           
│   ├── audio.py              load_audio, аугментации, LogMel + SpecAugment
│   ├── config.py             dataclass CFG
│   ├── dataset.py            NumbersDataset / TestDataset / collate_fns / read_manifest
│   ├── inference.py          collect_test_cache + predict_cache + run_inference
│   ├── losses.py             multi-task CTC + CE loss, CER, greedy decoder
│   ├── model.py              TinyConformerStructuredCTC (≤ 5 млн параметров)
│   ├── rescore.py            генерация кандидатов + точный CTC rescoring
│   ├── tokenizer.py          number_to_words_ru / parse_number_words_ru / WordTokenizer
│   └── train.py              цикл обучения / eval / fit
├── scripts/
│   ├── infer.py              CLI: `python -m scripts.infer ...`
│   └── train.py              CLI: `python -m scripts.train ...`
├── configs/
│   └── default.yaml          референсные гиперпараметры опубликованного чекпоинта
├── notebooks/
│   ├── kaggle_inference.ipynb минимальный ноутбук инференса для Kaggle сабмита
│   └── train_colab.ipynb     оригинальный ноутбук для обучения в Colab/Kaggle
├── weights/
│   ├── .gitkeep              
│   ├── best.pt               обученные веса модели
│   └── best_rescore_params.json  подобранные через Optuna веса для рескоринга
├── assets/                   # папка для ассетов
├── .gitignore
├── PUSH_INSTRUCTIONS.md      инструкции по публикации репозитория
├── requirements.txt
└── README.md
```

Обученный чекпоинт **`best.pt`** распространяется через [GitHub Releases](../../releases),
он не закоммичен в репозиторий.

---

## Модель

**TinyConformerStructuredCTC** — см. [src/model.py](src/model.py).

| Компонент | Детали |
|---|---|
| Вход | log-Mel, 80 мел-спектрограмм, 25 мс / 10 мс, 16 кГц |
| Subsampling | 2 × Conv2d(stride 2) → линейная проекция в `d_model` |
| Энкодер | 6 × ConformerBlock (`d_model=176`, `n_heads=4`, `ff_mult=3`, `conv_kernel=31`, dropout 0.12) |
| CTC голова | `Linear(d_model → vocab)` над русскими словами-токенами чисел |
| AttentiveStatsPool | mean+std attention pooling → 256-мерный вспомогательный эмбеддинг |
| `high` голова | `Linear(256 → 999)` для части тысяч (1..999) |
| `low` голова | `Linear(256 → 1000)` для остатка (0..999) |
| 6 × цифр. голов | `Linear(256 → 10)` для каждой десятичной позиции |

Всего обучаемых параметров: **≈ 4.4 млн** (в рамках ограничения в 5 млн).

---

## Декодирование и рескоринг

Двухэтапный пайплайн (`src/rescore.py`):

1. **Набор кандидатов** для каждой аудиозаписи: top-K из произведений `high × low` голов **+** beam по поциферным головам **+** распарсенный жадный CTC выход.
2. **Оценка каждого кандидата** взвешенной суммой:
    - точный CTC log-prob его последовательности токенов (нормализованный по длине),
    - вспомогательный скор от `high`/`low`/цифровых голов.

Веса смешивания подобраны на `dev/` с помощью Optuna и лежат в
[weights/best_rescore_params.json](weights/best_rescore_params.json).

---

## Воспроизведение обучения

1. Скачайте данные соревнования и распакуйте так, чтобы пути выглядели как
   `data/train/`, `data/dev/`, `data/test/`, плюс `data/{train,dev,test}.csv`.

2. Установите зависимости:

   ```bash
   pip install -r requirements.txt
   ```

3. Обучение:

   ```bash
   python -m scripts.train --data-dir ./data --out-dir ./runs/tiny_conformer
   ```

   45 эпох, batch 48, AdamW (lr 2e-3), cosine schedule с 8 % warmup, AMP.
   Чекпоинт с наименьшим `max(CER_inD, CER_ooD)` сохраняется как `runs/.../best.pt`.

4. Запуск инференса:

   ```bash
   python -m scripts.infer \
       --ckpt runs/tiny_conformer/best.pt \
       --rescore weights/best_rescore_params.json \
       --test-csv data/test.csv \
       --data-dir data \
       --out submission.csv
   ```

Полный Colab ноутбук, использованный для опубликованного чекпоинта, находится в
[notebooks/train_colab.ipynb](notebooks/train_colab.ipynb).

---

## Инференс ноутбук для Kaggle

[`notebooks/kaggle_inference.ipynb`](notebooks/kaggle_inference.ipynb) — это
публичный ноутбук для сабмита на Kaggle. Он:

1. клонирует этот репозиторий,
2. скачивает `best.pt` из GitHub Release этого репозитория,
3. запускает инференс + рескоринг на тестовом наборе Kaggle,
4. записывает `submission.csv`.

Он **не** обучает ничего и зависит только от артефактов из GitHub release.

---

## Распространение весов

Обученный чекпоинт опубликован как ассет в GitHub Release:

```
https://github.com/Sanechka23/asr-spoken-numbers-ru-comp/releases/download/v1.0/best.pt
```

Именно этот URL скачивается в Kaggle ноутбуке. Чтобы выпустить новый релиз, см.
[RELEASING.md](RELEASING.md).

---

## Результаты

| сплит | метрика | значение |
|---|---|---|
| dev | CER (greedy) | 0.0205 |
| dev | CER (rescored) | 0.0150 |
| dev | CER inD | 0.0036 |
| dev | CER ooD | 0.0191 |
| dev | hmean CER | 0.0061 |
| Kaggle public LB | скор | 0.717 |

Лучшая эпоха: **31 / 45**. После этого обучение перестало улучшаться на `ooD` (модель начала
переобучаться на in-domain спикерах).

---

## Авторы

- **Станиславчук-Абовский Дмитрий** — модель + пайплайн обучения, обучение в Colab (August_Raves)
- **Дорошкевич Александр** — инженерия, инференс, Kaggle сабмиты, сборка (sasha doroshkevich)

Название команды на Kaggle: `sasha doroshkevich`.

## Лицензия

MIT — см. [LICENSE](LICENSE).
