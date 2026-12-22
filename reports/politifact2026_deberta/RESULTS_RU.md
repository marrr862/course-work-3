# PolitiFact 2026: DeBERTa-v3-base вместо RoBERTa-base (22.12.2026)

Те же данные и разбиение, что в `reports/politifact2026`: обучение 25 209, проверка 452, тест 423 утверждения.
Вход: текст + автор + контекст. Один запуск (seed 42), 4 эпохи, лучшая эпоха выбрана по проверочной части (4-я).

Правило задано до обучения: замену рабочей модели рассматривать, только если macro-F1 на проверке выше 38,96
(лучший из трёх seed RoBERTa).

| Модель | Проверка, macro-F1 | Тест, macro-F1 | Тест, accuracy | Тест, ложь / правда |
|---|---|---|---|---|
| RoBERTa-base, seed 42 (работает на сайте) | 36,59 | 35,53 | 42,55 | 70,42 |
| RoBERTa-base, seed 7 | 37,97 | 35,90 | 45,86 | 71,01 |
| RoBERTa-base, seed 2026 | 38,96 | 32,26 | 42,08 | 70,74 |
| DeBERTa-v3-base, seed 42 | 34,87 | 33,03 | 43,26 | 72,13 |

DeBERTa против рабочей RoBERTa на тесте: −2,50 п.п. macro-F1, 95% bootstrap [−8,52; 3,30], McNemar p = 0,85.

**Вывод:** порог не достигнут (34,87 < 38,96), рабочая модель не меняется. Значимой разницы между моделями нет.
Прежнюю модель LIAR (27,58) DeBERTa превосходит на 5,45 п.п. [0,02; 11,08], McNemar p = 0,008.

**Отличия от обучения RoBERTa** (из-за 16 ГБ памяти): batch 16 вместо 32, эмбеддинги слов заморожены, после каждого
шага вызывается `torch.mps.synchronize()`. Поэтому это сравнение не только архитектур, и seed всего один.

Параметры: `fakenews.train_transformer --dataset politifact2026 --input liar_meta --model microsoft/deberta-v3-base
--tag dv3_meta --batch 16 --epochs 4 --max-len 128 --seed 42 --freeze-embeddings`,
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5`.
Журнал: `reports/politifact2026_deberta_train.log`.
