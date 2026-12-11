# Переранжирование VK MARCO

Финальный проект по курсу «Информационный поиск и ранжирование».

Ник на Kaggle: `anastassiyatseluiko`

Публичный nDCG@10: 0.66595

Итоговая конфигурация: открытая BGE как источник признаков + LightGBM LambdaRank, 15 листьев, 393 дерева.

Для каждого запроса решение переставляет заданные документы-кандидаты. Состав кандидатов не меняется. Больший `Score` означает более высокую позицию внутри запроса.

## Результат

| Вариант | val nDCG@10 | test nDCG@10 |
|---|---:|---:|
| BM25F с подбором параметров | 0.585123 | 0.601472 |
| LambdaRank без нейросети, выбранный CPU-вариант | 0.601322 | 0.613781 |
| BGE по началу документа | 0.663636 | 0.670609 |
| **LambdaRank с нейросетевыми признаками** | **0.672574** | **0.676149** |

Конфигурация выбиралась по val, итоговая локальная оценка проводилась на test. Финальная модель переобучена на всей разрешенной разметке. 

Подробный анализ, все десять вариантов, интервалы неопределённости и графики находятся в [отчете](report/report.md). Исходные числовые результаты в [results/experiments.csv](results/experiments.csv).

## Файлы проекта

| Файл или папка | Назначение |
|---|---|
| `solution.py` | Подготовка признаков, обучение, предсказание |
| `text_utils.py` | Нормализация текста и позиционные признаки |
| `neural.py` | Инференс открытого BGE и сохраняемый кэш скоров |
| `requirements.txt` | Зависимости текстовой части, LightGBM и анализа |
| `requirements-neural.txt` | Дополнительно PyTorch и Transformers; включает `requirements.txt` |
| `results/` | Сохраненные результаты представленной версии |
| `report/report.md`, `report/figures/` | Подготовленный отчет и графики |

## Данные

| Имя | Содержание |
|---|---|
| `vkmarco-docs.tsv` | Корпус: `DocumentId<TAB>URL<TAB>Title<TAB>Body`, без заголовка |
| `vkmarco-doctrain-queries.tsv` | Обучающие запросы: `QueryId<TAB>QueryText` |
| `vkmarco-doctrain-qrels.tsv` | Разметка: `QueryId 0 DocumentId Label`, оценки 0–3 |
| `vkmarco-doceval-queries.tsv` | Тестовые запросы: `QueryId<TAB>QueryText` |
| `objects.csv` | Тестовые кандидаты: `ObjectId,QueryId,DocumentId` |

В использованном наборе 1 258 656 документов, 14 543 размеченных запроса, 460 030 обучающих и 63 546 тестовых пар.

## Запуск

Python 3.12, Ubuntu/WSL. Использовалась NVIDIA GPU с CUDA для BGE; LambdaRank работает на CPU. Команды выполняются из корня проекта в активном Python-окружении.

```bash
python -m pip install -r requirements-neural.txt
python solution.py data --prepare --workers 4
python solution.py data --neural --batch_size 16 --max_length 512 --device cuda --revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e
python solution.py data --train --with_neural --model_dir models/neural --threads 4
python solution.py data --model_dir models/neural --submission_file submission_neural.csv
```

`requirements-neural.txt` включает зависимости из `requirements.txt`. Для полного воспроизведения нужны скрипты `solution.py`, `text_utils.py` и `neural.py`.

Веса и токенизатор BGE автоматически загружаются с [Hugging Face](https://huggingface.co/BAAI/bge-reranker-v2-m3). Веса LightGBM создаются обучением в `models/neural/final_model.txt`.

Первые четыре команды готовят окружение, признаки и модель. Если модель и кэш уже готовы, достаточно последней команды. Результат: CSV с колонками `ObjectId,Score`, по строке на каждый объект из `objects.csv`.

Для запуска с нуля папки `cache/` и `models/neural/` должны быть пустыми или отсутствовать. Файл `results/selection.json` хранит результаты исходного эксперимента и не заменяет метаданные нового запуска. Готовый кэш связан с исходными файлами и кодом.

## Время и память

Замеры выполнены на RTX 4060 8 ГБ, 16 ГБ RAM.

| Этап | Время |
|---|---:|
| Подготовка корпуса и текстовых признаков | 34 мин 50 с |
| Нейросетевые признаки для train и test | 4 ч 22 мин 52 с |
| Сравнение моделей и повторное обучение выбранной модели | 2 мин 13 с |
| **Сумма этапов** | **Около 5 часов** |

Пик выделенной PyTorch памяти на GPU: около 1.34 ГБ.
