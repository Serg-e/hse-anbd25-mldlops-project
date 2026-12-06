# hse-anbd25-mldlops-project

Курсовой проект ML/DL Ops на данных Inside Airbnb. Задача — оценка цены объявления по характеристикам жилья.

- `01_s3_load.ipynb` читает CSV напрямую из Yandex Object Storage с помощью `boto3` и показывает размер и схему таблицы.
- `02_training.ipynb` загружает те же данные, обучает модель регрессии и оценивает её на отложенных объявлениях.
- `03_pipeline.ipynb` обучает единый Pipeline, сохраняет его в `model.pkl` и проверяет прогноз после загрузки.

## Локальный запуск

Подготовьте окружение Python 3.11 из корня репозитория, если его ещё нет.

```bash
uv venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
```

Перед запуском ядра передайте выданные для курса ключи через переменные окружения `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`.

| Параметр | Значение по умолчанию |
| --- | --- |
| `S3_BUCKET` | `mlops26-course-bucket` |
| `S3_KEY` | `prepared/listings.csv` |
| `S3_ENDPOINT_URL` | `https://storage.yandexcloud.net` |
| `S3_REGION` | `ru-central1` |

Прогон обучения проверен на Python 3.11.16. Версии библиотек зафиксированы в requirements.txt, разбиение задано через random_state=42. ETag в выводе ноутбука помогает сверить версию входного CSV.

Откройте нужный ноутбук и выполните все ячейки с ядром из `.venv`. Следующие команды запускают ноутбуки из терминала с теми же переменными окружения.

```bash
.venv/bin/jupyter-execute 01_s3_load.ipynb
.venv/bin/jupyter-execute 02_training.ipynb
.venv/bin/jupyter-execute 03_pipeline.ipynb
```

После запуска `03_pipeline.ipynb` в корне проекта появится `model.pkl`. С готовым файлом ячейку «Получаем прогноз из файла» можно выполнить отдельно в новом ядре.
