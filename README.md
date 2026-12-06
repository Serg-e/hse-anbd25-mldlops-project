# hse-anbd25-mldlops-project

Курсовой проект ML/DL Ops на данных Inside Airbnb. Ноутбук `01_training.ipynb` читает CSV напрямую из Yandex Object Storage с помощью `boto3` и показывает размер и схему таблицы.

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

Откройте `01_training.ipynb` и выполните все ячейки с ядром из `.venv`. Из терминала с теми же переменными окружения можно выполнить ноутбук командой ниже.

```bash
.venv/bin/jupyter-execute 01_training.ipynb
```
