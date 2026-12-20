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

## Docker Batch

Сервис `train` запускает `train.py`. Скрипт читает CSV из S3, обучает Pipeline на том же разбиении, что в ноутбуке, печатает метрики test и сохраняет `model.pkl` в именованный том `model-data`, подключённый в `/artifacts`.

Запустите Docker Desktop и передайте ключи `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` из текущего окружения. Для остальных параметров S3 действуют значения из таблицы выше. Затем из корня проекта выполните команды ниже.

```bash
docker compose up --build --exit-code-from train train
docker compose ps --all train
```

Контейнер `train` должен завершиться с кодом 0. Файл модели в томе можно проверить отдельной командой.

```bash
docker compose run --rm --no-deps --entrypoint ls train -lh /artifacts/model.pkl
```

## Docker API

Передайте ключи S3 через окружение, как описано выше, и запустите оба сервиса.

```bash
docker compose up --build
```

Сначала `train` обучает Pipeline и записывает `/artifacts/model.pkl`. После успешного завершения обучения `api` монтирует тот же том в режиме чтения и при старте загружает модель. API доступен на `http://127.0.0.1:8000`, интерактивная документация — на `/docs`.

Пример запроса из второго терминала.

```bash
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @- <<'JSON'
{
  "latitude": 51.4991,
  "longitude": -0.1935,
  "accommodates": 2,
  "bathrooms": 1.0,
  "bedrooms": null,
  "beds": 1,
  "minimum_nights": 2,
  "neighbourhood_cleansed": "Kensington and Chelsea",
  "property_type": "Entire rental unit",
  "room_type": "Entire home/apt"
}
JSON
```

Пример ответа для проверенной модели.

```json
{"prediction":190.6332103419764}
```

Для остановки сервисов используйте `docker compose down`. Том с моделью сохранится.

## ДЗ2. MLflow

`04_mlflow.ipynb` сравнивает два числа итераций градиентного бустинга. Для обоих вариантов в локальный MLflow записываются гиперпараметры, метрики и обученный Pipeline. История и артефакты лежат в `.mlflow/`.

Из корня репозитория установите зависимости. Перед запуском передайте ключи S3 через окружение, как описано выше.

```bash
uv pip install --python .venv/bin/python -r requirements-mlflow.txt
.venv/bin/jupyter-execute 04_mlflow.ipynb
```

В последней таблице сравниваются два запуска из текущего выполнения ноутбука.

## ДЗ2. Тесты

В `tests/` восемь проверок на небольших искусственных данных. Клиент S3 подменяется в тесте чтения, а FastAPI запускается через `TestClient` и загружает модель из временного файла.

Из корня репозитория выполните команды ниже.

```bash
uv pip install --python .venv/bin/python -r requirements-test.txt
.venv/bin/pytest
```

## ДЗ2. GitHub Actions

Workflow `Tests` запускает `pytest` на Python 3.11 при каждом push и при обновлении Pull Request. Он устанавливает зависимости из `requirements-test.txt` и использует те же тесты, что и при локальном запуске.

[Последние прогоны Tests](https://github.com/Serg-e/hse-anbd25-mldlops-project/actions/workflows/tests.yml)

## ДЗ2. Streamlit

Дашборд сравнивает базовую и новую выборки по прогнозам цены. В таблице показаны количество объектов, среднее, медиана и процентили. Гистограмма использует общие интервалы для обеих выборок и показывает доли. График накопленной доли показывает, какая часть прогнозов лежит ниже выбранного уровня цены.

Из корня репозитория запустите приложение.

```bash
uv pip install --python .venv/bin/python -r requirements-streamlit.txt
.venv/bin/streamlit run streamlit_app.py
```

Пример открывается сразу. Это прогнозы обученного Pipeline для двух снимков тестовой выборки Inside Airbnb от 21 марта и 17 сентября 2026 года. В режиме «Свои CSV» можно загрузить два файла. Каждый должен содержать колонку `prediction` с числовыми прогнозами. Пустые и некорректные значения пропускаются с сообщением о числе таких строк.
