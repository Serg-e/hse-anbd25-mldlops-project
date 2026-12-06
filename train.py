import json
import os
import pickle
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import boto3
import numpy as np
import pandas as pd
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET = "price"
GROUP = "listing_id"
NUMERIC_FEATURES = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
CATEGORICAL_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def read_listings() -> pd.DataFrame:
    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/listings.csv")
    endpoint = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
    region = os.getenv("S3_REGION", "ru-central1")
    config = Config(
        connect_timeout=10,
        read_timeout=60,
        retries={"mode": "standard", "total_max_attempts": 3},
    )

    with closing(boto3.client("s3", endpoint_url=endpoint, region_name=region, config=config)) as s3:
        response = s3.get_object(Bucket=bucket, Key=key)
        with closing(response["Body"]) as body:
            listings = pd.read_csv(body, dtype={GROUP: "string"})

    print(f"Источник: s3://{bucket}/{key}")
    print(f"Загружено строк: {len(listings)}")
    print(f"ETag объекта S3: {response.get('ETag', 'недоступен')}")
    return listings


def prepare_dataset(listings: pd.DataFrame) -> pd.DataFrame:
    missing = {TARGET, GROUP, *FEATURES}.difference(listings.columns)
    if missing:
        raise ValueError(f"В данных отсутствуют колонки: {sorted(missing)}")

    dataset = listings.drop_duplicates().copy()
    dataset[TARGET] = pd.to_numeric(dataset[TARGET], errors="coerce")
    valid = (
        dataset[GROUP].notna()
        & np.isfinite(dataset[TARGET])
        & dataset[TARGET].gt(0)
    )
    return dataset.loc[valid].reset_index(drop=True)


def split_listings(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    to_development_and_test = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=RANDOM_STATE,
    )
    development_index, test_index = next(
        to_development_and_test.split(dataset, groups=dataset[GROUP]),
    )
    development = dataset.iloc[development_index]
    to_train_and_validation = GroupShuffleSplit(
        n_splits=1, test_size=0.25, random_state=RANDOM_STATE,
    )
    train_index, _ = next(
        to_train_and_validation.split(development, groups=development[GROUP]),
    )

    return development.iloc[train_index], dataset.iloc[test_index]


def build_pipeline() -> Pipeline:
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="__missing__"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
    )
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=200,
        early_stopping=False,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("prepare", preprocessor), ("model", model)])


def save_pipeline(pipeline: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary_dir:
        temporary_path = Path(temporary_dir) / path.name
        with temporary_path.open("wb") as file:
            pickle.dump(pipeline, file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_path.replace(path)


def main() -> None:
    try:
        listings = read_listings()
    except ClientError as error:
        code = error.response["Error"]["Code"]
        raise SystemExit(f"S3 GetObject: {code}") from None
    except BotoCoreError as error:
        raise SystemExit(f"Ошибка S3: {type(error).__name__}") from None

    train, test = split_listings(prepare_dataset(listings))
    pipeline = build_pipeline()
    pipeline.fit(train[FEATURES], train[TARGET])
    predictions = pipeline.predict(test[FEATURES])
    metrics = {
        "train_rows": len(train),
        "test_rows": len(test),
        "mae": mean_absolute_error(test[TARGET], predictions),
        "rmse": root_mean_squared_error(test[TARGET], predictions),
        "r2": r2_score(test[TARGET], predictions),
    }

    model_path = Path(os.getenv("MODEL_PATH", "model.pkl"))
    save_pipeline(pipeline, model_path)
    print(json.dumps(metrics, allow_nan=False))
    print(f"Pipeline сохранён в {model_path}.")


if __name__ == "__main__":
    main()
