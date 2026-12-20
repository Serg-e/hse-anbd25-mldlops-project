import pickle
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from botocore.response import StreamingBody

from train import GROUP, NUMERIC_FEATURES, TARGET, prepare_dataset, read_listings, split_listings


def test_read_and_prepare_s3_csv(listings, monkeypatch):
    example_csv = pd.concat([
        listings.iloc[:2],
        listings.iloc[[0]],
        listings.iloc[[2]].assign(price=0),
        listings.iloc[[3]].assign(price="invalid"),
        listings.iloc[[4]].assign(listing_id=None),
    ]).to_csv(index=False).encode()
    stream = BytesIO(example_csv)
    s3 = Mock()
    s3.get_object.return_value = {"Body": StreamingBody(stream, len(example_csv))}
    client = Mock(return_value=s3)
    monkeypatch.setattr("train.boto3.client", client)
    monkeypatch.setenv("S3_BUCKET", "fixture-bucket")
    monkeypatch.setenv("S3_KEY", "listings.csv")
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://s3.example.test")

    prepared = prepare_dataset(read_listings())

    client.assert_called_once()
    assert client.call_args.args == ("s3",)
    assert client.call_args.kwargs["endpoint_url"] == "https://s3.example.test"
    s3.get_object.assert_called_once_with(Bucket="fixture-bucket", Key="listings.csv")
    s3.close.assert_called_once()
    assert stream.closed
    assert prepared[GROUP].tolist() == ["001", "002"]
    assert prepared[TARGET].tolist() == [50.0, 60.0]


def test_listing_snapshots_stay_in_one_split(listings):
    snapshots = pd.concat(
        [listings.assign(snapshot_date=date) for date in ("2026-03-21", "2026-06-19")],
        ignore_index=True,
    )

    train, test = split_listings(snapshots)
    validation = snapshots.drop(index=train.index.union(test.index))

    train_ids = set(train[GROUP])
    validation_ids = set(validation[GROUP])
    test_ids = set(test[GROUP])
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)
    assert train_ids | validation_ids | test_ids == set(listings[GROUP])

    for split in (train, validation, test):
        assert not split.empty
        assert split.groupby(GROUP)["snapshot_date"].nunique().eq(2).all()


def test_pipeline_fills_missing_values_and_predicts_each_row(
    fitted_pipeline, listings, prediction_rows,
):
    preprocessor = fitted_pipeline.named_steps["prepare"]
    transformed = preprocessor.transform(prediction_rows)
    numeric = preprocessor.named_transformers_["numeric"]
    scaler = numeric.named_steps["standardscaler"]
    bedrooms_index = NUMERIC_FEATURES.index("bedrooms")
    median = listings["bedrooms"].median()
    expected = (median - scaler.mean_[bedrooms_index]) / scaler.scale_[bedrooms_index]
    assert transformed[0, bedrooms_index] == pytest.approx(expected)

    room_type_columns = [
        index for index, name in enumerate(preprocessor.get_feature_names_out())
        if name.startswith("categorical__room_type_")
    ]
    assert room_type_columns
    assert transformed[0, room_type_columns].sum() == 1
    assert not transformed[1, room_type_columns].any()
    assert np.isfinite(transformed).all()

    prediction = fitted_pipeline.predict(prediction_rows)
    assert prediction.shape == (len(prediction_rows),)
    assert np.isfinite(prediction).all()
    assert prediction[0] != prediction[1]


def test_saved_pipeline_preserves_predictions(
    fitted_pipeline, prediction_rows, model_path,
):
    with model_path.open("rb") as file:
        restored = pickle.load(file)

    np.testing.assert_array_equal(
        restored.predict(prediction_rows),
        fitted_pipeline.predict(prediction_rows),
    )
