import pandas as pd
import pytest

from train import FEATURES, TARGET, build_pipeline, save_pipeline


@pytest.fixture
def listings():
    return pd.DataFrame({
        "listing_id": [f"{number:03d}" for number in range(1, 9)],
        "latitude": [51.50] * 8,
        "longitude": [-0.12] * 8,
        "accommodates": [1, 1, 2, 2, 3, 4, 4, 6],
        "bathrooms": [1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0],
        "bedrooms": [0.0, 1.0, 1.0, 1.0, 2.0, 2.0, None, 3.0],
        "beds": [1, 1, 1, 1, 2, 2, 3, 4],
        "minimum_nights": [1, 1, 2, 2, 2, 3, 3, 4],
        "neighbourhood_cleansed": ["Camden"] * 4 + ["Westminster"] * 4,
        "property_type": ["Private room in rental unit"] * 4 + ["Entire rental unit"] * 4,
        "room_type": ["Private room"] * 4 + ["Entire home/apt"] * 4,
        "price": [50.0, 60.0, 70.0, 80.0, 160.0, 190.0, 215.0, 260.0],
    })


@pytest.fixture
def fitted_pipeline(listings):
    pipeline = build_pipeline().set_params(
        model__max_iter=5,
        model__min_samples_leaf=2,
    )
    return pipeline.fit(listings[FEATURES], listings[TARGET])


@pytest.fixture
def prediction_rows(listings):
    rows = listings.iloc[[0, -1]][FEATURES].reset_index(drop=True)
    rows.loc[0, "bedrooms"] = None
    rows.loc[1, "room_type"] = "Unseen room type"
    return rows


@pytest.fixture
def model_path(fitted_pipeline, tmp_path):
    path = tmp_path / "model.pkl"
    save_pipeline(fitted_pipeline, path)
    return path
