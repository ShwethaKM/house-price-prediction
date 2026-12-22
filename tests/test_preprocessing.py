import numpy as np
import pandas as pd

from src.preprocessing import create_preprocessor
from src.validation import EXPECTED_FEATURES
from src.train import perform_train_test_split


def sample_dataset():

    return pd.DataFrame({
        "MedInc": [2.0, 3.0, 4.0, 5.0, 6.0,
                   7.0, 8.0, 9.0, 10.0, 11.0],

        "HouseAge": [10, 20, 30, 40, 50,
                     10, 20, 30, 40, 50],

        "AveRooms": [4, 5, 6, 7, 8,
                     4, 5, 6, 7, 8],

        "AveBedrms": [1, 1, 2, 2, 1,
                      1, 2, 2, 1, 2],

        "Population": [100, 200, 300, 400, 500,
                       600, 700, 800, 900, 1000],

        "AveOccup": [2, 3, 4, 2, 3,
                     4, 2, 3, 4, 2],

        "Latitude": [34, 35, 36, 37, 38,
                     34, 35, 36, 37, 38],

        "Longitude": [-120, -121, -122, -123, -124,
                      -120, -121, -122, -123, -124],

        "MedHouseVal": [1, 2, 3, 4, 5,
                        2, 3, 4, 5, 6]
    })


def test_train_test_split():

    df = sample_dataset()

    X_train, X_test, y_train, y_test = perform_train_test_split(df)

    assert len(X_train) == 8
    assert len(X_test) == 2

    assert len(y_train) == 8
    assert len(y_test) == 2


def test_feature_columns():

    df = sample_dataset()

    X_train, X_test, y_train, y_test = perform_train_test_split(df)

    assert list(X_train.columns) == EXPECTED_FEATURES
    assert list(X_test.columns) == EXPECTED_FEATURES


def test_preprocessor_output_shape():

    df = sample_dataset()

    X = df[EXPECTED_FEATURES]

    preprocessor = create_preprocessor()

    X_transformed = preprocessor.fit_transform(X)

    assert X_transformed.shape == (10, 8)


def test_preprocessor_handles_missing_values():

    df = sample_dataset()

    X = df[EXPECTED_FEATURES].copy()

    X.loc[0, "MedInc"] = np.nan

    preprocessor = create_preprocessor()

    X_transformed = preprocessor.fit_transform(X)

    assert not np.isnan(X_transformed).any()
