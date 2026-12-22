import pandas as pd
import pytest

from src.validation import validate_dataset

@pytest.fixture
def sample_data():

    return pd.DataFrame({
        "MedInc": [3.5, 4.2],
        "HouseAge": [20, 30],
        "AveRooms": [5.0, 6.0],
        "AveBedrms": [1.0, 2.0],
        "Population": [100, 200],
        "AveOccup": [2.5, 3.0],
        "Latitude": [37.5, 38.0],
        "Longitude": [-122.0, -121.0],
        "MedHouseVal": [2.0, 3.0]
    })


def test_valid_dataset(sample_data):

    assert validate_dataset(sample_data) is True


def test_empty_dataset():

    df = pd.DataFrame()

    with pytest.raises(ValueError, match="Dataset is empty"):
        validate_dataset(df)


def test_missing_column(sample_data):

    df = sample_data.drop(columns=["MedInc"])

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataset(df)


def test_missing_values(sample_data):

    df = sample_data.copy()

    df.loc[0, "MedInc"] = float("nan")

    with pytest.raises(ValueError, match="Missing values"):
        validate_dataset(df)


def test_negative_target(sample_data):

    df = sample_data.copy()

    df.loc[0, "MedHouseVal"] = -1

    with pytest.raises(ValueError, match="negative"):
        validate_dataset(df)