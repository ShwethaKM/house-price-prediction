import pandas as pd


EXPECTED_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude"
]

TARGET_COLUMN = "MedHouseVal"


def validate_dataset(df: pd.DataFrame):

    # Check empty dataset
    if df.empty:
        raise ValueError("Dataset is empty.")

    # Check duplicate columns
    if df.columns.duplicated().any():
        raise ValueError("Dataset contains duplicate columns.")

    # Check required columns
    required_columns = EXPECTED_FEATURES + [TARGET_COLUMN]

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Check numerical data types
    if not all(
        pd.api.types.is_numeric_dtype(df[col])
        for col in required_columns
    ):
        raise TypeError("All dataset features must be numerical.")

    # Check infinite values
    if not all(
        (~df[col].isin([float("inf"), float("-inf")])).all()
        for col in required_columns
    ):
        raise ValueError("Dataset contains infinite values.")

    # Check missing values
    missing_values = df[required_columns].isnull().sum()

    if missing_values.any():
        raise ValueError(
            f"Missing values found:\n{missing_values[missing_values > 0]}"
        )

    # Check target values
    if (df[TARGET_COLUMN] < 0).any():
        raise ValueError("Target contains negative values.")

    print("Dataset validation successful!")

    return True