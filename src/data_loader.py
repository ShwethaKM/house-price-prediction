from sklearn.datasets import fetch_california_housing
from pathlib import Path
import yaml
import pandas as pd
from src.validation import validate_dataset

PROJECT_ROOT =  Path(__file__).resolve().parents[1]

def load_configuration_file():

    config_path = PROJECT_ROOT / "configs" / "config.yaml"

    with open(config_path,"r",encoding="utf-8") as file:
        configuration = yaml.safe_load(file)

    return configuration

def download_and_save_data():

    config = load_configuration_file()
    housing_dataframe = fetch_california_housing(as_frame=True).frame

    df = housing_dataframe.copy()
    validate_dataset(df)

    original_file_path  = PROJECT_ROOT / config["data"]["original_path"]
    original_file_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(original_file_path, index=False)
    print("Dataset saved at:", original_file_path)

    return df

if __name__ == "__main__":

    df = download_and_save_data()

    print("\nDataset shape:")
    print(df.shape)

    print("\nFirst five records:")
    print(df.head())