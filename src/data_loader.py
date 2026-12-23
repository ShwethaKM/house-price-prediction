from sklearn.datasets import fetch_california_housing
from pathlib import Path
import yaml
import pandas as pd
from src.validation import validate_dataset
from src.config_loader import load_configuration_file, PROJECT_ROOT

def download_or_return_original_data():

    config = load_configuration_file()
    original_file_path  = PROJECT_ROOT / config["data"]["original_path"]
    original_file_path.parent.mkdir(parents=True, exist_ok=True)

    if original_file_path.exists():

        print("Loading existing original dataset.")
        df = pd.read_csv(original_file_path)
        
    else:
        
        print("Downloading California Housing dataset.")
        housing_dataframe = fetch_california_housing(as_frame=True).frame
        df = housing_dataframe.copy()
        df.to_csv(original_file_path, index=False)
        print("Dataset saved at:", original_file_path)
        
    validate_dataset(df)

    return df

# if __name__ == "__main__":

#     df = download_or_return_original_data()

    # print("\nDataset shape:")
    # print(df.shape)

    # print("\nFirst five records:")
    # print(df.head())