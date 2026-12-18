from src.data_loader import load_configuration_file,PROJECT_ROOT
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.validation import validate_dataset

def load_original_data():
    configuration = load_configuration_file()
    original_file_path  = PROJECT_ROOT / configuration["data"]["original_path"]

    if not original_file_path.exists():
        raise FileNotFoundError("Raw dataset not found. Run python -m src.data_loader first.")

    df = pd.read_csv(original_file_path)
    validate_dataset(df)
    return df

def perform_eda(df):
    print("Shape : ", df.shape)
    print("Head : ", df.head())
    print("Dtypes :" , df.dtypes)
    print("Info : ",df.info())
    print("Describe : ",df.describe().T)
    print("Missing values :",df.isnull().sum())
    print("Duplicated Records :",df.duplicated().sum())


def target_analysis(df):
    target = "MedHouseVal"

    print("TARGET DISTRIBUTION : ",df[target].describe())

    print("TARGET VALUE COUNTS : ",df[target].value_counts().head(10))

    plt.figure(figsize=(8, 5))

    sns.histplot(data=df,x=target,bins=40,kde=True)    

    plt.title("Distribution of Median House Value")
    plt.xlabel("Median House Value ($100,000 units)")
    plt.ylabel("Frequency")

    save_plot("target_distribution.png")

def save_plot(filename):
    config = load_configuration_file()
    image_dir = PROJECT_ROOT / config["eda"]["output_dir"]
    image_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(image_dir / filename)
    plt.close()