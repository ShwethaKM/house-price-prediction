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

def feature_analysis(df):
     features = df.drop(columns=["MedHouseVal"]).columns
     for feature in features:
        plt.figure(figsize=(8, 5))
        sns.histplot(data = df,x=feature,bins=40,kde=True).title(f"Distribution of {feature}")
        save_plot(f"{feature}_distribution.png")

def outliers_analysis(df):
    features = df.drop(columns=["MedHouseVal"]).columns
    for feature in features:
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df,x = feature)
        plt.title(f"Outlier Analysis - {feature}")
        plt.tight_layout()
        save_plot(f"{feature}_boxplot.png")

def correlation_analysis(df):
    correlation = df.corr(numeric_only=True)
    print("Correlation with target : ",(correlation["MedHouseVal"]).sort_values(ascending = False))
    plt.figure(figsize=(11, 8))
    sns.heatmap(correlation,annot=True,cmap='coolwarm',fmt='.2f')
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    save_plot("correlation_matrix.png")

def run_eda():

    df = load_original_data()

    perform_eda(df)

    target_analysis(df)

    feature_analysis(df)

    outliers_analysis(df)

    correlation_analysis(df)

    print("\nEDA completed successfully!")


if __name__ == "__main__":

    run_eda()