from src.data_loader import download_or_return_original_data
from src.config_loader import load_configuration_file
from sklearn.model_selection import train_test_split
from src.preprocessing import build_pipeline


def perform_train_test_split(dataframe):

    config = load_configuration_file()
    X = dataframe[config["data"]["expected_features"]]
    y = dataframe[config["data"]["target_column"]]

    X_train,X_test,y_train,y_test = train_test_split(X,y,
                                    test_size=config["project"]["test_size"],
                                    random_state=config["project"]["random_state"])

    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)

    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)

    print("Train target describe :", y_train.describe())

    print("Test target describe :",y_test.describe())

    #numerical_pipeline = build_pipeline()

    return X_train,X_test,y_train,y_test

if __name__ == "__main__":

    perform_train_test_split(download_or_return_original_data())

    print("Data preparation completed successfully!")