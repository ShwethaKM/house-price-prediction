import pandas as pd
from src.data_loader import download_or_return_original_data
from src.config_loader import load_configuration_file
from sklearn.model_selection import train_test_split,GridSearchCV
from src.preprocessing import build_pipeline,save_decision_tree
from src.evaluation import evaluate_model
import joblib
from pathlib import Path
import json

config = load_configuration_file()
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# MODEL_DIR = PROJECT_ROOT / "models"
# MODEL_DIR.mkdir(parents=True, exist_ok=True)
# MODEL_PATH = MODEL_DIR / "house_prediction_pipeline.joblib"

def perform_train_test_split(dataframe):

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

    return X_train,X_test,y_train,y_test

def main():

    X_train,X_test,y_train,y_test = perform_train_test_split(download_or_return_original_data())
    model_pipeline = build_pipeline(config)

    param_grid = {
        "model__max_depth": [5, 10, 15, 20, None],
        "model__min_samples_split": [2, 10, 20],
        "model__min_samples_leaf": [1, 5, 10, 20]
    }

    grid_search = GridSearchCV(
        estimator=model_pipeline,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=5,
        n_jobs=-1,
        verbose=1,
        refit=True
    )

#    model_pipeline.fit(X_train, y_train)
    grid_search.fit(X_train,y_train)

    print("Best params : ",grid_search.best_params_)

    best_cv_rmse = -grid_search.best_score_

    print(f"\nBest CV RMSE: {best_cv_rmse:.2f}")

    best_model = grid_search.best_estimator_

    metrics = evaluate_model(
        best_model,
        X_train,
        X_test,
        y_train,
        y_test
    )

    models_dir = PROJECT_ROOT / config["models"]["dir"]
    reports_dir = PROJECT_ROOT / config["project"]["reports_dir"] 
    figures_dir = PROJECT_ROOT / config["eda"]["output_dir"]

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "decision_tree_model.joblib"

    joblib.dump(best_model, model_path)

    print(f"\nSaved model: {model_path}")

    metrics_path = reports_dir / "decision_tree_metrics.json"

    result = {
        "best_parameters" : grid_search.best_params_,
        "best_cv_rmse"  : float(best_cv_rmse),
        "evaluation_metrics" : metrics
    }

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    print(f"Saved metrics: {metrics_path}")

    tree_path = figures_dir / "decision_tree.png"

    save_decision_tree(best_model, tree_path)

    print(f"Saved tree visualization: {tree_path}")

    cv_results = pd.DataFrame(grid_search.cv_results_)
    cv_results_path = reports_dir / "decision_tree_cv_results.csv"
    cv_results.to_csv(cv_results_path,index=False)
    print(f"CV results saved: {cv_results_path}")

    tree_model = best_model.named_steps["model"]

    print("\n MODEL DETAILS ")
    print("Tree depth:", tree_model.get_depth())
    print("Number of leaves:", tree_model.get_n_leaves())
    print("Number of features:", tree_model.n_features_in_)

main()