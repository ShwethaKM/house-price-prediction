from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from src.validation import EXPECTED_FEATURES
from sklearn.tree import DecisionTreeRegressor,plot_tree
import matplotlib.pyplot as plt


def create_preprocessor():
    numerical_pipeline = Pipeline([('imputer',SimpleImputer(strategy='median'))])
    column_transformer_preprocessor = ColumnTransformer([('numerical',numerical_pipeline,EXPECTED_FEATURES)],
                                                     remainder='drop',
                                                     verbose_feature_names_out=False)

    return column_transformer_preprocessor

def build_pipeline(config):
    tree_config = config["models"]["decision_tree"]
    decision_tree = DecisionTreeRegressor(criterion=tree_config["criterion"],
                                          splitter=tree_config["splitter"],
                                          max_depth=tree_config["max_depth"],
                                          min_samples_split=tree_config["min_samples_split"],
                                          min_samples_leaf=tree_config["min_samples_leaf"],
                                          random_state=config["project"]["random_state"]
                                          )
    pipeline = Pipeline([('preprocess', create_preprocessor()),
                         ('model',decision_tree)                  
                                  ])

    return pipeline

def save_decision_tree(model,output_path):

    tree_model = model.named_steps["model"]

    plt.figure(figsize=(24, 12))

    plot_tree(
        tree_model,
        feature_names=EXPECTED_FEATURES,
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=8
    )

    plt.title("Decision Tree Regression - First 3 Levels")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()