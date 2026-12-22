from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from src.validation import EXPECTED_FEATURES
from sklearn.tree import DecisionTreeRegressor


def create_preprocessor():
    numerical_pipeline = Pipeline([('imputer',SimpleImputer(strategy='median'))])
    column_transformer_preprocessor = ColumnTransformer([('numerical',numerical_pipeline,EXPECTED_FEATURES)],
                                                     remainder='drop',
                                                     verbose_feature_names_out=False)

    return column_transformer_preprocessor

def build_pipeline():
    pipeline = Pipeline([('preprocess', create_preprocessor()),
                                   ('model',DecisionTreeRegressor())                  
                                  ])

    return pipeline