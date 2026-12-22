
# House Price Prediction

## Project Overview

An end-to-end regression project comparing
Decision Tree Regressor and XGBoost Regressor
for predicting California house prices.

## Dataset

California Housing Dataset from Scikit-learn.

- 20,640 observations
- 8 numerical features
- 1 target variable

## Algorithms

1. DecisionTreeRegressor
2. XGBRegressor

## Project Structure

- data: Dataset storage
- src: Source code
- notebooks: Exploratory analysis
- configs: Configuration files
- models: Trained models
- reports: Evaluation results
<!-- - tests: Unit tests -->

## Installation

Create a virtual environment:

python -m venv venv

Activate:

venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

## Stage 1: Data Loading and EDA

Load dataset:

python -m src.data_loader

Run EDA:

python -m src.eda

Run tests:

python -m pytest tests/ -v

## Future Stages

<!-- - Data preprocessing
- Decision Tree training
- XGBoost training
- Hyperparameter tuning
- Model evaluation
- MLflow tracking
- FastAPI deployment
- Docker deployment -->