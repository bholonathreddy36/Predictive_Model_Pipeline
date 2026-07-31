"""
training.py

Modular model training engine supporting both classification and regression tasks.
Trains the following models:
- Linear Regression (Regression)
- Logistic Regression (Classification)
- Decision Tree (Classification & Regression)
- Random Forest (Classification & Regression)
- XGBoost (Classification & Regression)

Returns all trained model instances and provides model saving capabilities.
"""

import os
import logging
from typing import Dict, Any, Union, Optional
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Modular Model Trainer class for training multiple algorithms and serializing model artifacts.
    """

    @staticmethod
    def get_model_instances(task_type: str = "classification", random_state: int = 42) -> Dict[str, Any]:
        """
        Instantiates uninitialized model objects based on the specified task type.

        Args:
            task_type (str): 'classification' or 'regression'.
            random_state (int): Seed for random number generation.

        Returns:
            Dict[str, Any]: Dictionary mapping algorithm names to estimator instances.
        """
        task_type = task_type.lower().strip()
        if task_type == "classification":
            return {
                "Logistic Regression": LogisticRegression(random_state=random_state, max_iter=1000),
                "Decision Tree": DecisionTreeClassifier(random_state=random_state),
                "Random Forest": RandomForestClassifier(random_state=random_state, n_estimators=100),
                "XGBoost": XGBClassifier(random_state=random_state, eval_metric="logloss")
            }
        elif task_type == "regression":
            return {
                "Linear Regression": LinearRegression(),
                "Decision Tree": DecisionTreeRegressor(random_state=random_state),
                "Random Forest": RandomForestRegressor(random_state=random_state, n_estimators=100),
                "XGBoost": XGBRegressor(random_state=random_state)
            }
        else:
            raise ValueError(f"Unsupported task_type: '{task_type}'. Must be 'classification' or 'regression'.")

    @classmethod
    def train_all_models(
        cls,
        X_train: Union[pd.DataFrame, np.ndarray],
        y_train: Union[pd.Series, np.ndarray],
        task_type: str = "classification",
        random_state: int = 42
    ) -> Dict[str, Any]:
        """
        Trains all algorithm models on the training dataset.

        Args:
            X_train (Union[pd.DataFrame, np.ndarray]): Training features matrix.
            y_train (Union[pd.Series, np.ndarray]): Target labels/values.
            task_type (str): 'classification' or 'regression'.
            random_state (int): Seed for reproducibility.

        Returns:
            Dict[str, Any]: Dictionary of trained models {model_name: fitted_model_instance}.
        """
        models = cls.get_model_instances(task_type=task_type, random_state=random_state)
        trained_models: Dict[str, Any] = {}

        logger.info(f"Starting model training suite for task_type='{task_type}' across {len(models)} algorithms...")

        for name, model in models.items():
            try:
                logger.info(f"Training [{name}]...")
                model.fit(X_train, y_train)
                trained_models[name] = model
                logger.info(f"Successfully trained [{name}].")
            except Exception as e:
                logger.error(f"Failed to train [{name}]: {str(e)}")

        return trained_models

    @staticmethod
    def save_model(model: Any, filepath: str) -> str:
        """
        Serializes and saves a trained model instance to disk using joblib.

        Args:
            model (Any): Fitted estimator object.
            filepath (str): Target file destination path.

        Returns:
            str: Saved file path.
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(model, filepath)
        logger.info(f"Saved model artifact to disk: {filepath}")
        return filepath


# Standalone helper functions
def train_classification_models(
    X_train: Union[pd.DataFrame, np.ndarray],
    y_train: Union[pd.Series, np.ndarray],
    random_state: int = 42
) -> Dict[str, Any]:
    """Helper function to train all classification models."""
    return ModelTrainer.train_all_models(X_train, y_train, task_type="classification", random_state=random_state)


def train_regression_models(
    X_train: Union[pd.DataFrame, np.ndarray],
    y_train: Union[pd.Series, np.ndarray],
    random_state: int = 42
) -> Dict[str, Any]:
    """Helper function to train all regression models."""
    return ModelTrainer.train_all_models(X_train, y_train, task_type="regression", random_state=random_state)


def save_trained_model(model: Any, filepath: str) -> str:
    """Helper function to serialize and save a trained model."""
    return ModelTrainer.save_model(model, filepath)


# Quick demo execution block
if __name__ == "__main__":
    from sklearn.datasets import make_classification, make_regression

    logger.info("--- Demo 1: Classification Models ---")
    X_cls, y_cls = make_classification(n_samples=200, n_features=5, random_state=42)
    cls_models = train_classification_models(X_cls, y_cls)
    print("\nTrained Classification Models:")
    for name, model in cls_models.items():
        print(f" - {name}: {type(model).__name__}")

    logger.info("\n--- Demo 2: Regression Models ---")
    X_reg, y_reg = make_regression(n_samples=200, n_features=5, random_state=42)
    reg_models = train_regression_models(X_reg, y_reg)
    print("\nTrained Regression Models:")
    for name, model in reg_models.items():
        print(f" - {name}: {type(model).__name__}")
