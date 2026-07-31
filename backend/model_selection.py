"""
model_selection.py

Model selection module for comparing multiple trained machine learning models,
identifying the best-performing model based on evaluation metrics, and serializing
the top model as `best_model.pkl` using Joblib.
"""

import os
import sys
import logging
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, Union
import numpy as np
import pandas as pd
import joblib

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from backend.evaluation import ModelEvaluator
except ModuleNotFoundError:
    from evaluation import ModelEvaluator

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class ModelSelector:
    """
    Evaluates candidate models, compares metrics leaderboard, selects champion model,
    and serializes it to disk.
    """

    DEFAULT_METRIC_MAP = {
        "classification": "f1_score",
        "regression": "r2_score"
    }

    @classmethod
    def compare_and_select_best(
        cls,
        trained_models: Dict[str, Any],
        X_test: Union[pd.DataFrame, np.ndarray],
        y_test: Union[pd.Series, np.ndarray],
        task_type: str = "classification",
        primary_metric: Optional[str] = None,
        save_dir: str = "models/trained",
        filename: str = "best_model.pkl"
    ) -> Tuple[str, Any, Dict[str, Any], Dict[str, Any]]:
        """
        Evaluates all candidate models, ranks performance metrics, selects the best model,
        and saves it using Joblib.

        Args:
            trained_models (Dict[str, Any]): Dictionary of {model_name: fitted_model_instance}.
            X_test: Test features matrix.
            y_test: Test target vector.
            task_type (str): 'classification' or 'regression'.
            primary_metric (Optional[str]): Metric to rank models (e.g. 'f1_score', 'accuracy', 'r2_score', 'rmse').
            save_dir (str): Folder path to save the best model file.
            filename (str): Destination filename (default: 'best_model.pkl').

        Returns:
            Tuple[str, Any, Dict[str, Any], Dict[str, Any]]:
                (best_model_name, best_model_instance, best_model_metrics, full_leaderboard_dict)
        """
        task_type = task_type.lower().strip()
        if not trained_models:
            raise ValueError("No trained models provided for selection.")

        # Determine primary evaluation metric
        if not primary_metric:
            primary_metric = cls.DEFAULT_METRIC_MAP.get(task_type, "f1_score" if task_type == "classification" else "r2_score")

        logger.info(f"Comparing {len(trained_models)} models for task_type='{task_type}' based on primary metric: '{primary_metric}'...")

        leaderboard: Dict[str, Dict[str, Any]] = {}
        best_model_name: Optional[str] = None
        best_model_instance: Any = None
        best_score: float = -float("inf") if primary_metric not in ["rmse", "mae"] else float("inf")

        for name, model in trained_models.items():
            eval_res = ModelEvaluator.evaluate_model(
                model=model,
                X_test=X_test,
                y_test=y_test,
                task_type=task_type,
                model_name=name
            )
            metrics = eval_res.get("metrics", {})
            leaderboard[name] = metrics

            if primary_metric not in metrics or metrics[primary_metric] is None:
                logger.warning(f"Primary metric '{primary_metric}' missing for model '{name}'. Skipping metric comparison.")
                continue

            current_score = metrics[primary_metric]

            # Higher is better for most metrics, except error metrics (RMSE, MAE)
            is_better = False
            if primary_metric in ["rmse", "mae"]:
                if current_score < best_score:
                    is_better = True
            else:
                if current_score > best_score:
                    is_better = True

            if is_better or best_model_instance is None:
                best_score = current_score
                best_model_name = name
                best_model_instance = model

        if best_model_name is None:
            raise RuntimeError("Failed to select best model. Check primary metric selection.")

        logger.info(f"Best Model Selected: '{best_model_name}' with {primary_metric} = {best_score}")

        # Save best model artifact as best_model.pkl
        save_path = os.path.join(save_dir, filename)
        cls.save_best_model(best_model_instance, save_path)

        summary_results = {
            "best_model_name": best_model_name,
            "primary_metric": primary_metric,
            "best_score": best_score,
            "save_path": save_path,
            "leaderboard": leaderboard
        }

        return best_model_name, best_model_instance, leaderboard[best_model_name], summary_results

    @staticmethod
    def save_best_model(model: Any, filepath: str = "models/trained/best_model.pkl") -> str:
        """
        Saves the best model instance as best_model.pkl using Joblib.

        Args:
            model (Any): Best fitted model instance.
            filepath (str): Target path.

        Returns:
            str: Absolute file path.
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(model, filepath)
        logger.info(f"Successfully saved best model artifact as Joblib file to: {filepath}")
        return filepath


# Standalone helper functions
def select_and_save_best_model(
    trained_models: Dict[str, Any],
    X_test: Union[pd.DataFrame, np.ndarray],
    y_test: Union[pd.Series, np.ndarray],
    task_type: str = "classification",
    primary_metric: Optional[str] = None,
    save_filepath: str = "models/trained/best_model.pkl"
) -> Dict[str, Any]:
    """
    Helper function to rank models, select best model, and save as best_model.pkl.
    """
    save_dir = os.path.dirname(save_filepath) or "models/trained"
    filename = os.path.basename(save_filepath) or "best_model.pkl"

    best_name, best_model, best_metrics, summary = ModelSelector.compare_and_select_best(
        trained_models=trained_models,
        X_test=X_test,
        y_test=y_test,
        task_type=task_type,
        primary_metric=primary_metric,
        save_dir=save_dir,
        filename=filename
    )
    return summary


# Quick demo execution block
if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    try:
        from backend.training import train_classification_models
    except ModuleNotFoundError:
        from training import train_classification_models

    logger.info("Running model_selection.py demonstration...")

    # Generate synthetic dataset
    X, y = make_classification(n_samples=300, n_features=6, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)

    # 1. Train candidates
    models = train_classification_models(X_tr, y_tr)

    # 2. Select & Save Best Model
    results = select_and_save_best_model(
        trained_models=models,
        X_test=X_te,
        y_test=y_te,
        task_type="classification",
        primary_metric="f1_score",
        save_filepath="models/trained/best_model.pkl"
    )

    print("\n" + "=" * 60)
    print("MODEL SELECTION & LEADERBOARD RESULTS")
    print("=" * 60)
    print(f"Best Model Name: {results['best_model_name']}")
    print(f"Primary Metric ({results['primary_metric']}): {results['best_score']}")
    print(f"Saved Artifact Location: {results['save_path']}")
    print("-" * 60)
    print("Full Leaderboard:")
    for model_name, metrics in results['leaderboard'].items():
        print(f"  - {model_name:20s}: {metrics}")
    print("=" * 60 + "\n")
