"""
evaluation.py

Model evaluation module for computing performance metrics across classification and regression models.
Returns evaluation metrics in clean JSON format.

Metrics Supported:
Classification:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC Score

Regression:
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R-squared (R2 Score)
"""

import json
import logging
from typing import Dict, Any, Union, Optional
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Evaluates machine learning model predictions and formats metrics as JSON summaries.
    """

    @staticmethod
    def evaluate_classification(
        y_true: Union[pd.Series, np.ndarray, list],
        y_pred: Union[pd.Series, np.ndarray, list],
        y_prob: Optional[Union[pd.Series, np.ndarray, list]] = None,
        average: str = "binary"
    ) -> Dict[str, Any]:
        """
        Calculates classification metrics: Accuracy, Precision, Recall, F1 Score, and ROC AUC.

        Args:
            y_true: Ground truth target labels.
            y_pred: Predicted class labels.
            y_prob: Predicted probabilities for positive class (required for ROC AUC).
            average: Metric averaging method for multi-class ('binary', 'weighted', 'macro').

        Returns:
            Dict[str, Any]: Dictionary of calculated classification metrics.
        """
        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)

        acc = float(accuracy_score(y_true_arr, y_pred_arr))
        prec = float(precision_score(y_true_arr, y_pred_arr, average=average, zero_division=0))
        rec = float(recall_score(y_true_arr, y_pred_arr, average=average, zero_division=0))
        f1 = float(f1_score(y_true_arr, y_pred_arr, average=average, zero_division=0))

        roc_auc: Optional[float] = None
        if y_prob is not None:
            try:
                y_prob_arr = np.array(y_prob)
                if len(np.unique(y_true_arr)) > 2:
                    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr, multi_class="ovr"))
                else:
                    # Handle binary probabilities shape (N, 2) or (N,)
                    if y_prob_arr.ndim == 2 and y_prob_arr.shape[1] == 2:
                        roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr[:, 1]))
                    else:
                        roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
            except Exception as e:
                logger.warning(f"Could not calculate ROC AUC score: {str(e)}")
                roc_auc = None

        metrics = {
            "task_type": "classification",
            "metrics": {
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(roc_auc, 4) if roc_auc is not None else None
            }
        }
        return metrics

    @staticmethod
    def evaluate_regression(
        y_true: Union[pd.Series, np.ndarray, list],
        y_pred: Union[pd.Series, np.ndarray, list]
    ) -> Dict[str, Any]:
        """
        Calculates regression metrics: RMSE, MAE, and R2 Score.

        Args:
            y_true: Ground truth target numerical values.
            y_pred: Predicted target numerical values.

        Returns:
            Dict[str, Any]: Dictionary of calculated regression metrics.
        """
        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)

        mse = mean_squared_error(y_true_arr, y_pred_arr)
        rmse = float(np.sqrt(mse))
        mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
        r2 = float(r2_score(y_true_arr, y_pred_arr))

        metrics = {
            "task_type": "regression",
            "metrics": {
                "rmse": round(rmse, 4),
                "mae": round(mae, 4),
                "r2_score": round(r2, 4)
            }
        }
        return metrics

    @classmethod
    def evaluate_model(
        cls,
        model: Any,
        X_test: Union[pd.DataFrame, np.ndarray],
        y_test: Union[pd.Series, np.ndarray],
        task_type: str = "classification",
        model_name: str = "Model"
    ) -> Dict[str, Any]:
        """
        Generates predictions from a trained model and computes metrics formatted for JSON export.

        Args:
            model: Trained estimator object.
            X_test: Test features.
            y_test: Test target.
            task_type: 'classification' or 'regression'.
            model_name: Descriptive name of the model.

        Returns:
            Dict[str, Any]: Model evaluation output dictionary.
        """
        task_type = task_type.lower().strip()
        y_pred = model.predict(X_test)

        if task_type == "classification":
            y_prob = None
            if hasattr(model, "predict_proba"):
                try:
                    y_prob = model.predict_proba(X_test)
                except Exception:
                    y_prob = None
            elif hasattr(model, "decision_function"):
                try:
                    y_prob = model.decision_function(X_test)
                except Exception:
                    y_prob = None

            evaluation_result = cls.evaluate_classification(y_test, y_pred, y_prob=y_prob)
        elif task_type == "regression":
            evaluation_result = cls.evaluate_regression(y_test, y_pred)
        else:
            raise ValueError(f"Unsupported task_type: '{task_type}'.")

        evaluation_result["model_name"] = model_name
        return evaluation_result

    @staticmethod
    def to_json_string(metrics_dict: Dict[str, Any], indent: int = 2) -> str:
        """
        Converts metric dictionary to formatted JSON string.

        Args:
            metrics_dict (Dict[str, Any]): Dictionary of metrics.
            indent (int): Indentation level for JSON formatting.

        Returns:
            str: JSON string payload.
        """
        return json.dumps(metrics_dict, indent=indent)


# Standalone helper functions
def evaluate_classification_metrics(
    y_true: Union[pd.Series, np.ndarray, list],
    y_pred: Union[pd.Series, np.ndarray, list],
    y_prob: Optional[Union[pd.Series, np.ndarray, list]] = None,
    as_json: bool = False
) -> Union[Dict[str, Any], str]:
    """Helper function to calculate classification metrics."""
    result = ModelEvaluator.evaluate_classification(y_true, y_pred, y_prob)
    return ModelEvaluator.to_json_string(result) if as_json else result


def evaluate_regression_metrics(
    y_true: Union[pd.Series, np.ndarray, list],
    y_pred: Union[pd.Series, np.ndarray, list],
    as_json: bool = False
) -> Union[Dict[str, Any], str]:
    """Helper function to calculate regression metrics."""
    result = ModelEvaluator.evaluate_regression(y_true, y_pred)
    return ModelEvaluator.to_json_string(result) if as_json else result


# Quick demo execution block
if __name__ == "__main__":
    logger.info("Running evaluation.py demonstration...")

    # Classification Test Data
    y_true_cls = [0, 1, 1, 0, 1, 0, 1, 1, 0, 0]
    y_pred_cls = [0, 1, 1, 0, 0, 0, 1, 1, 0, 1]
    y_prob_cls = [0.1, 0.9, 0.8, 0.2, 0.4, 0.3, 0.85, 0.95, 0.15, 0.6]

    cls_result = evaluate_classification_metrics(y_true_cls, y_pred_cls, y_prob_cls, as_json=True)
    print("\n" + "=" * 60)
    print("CLASSIFICATION EVALUATION METRICS (JSON OUTPUT)")
    print("=" * 60)
    print(cls_result)

    # Regression Test Data
    y_true_reg = [100.0, 150.0, 200.0, 250.0, 300.0]
    y_pred_reg = [105.0, 148.0, 204.0, 242.0, 308.0]

    reg_result = evaluate_regression_metrics(y_true_reg, y_pred_reg, as_json=True)
    print("\n" + "=" * 60)
    print("REGRESSION EVALUATION METRICS (JSON OUTPUT)")
    print("=" * 60)
    print(reg_result)
    print("=" * 60 + "\n")
