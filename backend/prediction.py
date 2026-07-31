"""
prediction.py

Inference module for loading `best_model.pkl`, accepting new CSV datasets,
generating predictions (and probabilities when applicable), and returning formatted JSON results.
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Union, Optional
import numpy as np
import pandas as pd
import joblib

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from backend.data_loader import DataLoader
except ModuleNotFoundError:
    from data_loader import DataLoader

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class ModelPredictor:
    """
    Inference engine that loads saved model artifacts and generates predictions on new CSV data.
    """

    def __init__(self, model_path: str = "models/trained/best_model.pkl"):
        """
        Initializes the predictor by loading the serialized model from disk.

        Args:
            model_path (str): Path to saved model file (default: 'models/trained/best_model.pkl').
        """
        self.model_path = model_path
        self.model = self.load_model(model_path)

    @staticmethod
    def load_model(model_path: str = "models/trained/best_model.pkl") -> Any:
        """
        Loads the saved model artifact using Joblib.

        Args:
            model_path (str): Path to .pkl / .joblib model file.

        Returns:
            Any: Loaded model object.
        """
        if not os.path.exists(model_path):
            logger.error(f"Model file not found at path: {model_path}")
            raise FileNotFoundError(f"Model artifact not found at '{model_path}'. Please train a model first.")

        try:
            model = joblib.load(model_path)
            logger.info(f"Successfully loaded model artifact from: {model_path}")
            return model
        except Exception as e:
            logger.error(f"Failed to load model file '{model_path}': {str(e)}")
            raise RuntimeError(f"Error loading model artifact: {str(e)}")

    def predict_from_dataframe(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generates predictions for a given Pandas DataFrame.

        Args:
            df (pd.DataFrame): Input features DataFrame.

        Returns:
            Dict[str, Any]: Dictionary containing predictions, probabilities (if applicable), and sample count.
        """
        if df.empty:
            raise ValueError("Input DataFrame is empty.")

        logger.info(f"Generating predictions for input data with shape: {df.shape}")

        # Check feature alignment if model specifies feature names
        if hasattr(self.model, "feature_names_in_"):
            expected_features = list(self.model.feature_names_in_)
            missing = [f for f in expected_features if f not in df.columns]
            if missing:
                logger.warning(f"Missing expected features: {missing}. Filling missing features with 0.")
                for col in missing:
                    df[col] = 0
            # Reorder columns to match model expected feature names
            df = df[expected_features]

        # 1. Generate Class/Target Predictions
        try:
            raw_preds = self.model.predict(df)
            predictions = raw_preds.tolist() if isinstance(raw_preds, np.ndarray) else list(raw_preds)
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            raise ValueError(f"Inference error: {str(e)}")

        # 2. Extract Probabilities if available (Classification)
        probabilities: Optional[List[Any]] = None
        if hasattr(self.model, "predict_proba"):
            try:
                raw_probs = self.model.predict_proba(df)
                probabilities = raw_probs.tolist() if isinstance(raw_probs, np.ndarray) else list(raw_probs)
            except Exception as e:
                logger.warning(f"Could not compute prediction probabilities: {str(e)}")

        results = {
            "status": "success",
            "total_samples": len(predictions),
            "predictions": predictions,
            "probabilities": probabilities
        }
        return results

    def predict_from_csv(
        self,
        csv_input: Union[str, bytes, Any],
        as_json: bool = True
    ) -> Union[Dict[str, Any], str]:
        """
        Loads CSV dataset, runs model inference, and returns predictions formatted as JSON.

        Args:
            csv_input (Union[str, bytes]): Path to CSV file, byte stream, or file buffer.
            as_json (bool): If True, returns JSON string; else returns Python dictionary.

        Returns:
            Union[Dict[str, Any], str]: Prediction result payload.
        """
        # Load CSV using DataLoader
        df_new = DataLoader.load_csv(csv_input)

        # Generate predictions
        result = self.predict_from_dataframe(df_new)

        if as_json:
            return json.dumps(result, indent=2)
        return result


# Standalone helper functions
def generate_predictions_from_csv(
    csv_input: Union[str, bytes, Any],
    model_path: str = "models/trained/best_model.pkl",
    as_json: bool = True
) -> Union[Dict[str, Any], str]:
    """
    Helper function to load best_model.pkl, ingest CSV file, generate predictions, and return JSON.
    """
    predictor = ModelPredictor(model_path=model_path)
    return predictor.predict_from_csv(csv_input, as_json=as_json)


# Quick demo execution block
if __name__ == "__main__":
    logger.info("Running prediction.py demonstration...")

    # Ensure best_model.pkl exists or train a quick dummy model
    model_file = "models/trained/best_model.pkl"

    # Train a clean sample model with named features for demonstration
    from sklearn.ensemble import RandomForestClassifier
    X_dummy = pd.DataFrame(np.random.rand(100, 4), columns=["age", "income", "credit_score", "experience"])
    y_dummy = np.random.randint(0, 2, 100)
    clf = RandomForestClassifier(random_state=42)
    clf.fit(X_dummy, y_dummy)
    os.makedirs("models/trained", exist_ok=True)
    joblib.dump(clf, model_file)

    # Create matching sample CSV input
    sample_csv = """age,income,credit_score,experience
25.0,50000.0,650,2.5
38.0,75000.0,710,10.0
45.0,120000.0,790,18.0
29.0,48000.0,620,4.0
"""
    logger.info("Ingesting new CSV dataset and generating predictions...")
    json_predictions = generate_predictions_from_csv(sample_csv.encode("utf-8"), model_path=model_file, as_json=True)

    print("\n" + "=" * 60)
    print("PREDICTION RESULTS (JSON OUTPUT)")
    print("=" * 60)
    print(json_predictions)
    print("=" * 60 + "\n")
