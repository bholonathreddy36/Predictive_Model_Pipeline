"""
main.py

FastAPI REST API server for the Predictive Model Development & Evaluation Pipeline.
Exposes endpoints for dataset upload, data preview, preprocessing, model training,
evaluation dashboard metrics, and model predictions.
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from backend.data_loader import DataLoader
    from backend.preprocessing import DataPreprocessor
    from backend.training import ModelTrainer
    from backend.evaluation import ModelEvaluator
    from backend.model_selection import ModelSelector
    from backend.prediction import ModelPredictor
except ModuleNotFoundError:
    from data_loader import DataLoader
    from preprocessing import DataPreprocessor
    from training import ModelTrainer
    from evaluation import ModelEvaluator
    from model_selection import ModelSelector
    from prediction import ModelPredictor

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Initialize FastAPI App
app = FastAPI(
    title="Predictive Model Pipeline API",
    description="End-to-End Predictive Model Development & Evaluation API using FastAPI & Scikit-Learn",
    version="1.0.0"
)

# Configure CORS Middleware for Frontend React App integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins for local dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global in-memory pipeline state cache
DATASET_PATH = "datasets/raw/uploaded_dataset.csv"
PROCESSED_DATASET_PATH = "datasets/processed/cleaned_dataset.csv"
MODEL_PATH = "models/trained/best_model.pkl"
EVALUATION_REPORT_PATH = "reports/metrics/evaluation_report.json"

pipeline_state: Dict[str, Any] = {
    "current_dataset": None,  # pd.DataFrame
    "target_column": None,
    "task_type": "classification",
    "last_evaluation": None
}


class PreprocessRequest(BaseModel):
    remove_duplicates: bool = True
    num_strategy: str = "median"  # median, mean, zero
    cat_strategy: str = "mode"    # mode, missing
    target_column: Optional[str] = None
    scaling_method: Optional[str] = "standard"  # standard, none


class TrainRequest(BaseModel):
    target_column: str
    task_type: str = "classification"  # classification or regression
    primary_metric: Optional[str] = "f1_score"  # f1_score, accuracy, roc_auc, r2_score, rmse
    test_size: float = 0.2


class PredictRowRequest(BaseModel):
    features: Dict[str, Any]


@app.get("/")
def read_root():
    return {
        "status": "backend_running",
        "message": "Predictive Model Development & Evaluation Pipeline API is running.",
        "documentation": "/docs"
    }


@app.post("/api/upload-dataset")
async def upload_dataset(file: UploadFile = File(...)):
    """
    Ingests and validates an uploaded CSV file, saving it to disk.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    try:
        content = await file.read()
        df = DataLoader.load_csv(content)

        # Save to datasets/raw/
        os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)
        df.to_csv(DATASET_PATH, index=False)

        # Update state
        pipeline_state["current_dataset"] = df.copy()

        summary = DataLoader.get_dataset_info(df)
        summary["filename"] = file.filename
        summary["message"] = "Dataset uploaded successfully."

        return summary
    except Exception as e:
        logger.error(f"Error uploading dataset: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to process CSV: {str(e)}")


@app.get("/api/dataset-summary")
def get_dataset_summary():
    """
    Returns preview data, column list, shape, missing count, and statistics of current dataset.
    """
    if pipeline_state["current_dataset"] is not None:
        df = pipeline_state["current_dataset"]
    elif os.path.exists(DATASET_PATH):
        df = pd.read_csv(DATASET_PATH)
        pipeline_state["current_dataset"] = df
    else:
        raise HTTPException(status_code=404, detail="No dataset uploaded yet. Please upload a CSV first.")

    info = DataLoader.get_dataset_info(df)

    # Missing value count per column
    missing_counts = df.isnull().sum().to_dict()
    info["missing_counts"] = {col: int(cnt) for col, cnt in missing_counts.items()}

    # Numerical statistics
    num_cols = DataPreprocessor.detect_numerical_columns(df)
    if num_cols:
        desc = df[num_cols].describe().round(3).to_dict()
        info["numerical_stats"] = desc
    else:
        info["numerical_stats"] = {}

    return info


@app.post("/api/preprocess")
def preprocess_dataset(req: PreprocessRequest):
    """
    Applies duplicate removal, missing value imputation, and feature encoding/scaling.
    """
    if pipeline_state["current_dataset"] is not None:
        df = pipeline_state["current_dataset"].copy()
    elif os.path.exists(DATASET_PATH):
        df = pd.read_csv(DATASET_PATH)
    else:
        raise HTTPException(status_code=404, detail="No dataset found. Please upload a dataset first.")

    try:
        # 1. Remove Duplicates
        dups_removed = 0
        if req.remove_duplicates:
            df, dups_removed = DataPreprocessor.remove_duplicates(df)

        # 2. Fill Missing Values
        df, fill_summary = DataPreprocessor.fill_missing_values(
            df,
            num_strategy=req.num_strategy,
            cat_strategy=req.cat_strategy
        )

        # Save processed dataset
        os.makedirs(os.path.dirname(PROCESSED_DATASET_PATH), exist_ok=True)
        df.to_csv(PROCESSED_DATASET_PATH, index=False)
        pipeline_state["current_dataset"] = df.copy()

        summary = DataLoader.get_dataset_info(df)
        summary["duplicates_removed"] = dups_removed
        summary["fill_summary"] = fill_summary
        summary["message"] = "Dataset preprocessing completed successfully."

        return summary
    except Exception as e:
        logger.error(f"Preprocessing error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Preprocessing failed: {str(e)}")


@app.post("/api/train")
def train_models(req: TrainRequest):
    """
    Executes model training for Linear Regression, Logistic Regression, Decision Tree,
    Random Forest, and XGBoost, evaluates metrics, selects champion model, and saves best_model.pkl.
    """
    if pipeline_state["current_dataset"] is not None:
        df = pipeline_state["current_dataset"].copy()
    elif os.path.exists(PROCESSED_DATASET_PATH):
        df = pd.read_csv(PROCESSED_DATASET_PATH)
    elif os.path.exists(DATASET_PATH):
        df = pd.read_csv(DATASET_PATH)
    else:
        raise HTTPException(status_code=404, detail="No dataset found to train models.")

    if req.target_column not in df.columns:
        raise HTTPException(status_code=400, detail=f"Target column '{req.target_column}' not found in dataset.")

    try:
        # Separate features and target
        X = df.drop(columns=[req.target_column])
        y = df[req.target_column]

        # Handle non-numeric columns in features X
        cat_cols = DataPreprocessor.detect_categorical_columns(X)
        if cat_cols:
            X, _ = DataPreprocessor.apply_one_hot_encoding(X, columns=cat_cols, drop_first=True)

        # Label encode target y if categorical classification
        if req.task_type == "classification" and (y.dtype == "object" or y.dtype == "category" or y.dtype == "string"):
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            y = le.fit_transform(y.astype(str))

        # Fill any remaining NaNs in features
        X, _ = DataPreprocessor.fill_missing_values(X)

        # Train/Test Split
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=req.test_size, random_state=42
        )

        # 1. Train all models
        trained_models = ModelTrainer.train_all_models(
            X_train, y_train, task_type=req.task_type, random_state=42
        )

        # 2. Compare & Select Champion Model (Saves best_model.pkl)
        best_name, best_model, best_metrics, selection_summary = ModelSelector.compare_and_select_best(
            trained_models=trained_models,
            X_test=X_test,
            y_test=y_test,
            task_type=req.task_type,
            primary_metric=req.primary_metric,
            save_dir="models/trained",
            filename="best_model.pkl"
        )

        # Save evaluation report JSON
        os.makedirs(os.path.dirname(EVALUATION_REPORT_PATH), exist_ok=True)
        with open(EVALUATION_REPORT_PATH, "w") as f:
            json.dump(selection_summary, f, indent=2)

        pipeline_state["last_evaluation"] = selection_summary
        pipeline_state["target_column"] = req.target_column
        pipeline_state["task_type"] = req.task_type

        return selection_summary

    except Exception as e:
        logger.error(f"Error during model training: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Model training failed: {str(e)}")


@app.get("/api/evaluation")
def get_evaluation_dashboard():
    """
    Returns evaluation metrics leaderboard, champion model details, and performance comparison.
    """
    if pipeline_state["last_evaluation"] is not None:
        return pipeline_state["last_evaluation"]

    if os.path.exists(EVALUATION_REPORT_PATH):
        with open(EVALUATION_REPORT_PATH, "r") as f:
            report = json.load(f)
        pipeline_state["last_evaluation"] = report
        return report

    raise HTTPException(status_code=404, detail="No evaluation results found. Please run model training first.")


@app.post("/api/predict")
async def predict_new_data(file: Optional[UploadFile] = File(None)):
    """
    Runs predictions using saved `best_model.pkl` on an uploaded CSV test dataset.
    """
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=404, detail="Model artifact 'best_model.pkl' not found. Train models first.")

    if file is None:
        raise HTTPException(status_code=400, detail="Please attach a CSV file for predictions.")

    try:
        content = await file.read()
        predictor = ModelPredictor(model_path=MODEL_PATH)
        results = predictor.predict_from_csv(content, as_json=False)
        return results
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/api/predict-row")
def predict_single_row(req: PredictRowRequest):
    """
    Runs prediction for a single JSON feature payload using `best_model.pkl`.
    """
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=404, detail="Model artifact 'best_model.pkl' not found. Train models first.")

    try:
        df_input = pd.DataFrame([req.features])
        predictor = ModelPredictor(model_path=MODEL_PATH)
        results = predictor.predict_from_dataframe(df_input)
        return results
    except Exception as e:
        logger.error(f"Single row prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Single row prediction failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
