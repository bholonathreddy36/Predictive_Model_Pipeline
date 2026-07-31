"""
preprocessing.py

Data preprocessing module providing reusable functions for:
- Removing duplicate rows
- Handling and filling missing values (imputation)
- Automatic detection of numerical and categorical columns
- Label Encoding (ordinal/target categories)
- One-Hot Encoding (nominal categories)
- Feature Scaling using StandardScaler
"""

import logging
from typing import Dict, List, Tuple, Any, Optional, Union
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Reusable data preprocessor class containing methods for dataset cleaning, feature engineering,
    encoding, and scaling.
    """

    @staticmethod
    def detect_numerical_columns(df: pd.DataFrame) -> List[str]:
        """
        Detects and returns all numerical (integer & float) column names in a DataFrame.

        Args:
            df (pd.DataFrame): Input Pandas DataFrame.

        Returns:
            List[str]: List of numerical column names.
        """
        numerical_cols: List[str] = df.select_dtypes(include=[np.number]).columns.tolist()
        logger.info(f"Detected {len(numerical_cols)} numerical columns: {numerical_cols}")
        return numerical_cols

    @staticmethod
    def detect_categorical_columns(df: pd.DataFrame) -> List[str]:
        """
        Detects and returns all categorical (object, string, category, boolean) column names in a DataFrame.

        Args:
            df (pd.DataFrame): Input Pandas DataFrame.

        Returns:
            List[str]: List of categorical column names.
        """
        categorical_cols: List[str] = df.select_dtypes(include=['object', 'string', 'category', 'bool']).columns.tolist()
        logger.info(f"Detected {len(categorical_cols)} categorical columns: {categorical_cols}")
        return categorical_cols

    @staticmethod
    def remove_duplicates(df: pd.DataFrame, subset: Optional[List[str]] = None) -> Tuple[pd.DataFrame, int]:
        """
        Removes duplicate rows from the DataFrame.

        Args:
            df (pd.DataFrame): Input Pandas DataFrame.
            subset (Optional[List[str]]): Specific column names to consider when checking duplicates.

        Returns:
            Tuple[pd.DataFrame, int]: (Cleaned DataFrame without duplicates, Number of rows removed)
        """
        initial_count = len(df)
        df_cleaned = df.drop_duplicates(subset=subset).reset_index(drop=True)
        removed_count = initial_count - len(df_cleaned)

        logger.info(f"Removed {removed_count} duplicate row(s). Total remaining rows: {len(df_cleaned)}")
        return df_cleaned, removed_count

    @classmethod
    def fill_missing_values(
        cls,
        df: pd.DataFrame,
        num_strategy: str = "median",
        cat_strategy: str = "mode",
        custom_fill_values: Optional[Dict[str, Any]] = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Imputes missing values (NaN / Null) in numerical and categorical columns.

        Args:
            df (pd.DataFrame): Input Pandas DataFrame.
            num_strategy (str): Imputation strategy for numerical features ('median', 'mean', 'zero'). Default: 'median'.
            cat_strategy (str): Imputation strategy for categorical features ('mode', 'missing'). Default: 'mode'.
            custom_fill_values (Optional[Dict[str, Any]]): Dictionary specifying specific fill values per column.

        Returns:
            Tuple[pd.DataFrame, Dict[str, Any]]: (DataFrame with missing values filled, Dict of fill values applied)
        """
        df_imputed = df.copy()
        fill_summary: Dict[str, Any] = {}

        # 1. Apply custom column-level fill values if provided
        if custom_fill_values:
            for col, val in custom_fill_values.items():
                if col in df_imputed.columns:
                    missing_cnt = df_imputed[col].isnull().sum()
                    if missing_cnt > 0:
                        df_imputed[col] = df_imputed[col].fillna(val)
                        fill_summary[col] = val
                        logger.info(f"Custom fill applied for '{col}' ({missing_cnt} missing) -> Value: {val}")

        # 2. Auto-impute numerical columns
        num_cols = cls.detect_numerical_columns(df_imputed)
        for col in num_cols:
            missing_cnt = df_imputed[col].isnull().sum()
            if missing_cnt > 0 and col not in fill_summary:
                if num_strategy == "median":
                    fill_val = df_imputed[col].median()
                elif num_strategy == "mean":
                    fill_val = df_imputed[col].mean()
                elif num_strategy == "zero":
                    fill_val = 0
                else:
                    raise ValueError(f"Unsupported numerical strategy: {num_strategy}")

                df_imputed[col] = df_imputed[col].fillna(fill_val)
                fill_summary[col] = fill_val
                logger.info(f"Numerical col '{col}' ({missing_cnt} missing) imputed using {num_strategy} -> {fill_val}")

        # 3. Auto-impute categorical columns
        cat_cols = cls.detect_categorical_columns(df_imputed)
        for col in cat_cols:
            missing_cnt = df_imputed[col].isnull().sum()
            if missing_cnt > 0 and col not in fill_summary:
                if cat_strategy == "mode":
                    mode_series = df_imputed[col].mode()
                    fill_val = mode_series[0] if not mode_series.empty else "Missing"
                elif cat_strategy == "missing":
                    fill_val = "Missing"
                else:
                    raise ValueError(f"Unsupported categorical strategy: {cat_strategy}")

                df_imputed[col] = df_imputed[col].fillna(fill_val)
                fill_summary[col] = fill_val
                logger.info(f"Categorical col '{col}' ({missing_cnt} missing) imputed using {cat_strategy} -> '{fill_val}'")

        return df_imputed, fill_summary

    @staticmethod
    def apply_label_encoding(
        df: pd.DataFrame,
        columns: List[str]
    ) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
        """
        Converts categorical text labels into integer ordinals (0, 1, 2, ...).

        Args:
            df (pd.DataFrame): Input Pandas DataFrame.
            columns (List[str]): Categorical columns to label encode.

        Returns:
            Tuple[pd.DataFrame, Dict[str, LabelEncoder]]: (Transformed DataFrame, Dict of fitted LabelEncoder objects)
        """
        df_encoded = df.copy()
        fitted_encoders: Dict[str, LabelEncoder] = {}

        for col in columns:
            if col in df_encoded.columns:
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                fitted_encoders[col] = le
                logger.info(f"LabelEncoded column '{col}' -> Classes: {le.classes_.tolist()}")

        return df_encoded, fitted_encoders

    @staticmethod
    def apply_one_hot_encoding(
        df: pd.DataFrame,
        columns: List[str],
        drop_first: bool = False
    ) -> Tuple[pd.DataFrame, OneHotEncoder]:
        """
        Converts nominal categorical columns into binary indicator variables (0 or 1).

        Args:
            df (pd.DataFrame): Input Pandas DataFrame.
            columns (List[str]): Categorical columns to one-hot encode.
            drop_first (bool): Whether to drop the first category column to avoid multicollinearity.

        Returns:
            Tuple[pd.DataFrame, OneHotEncoder]: (Transformed DataFrame with OHE features, Fitted OneHotEncoder)
        """
        df_encoded = df.copy()
        ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore', drop='first' if drop_first else None)

        if not columns:
            return df_encoded, ohe

        encoded_array = ohe.fit_transform(df_encoded[columns].astype(str))
        feature_names = ohe.get_feature_names_out(columns)

        df_ohe = pd.DataFrame(encoded_array, columns=feature_names, index=df_encoded.index)
        df_encoded = df_encoded.drop(columns=columns)
        df_encoded = pd.concat([df_encoded, df_ohe], axis=1)

        logger.info(f"One-Hot Encoded columns {columns} into {len(feature_names)} binary columns.")
        return df_encoded, ohe

    @staticmethod
    def apply_standard_scaling(
        df: pd.DataFrame,
        columns: List[str]
    ) -> Tuple[pd.DataFrame, StandardScaler]:
        """
        Standardizes numerical features to have zero mean and unit variance (mean=0, std=1).

        Args:
            df (pd.DataFrame): Input Pandas DataFrame.
            columns (List[str]): Numerical columns to scale.

        Returns:
            Tuple[pd.DataFrame, StandardScaler]: (Transformed DataFrame with scaled values, Fitted StandardScaler)
        """
        df_scaled = df.copy()
        scaler = StandardScaler()

        if not columns:
            return df_scaled, scaler

        df_scaled[columns] = scaler.fit_transform(df_scaled[columns])
        logger.info(f"StandardScaled numerical columns {columns}.")
        return df_scaled, scaler


# Standalone helper function interfaces
def detect_numerical_columns(df: pd.DataFrame) -> List[str]:
    """Helper function to detect numerical columns."""
    return DataPreprocessor.detect_numerical_columns(df)


def detect_categorical_columns(df: pd.DataFrame) -> List[str]:
    """Helper function to detect categorical columns."""
    return DataPreprocessor.detect_categorical_columns(df)


def remove_duplicate_rows(df: pd.DataFrame, subset: Optional[List[str]] = None) -> Tuple[pd.DataFrame, int]:
    """Helper function to remove duplicate rows."""
    return DataPreprocessor.remove_duplicates(df, subset=subset)


def fill_missing_values(
    df: pd.DataFrame,
    num_strategy: str = "median",
    cat_strategy: str = "mode"
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Helper function to fill missing values."""
    return DataPreprocessor.fill_missing_values(df, num_strategy=num_strategy, cat_strategy=cat_strategy)


def label_encode_features(
    df: pd.DataFrame,
    columns: List[str]
) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """Helper function to apply Label Encoding."""
    return DataPreprocessor.apply_label_encoding(df, columns)


def one_hot_encode_features(
    df: pd.DataFrame,
    columns: List[str],
    drop_first: bool = False
) -> Tuple[pd.DataFrame, OneHotEncoder]:
    """Helper function to apply One-Hot Encoding."""
    return DataPreprocessor.apply_one_hot_encoding(df, columns, drop_first=drop_first)


def standard_scale_features(
    df: pd.DataFrame,
    columns: List[str]
) -> Tuple[pd.DataFrame, StandardScaler]:
    """Helper function to apply StandardScaler."""
    return DataPreprocessor.apply_standard_scaling(df, columns)


# Quick demo block
if __name__ == "__main__":
    logger.info("Running preprocessing.py demonstration with Encoders and Scaler...")

    # Sample raw dataset
    raw_data = {
        "age": [25.0, 38.0, 45.0, 29.0, 52.0],
        "income": [50000.0, 75000.0, 120000.0, 48000.0, 95000.0],
        "education": ["Bachelor", "Master", "PhD", "Bachelor", "Master"],  # Ordinal
        "city": ["New York", "London", "Paris", "New York", "London"],     # Nominal
        "churn": ["No", "No", "Yes", "Yes", "No"]                         # Target Label
    }
    df = pd.DataFrame(raw_data)

    print("\n" + "=" * 65)
    print("ORIGINAL DATASET BEFORE ENCODING & SCALING")
    print("=" * 65)
    print(df.to_string(index=True))

    # 1. Label Encoding on Target Column & Ordinal Education
    df_lbl, lbl_encoders = label_encode_features(df, columns=["churn", "education"])

    # 2. One-Hot Encoding on Nominal 'city' Column
    df_ohe, ohe_fitted = one_hot_encode_features(df_lbl, columns=["city"])

    # 3. StandardScaler on Numerical 'age' and 'income'
    df_final, scaler_fitted = standard_scale_features(df_ohe, columns=["age", "income"])

    print("\n" + "=" * 65)
    print("TRANSFORMED DATASET (AFTER LABEL ENCODING, OHE, & SCALING)")
    print("=" * 65)
    print(df_final.round(3).to_string(index=True))
    print("=" * 65 + "\n")
