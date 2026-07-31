"""
data_loader.py

Data ingestion module for loading, validating, and inspecting CSV datasets.
Provides functions to inspect shape, column names, data types, and data previews.
"""

import os
import io
import logging
from typing import Dict, Any, List, Union, Tuple, Optional
import pandas as pd

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class DataLoader:
    """
    Handles CSV dataset loading, file validation, and metadata extraction.
    """

    @staticmethod
    def validate_csv_file(file_input: Union[str, bytes, io.BytesIO]) -> Tuple[bool, str]:
        """
        Validates whether the input file path or byte stream is a non-empty CSV file.

        Args:
            file_input (Union[str, bytes, io.BytesIO]): File path string, raw bytes, or BytesIO stream.

        Returns:
            Tuple[bool, str]: (is_valid, error_message or success_message)
        """
        # Case 1: File path string
        if isinstance(file_input, str):
            if not os.path.exists(file_input):
                return False, f"File not found at path: {file_input}"
            if not file_input.lower().endswith(".csv"):
                return False, "Invalid file format. File extension must be '.csv'."
            if os.path.getsize(file_input) == 0:
                return False, "File is empty (0 bytes)."
            return True, "File path validation successful."

        # Case 2: Bytes or BytesIO (e.g. from FastAPI file upload)
        elif isinstance(file_input, (bytes, io.BytesIO)):
            content = file_input if isinstance(file_input, bytes) else file_input.getvalue()
            if len(content) == 0:
                return False, "Uploaded file buffer is empty (0 bytes)."
            return True, "File stream validation successful."

        return False, "Unsupported file input type."

    @classmethod
    def load_csv(cls, file_input: Union[str, bytes, io.BytesIO], **kwargs) -> pd.DataFrame:
        """
        Loads a CSV file into a pandas DataFrame with error handling.

        Args:
            file_input (Union[str, bytes, io.BytesIO]): File path or stream.
            **kwargs: Additional parameters passed to pandas.read_csv (e.g., sep, encoding).

        Returns:
            pd.DataFrame: Loaded dataset.

        Raises:
            ValueError: If file validation fails or file parsing fails.
        """
        is_valid, message = cls.validate_csv_file(file_input)
        if not is_valid:
            logger.error(f"Validation failed: {message}")
            raise ValueError(f"CSV Validation Error: {message}")

        try:
            if isinstance(file_input, bytes):
                file_stream = io.BytesIO(file_input)
                df = pd.read_csv(file_stream, **kwargs)
            elif isinstance(file_input, io.BytesIO):
                file_input.seek(0)
                df = pd.read_csv(file_input, **kwargs)
            else:
                df = pd.read_csv(file_input, **kwargs)

            if df.empty:
                raise ValueError("Parsed DataFrame contains no rows or columns.")

            logger.info(f"Successfully loaded CSV with shape: {df.shape}")
            return df

        except pd.errors.EmptyDataError:
            logger.error("Pandas parsing failed: File contains no data.")
            raise ValueError("File contains no data.")
        except pd.errors.ParserError as e:
            logger.error(f"Pandas parsing failed: {str(e)}")
            raise ValueError(f"Failed to parse CSV structure: {str(e)}")
        except Exception as e:
            logger.error(f"Unexpected error loading CSV: {str(e)}")
            raise ValueError(f"Error loading CSV file: {str(e)}")

    @staticmethod
    def get_dataset_info(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Extracts metadata summary including shape, column list, data types, and top 5 rows.

        Args:
            df (pd.DataFrame): Input Pandas DataFrame.

        Returns:
            Dict[str, Any]: Dictionary containing dataset metadata and preview.
        """
        rows, cols = df.shape
        column_names: List[str] = df.columns.tolist()
        data_types: Dict[str, str] = {col: str(dtype) for col, dtype in df.dtypes.items()}
        head_five_rows: List[Dict[str, Any]] = df.head(5).to_dict(orient="records")

        summary = {
            "shape": {
                "rows": rows,
                "columns": cols
            },
            "columns": column_names,
            "data_types": data_types,
            "head_five_rows": head_five_rows
        }

        return summary

    @classmethod
    def display_dataset_summary(cls, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Extracts and displays dataset shape, column names, and the first 5 rows to stdout.

        Args:
            df (pd.DataFrame): Input Pandas DataFrame.

        Returns:
            Dict[str, Any]: Summary dictionary.
        """
        info = cls.get_dataset_info(df)

        print("\n" + "=" * 60)
        print("DATASET SUMMARY & METADATA")
        print("=" * 60)
        print(f"Dataset Shape: {info['shape']['rows']} rows x {info['shape']['columns']} columns")
        print("-" * 60)
        print("Column Names:")
        for idx, col in enumerate(info['columns'], 1):
            print(f"  {idx}. {col} ({info['data_types'][col]})")
        print("-" * 60)
        print("First 5 Rows Preview:")
        print(df.head(5).to_string(index=True))
        print("=" * 60 + "\n")

        return info


# Quick demo / testing block
if __name__ == "__main__":
    # Create a small dummy CSV stream for demonstration
    sample_csv_data = """id,age,income,credit_score,churn
1,25,50000,650,0
2,38,75000,710,0
3,45,120000,790,1
4,29,48000,620,1
5,52,95000,740,0
6,31,62000,680,0
"""
    logger.info("Running data_loader.py demonstration...")
    demo_df = DataLoader.load_csv(sample_csv_data.encode('utf-8'))
    DataLoader.display_dataset_summary(demo_df)
