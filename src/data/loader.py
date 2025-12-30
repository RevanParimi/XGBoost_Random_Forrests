"""
Data loading module
"""
import pandas as pd
import os
from typing import Tuple, Optional
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataLoader:
    """Load data from various sources"""
    
    def __init__(self, data_path: str):
        """
        Initialize data loader
        
        Args:
            data_path: Path to data directory
        """
        self.data_path = data_path
    
    def load_csv(self, filename: str, **kwargs) -> pd.DataFrame:
        """
        Load data from CSV file
        
        Args:
            filename: CSV filename
            **kwargs: Additional arguments for pd.read_csv
        
        Returns:
            DataFrame
        """
        filepath = os.path.join(self.data_path, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        
        logger.info(f"Loading data from {filepath}")
        df = pd.read_csv(filepath, **kwargs)
        logger.info(f"Loaded {len(df)} rows and {len(df.columns)} columns")
        
        return df
    
    def load_excel(self, filename: str, **kwargs) -> pd.DataFrame:
        """Load data from Excel file"""
        filepath = os.path.join(self.data_path, filename)
        logger.info(f"Loading data from {filepath}")
        df = pd.read_excel(filepath, **kwargs)
        logger.info(f"Loaded {len(df)} rows and {len(df.columns)} columns")
        return df
    
    def save_data(self, df: pd.DataFrame, filename: str, output_path: str):
        """
        Save DataFrame to CSV
        
        Args:
            df: DataFrame to save
            filename: Output filename
            output_path: Output directory
        """
        os.makedirs(output_path, exist_ok=True)
        filepath = os.path.join(output_path, filename)
        df.to_csv(filepath, index=False)
        logger.info(f"Saved data to {filepath}")
    
    def get_data_info(self, df: pd.DataFrame) -> dict:
        """
        Get basic information about the dataset
        
        Args:
            df: Input DataFrame
        
        Returns:
            Dictionary with data statistics
        """
        info = {
            'n_rows': len(df),
            'n_columns': len(df.columns),
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'memory_usage': df.memory_usage(deep=True).sum() / 1024**2  # MB
        }
        
        logger.info(f"Dataset info: {info['n_rows']} rows, {info['n_columns']} columns")
        return info