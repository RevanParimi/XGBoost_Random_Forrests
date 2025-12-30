"""
Data cleaning and preprocessing
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataCleaner:
    """Clean and preprocess data"""
    
    def __init__(self):
        self.label_encoders = {}
    
    def handle_missing_values(
        self, 
        df: pd.DataFrame, 
        strategy: str = 'mean',
        threshold: float = 0.5
    ) -> pd.DataFrame:
        """
        Handle missing values
        
        Args:
            df: Input DataFrame
            strategy: 'mean', 'median', 'mode', 'drop'
            threshold: Drop columns with missing % > threshold
        """
        df = df.copy()
        
        # Drop columns with too many missing values
        missing_pct = df.isnull().sum() / len(df)
        cols_to_drop = missing_pct[missing_pct > threshold].index
        if len(cols_to_drop) > 0:
            logger.info(f"Dropping columns with >{threshold*100}% missing: {list(cols_to_drop)}")
            df = df.drop(columns=cols_to_drop)
        
        # Handle remaining missing values
        for col in df.columns:
            if df[col].isnull().any():
                if df[col].dtype in ['float64', 'int64']:
                    if strategy == 'mean':
                        df[col].fillna(df[col].mean(), inplace=True)
                    elif strategy == 'median':
                        df[col].fillna(df[col].median(), inplace=True)
                else:
                    # Categorical: use mode
                    df[col].fillna(df[col].mode()[0], inplace=True)
        
        logger.info(f"Missing values handled using {strategy} strategy")
        return df
    
    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate rows"""
        initial_rows = len(df)
        df = df.drop_duplicates()
        removed = initial_rows - len(df)
        if removed > 0:
            logger.info(f"Removed {removed} duplicate rows")
        return df
    
    def encode_categorical(
        self, 
        df: pd.DataFrame, 
        method: str = 'onehot'
    ) -> pd.DataFrame:
        """
        Encode categorical variables
        
        Args:
            df: Input DataFrame
            method: 'onehot' or 'label'
        """
        df = df.copy()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        
        if len(categorical_cols) == 0:
            return df
        
        logger.info(f"Encoding {len(categorical_cols)} categorical columns using {method}")
        
        if method == 'label':
            for col in categorical_cols:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
        
        elif method == 'onehot':
            df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
        
        return df
    
    def handle_outliers(
        self, 
        df: pd.DataFrame, 
        method: str = 'iqr',
        threshold: float = 3.0
    ) -> pd.DataFrame:
        """
        Handle outliers using IQR or Z-score (capping, not removal)
        
        Args:
            df: Input DataFrame
            method: 'iqr' or 'zscore'
            threshold: IQR multiplier or Z-score threshold
        """
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                
                # Cap outliers
                df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
            
            elif method == 'zscore':
                mean = df[col].mean()
                std = df[col].std()
                lower_bound = mean - threshold * std
                upper_bound = mean + threshold * std
                
                # Cap outliers
                df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
        
        logger.info(f"Outliers handled using {method} method")
        return df