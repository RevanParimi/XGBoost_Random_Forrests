"""
Feature scaling and normalization
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from src.utils.logger import get_logger

logger = get_logger(__name__)


class FeatureScaler:
    """Scale features using different methods"""
    
    def __init__(self, method: str = 'standard'):
        """
        Initialize scaler
        
        Args:
            method: 'standard', 'minmax', or 'robust'
        """
        self.method = method
        self.scaler = None
        self.feature_names = None
        
        if method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'minmax':
            self.scaler = MinMaxScaler()
        elif method == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaling method: {method}")
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit scaler and transform data"""
        self.feature_names = df.columns
        scaled_data = self.scaler.fit_transform(df)
        
        scaled_df = pd.DataFrame(
            scaled_data, 
            columns=self.feature_names,
            index=df.index
        )
        
        logger.info(f"Features scaled using {self.method} method")
        return scaled_df
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted scaler"""
        scaled_data = self.scaler.transform(df)
        
        scaled_df = pd.DataFrame(
            scaled_data,
            columns=self.feature_names,
            index=df.index
        )
        
        return scaled_df