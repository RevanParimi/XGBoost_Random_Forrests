"""
Handle class imbalance for classification
"""
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataBalancer:
    """Handle class imbalance"""
    
    def __init__(self, method: str = 'smote', random_state: int = 42):
        """
        Initialize balancer
        
        Args:
            method: 'smote', 'oversample', 'undersample'
            random_state: Random seed
        """
        self.method = method
        self.random_state = random_state
        self.balancer = None
        
        if method == 'smote':
            self.balancer = SMOTE(random_state=random_state)
        elif method == 'oversample':
            self.balancer = RandomOverSampler(random_state=random_state)
        elif method == 'undersample':
            self.balancer = RandomUnderSampler(random_state=random_state)
    
    def check_imbalance(self, y: pd.Series) -> dict:
        """
        Check if dataset is imbalanced
        
        Args:
            y: Target variable
        
        Returns:
            Dictionary with imbalance statistics
        """
        class_counts = y.value_counts()
        imbalance_ratio = class_counts.max() / class_counts.min()
        
        stats = {
            'class_distribution': class_counts.to_dict(),
            'imbalance_ratio': imbalance_ratio,
            'is_imbalanced': imbalance_ratio > 1.5
        }
        
        logger.info(f"Class distribution: {stats['class_distribution']}")
        logger.info(f"Imbalance ratio: {imbalance_ratio:.2f}")
        
        return stats
    
    def balance(self, X: pd.DataFrame, y: pd.Series) -> tuple:
        """
        Balance the dataset
        
        Args:
            X: Features
            y: Target
        
        Returns:
            Balanced X, y
        """
        initial_size = len(X)
        
        X_balanced, y_balanced = self.balancer.fit_resample(X, y)
        
        logger.info(f"Balanced dataset using {self.method}")
        logger.info(f"Before: {initial_size} samples")
        logger.info(f"After: {len(X_balanced)} samples")
        logger.info(f"New distribution: {pd.Series(y_balanced).value_counts().to_dict()}")
        
        return pd.DataFrame(X_balanced, columns=X.columns), pd.Series(y_balanced)