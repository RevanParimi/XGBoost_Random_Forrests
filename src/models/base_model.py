"""
Base model class for all ML models
"""
from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
import joblib
from src.utils.logger import get_logger

logger = get_logger(__name__)


class BaseModel(ABC):
    """Abstract base class for all models"""
    
    def __init__(self, problem_type: str = 'regression', params: dict = None):
        """
        Initialize base model
        
        Args:
            problem_type: 'regression' or 'classification'
            params: Model parameters
        """
        self.problem_type = problem_type
        self.params = params or {}
        self.model = None
        self.model_name = self.__class__.__name__.replace('Model', '').lower()
    
    @abstractmethod
    def build_model(self):
        """Build the model with parameters"""
        pass
    
    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Train the model"""
        if self.model is None:
            self.build_model()
        
        logger.info(f"Training {self.model_name}...")
        self.model.fit(X, y)
        logger.info(f"{self.model_name} training completed")
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions"""
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probabilities (classification only)"""
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        raise NotImplementedError("Model doesn't support probability predictions")
    
    def save_model(self, filepath: str):
        """Save model to file"""
        joblib.dump(self.model, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load model from file"""
        self.model = joblib.load(filepath)
        logger.info(f"Model loaded from {filepath}")
    
    def set_params(self, **params):
        """Update model parameters"""
        self.params.update(params)
        self.model.set_params(**params)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance if available"""
        if hasattr(self.model, 'feature_importances_'):
            importance = pd.DataFrame({
                'feature': range(len(self.model.feature_importances_)),
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            return importance
        return None