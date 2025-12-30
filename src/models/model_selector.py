"""
Intelligent model selection based on data characteristics
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Any
from src.models.linear_model import LinearModel
from src.models.random_forest import RandomForestModel
from src.models.xgboost_model import XGBoostModel
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ModelSelector:
    """Select best model based on dataset characteristics"""
    
    def __init__(self, problem_type: str = 'regression'):
        """
        Initialize model selector
        
        Args:
            problem_type: 'regression' or 'classification'
        """
        self.problem_type = problem_type
        self.recommended_models = []
    
    def analyze_dataset(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Analyze dataset characteristics
        
        Args:
            X: Feature matrix
            y: Target variable
        
        Returns:
            Dictionary with dataset characteristics
        """
        n_samples, n_features = X.shape
        
        characteristics = {
            'n_samples': n_samples,
            'n_features': n_features,
            'feature_types': {
                'numeric': len(X.select_dtypes(include=[np.number]).columns),
                'categorical': len(X.select_dtypes(exclude=[np.number]).columns)
            },
            'problem_type': self.problem_type
        }
        
        # Check for class imbalance if classification
        if self.problem_type == 'classification':
            class_counts = y.value_counts()
            imbalance_ratio = class_counts.max() / class_counts.min()
            characteristics['class_imbalance'] = imbalance_ratio
            characteristics['n_classes'] = len(class_counts)
        
        # Check for missing values
        characteristics['missing_pct'] = (X.isnull().sum().sum() / (n_samples * n_features)) * 100
        
        logger.info(f"Dataset characteristics: {characteristics}")
        return characteristics
    
    def recommend_models(self, X: pd.DataFrame, y: pd.Series) -> List[str]:
        """
        Recommend models based on dataset characteristics
        
        Args:
            X: Feature matrix
            y: Target variable
        
        Returns:
            List of recommended model names
        """
        chars = self.analyze_dataset(X, y)
        recommended = []
        
        n_samples = chars['n_samples']
        n_features = chars['n_features']
        
        # Linear models - good for small datasets, interpretability
        if n_samples < 10000 and n_features < 50:
            recommended.append('linear')
            logger.info("Linear model recommended: Small dataset, good for baseline")
        
        # Random Forest - robust, handles non-linearity well
        if n_samples > 1000:
            recommended.append('random_forest')
            logger.info("Random Forest recommended: Medium to large dataset")
        
        # XGBoost - best for structured data, handles imbalance
        if n_samples > 1000:
            recommended.append('xgboost')
            logger.info("XGBoost recommended: Good for structured tabular data")
        
        # If classification with severe imbalance, prioritize tree-based
        if self.problem_type == 'classification' and chars.get('class_imbalance', 1) > 3:
            if 'xgboost' in recommended:
                recommended.remove('xgboost')
                recommended.insert(0, 'xgboost')
            logger.info("XGBoost prioritized due to class imbalance")
        
        # If no specific recommendation, use all
        if not recommended:
            recommended = ['linear', 'random_forest', 'xgboost']
        
        self.recommended_models = recommended
        logger.info(f"Recommended models: {recommended}")
        return recommended
    
    def get_model(self, model_name: str, params: Dict[str, Any] = None):
        """
        Get model instance by name
        
        Args:
            model_name: Name of the model
            params: Model parameters
        
        Returns:
            Model instance
        """
        if model_name == 'linear':
            return LinearModel(problem_type=self.problem_type, params=params)
        elif model_name == 'random_forest':
            return RandomForestModel(problem_type=self.problem_type, params=params)
        elif model_name == 'xgboost':
            return XGBoostModel(problem_type=self.problem_type, params=params)
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    def get_all_models(self, model_configs: Dict[str, Dict] = None) -> Dict[str, Any]:
        """
        Get all enabled models
        
        Args:
            model_configs: Configuration for each model
        
        Returns:
            Dictionary of model instances
        """
        models = {}
        model_configs = model_configs or {}
        
        for model_name in self.recommended_models:
            params = model_configs.get(model_name, {})
            models[model_name] = self.get_model(model_name, params)
        
        return models