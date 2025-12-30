"""
Evaluation metrics for model performance
"""
import numpy as np
import pandas as pd
from typing import Dict, Any
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ModelEvaluator:
    """Evaluate model performance"""
    
    def __init__(self, problem_type: str = 'regression'):
        """
        Initialize evaluator
        
        Args:
            problem_type: 'regression' or 'classification'
        """
        self.problem_type = problem_type
    
    def evaluate_regression(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate regression metrics
        
        Args:
            y_true: True values
            y_pred: Predicted values
        
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': np.mean(np.abs((y_true - y_pred) / y_true)) * 100 if not np.any(y_true == 0) else np.nan
        }
        
        return metrics
    
    def evaluate_classification(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray,
        y_proba: np.ndarray = None
    ) -> Dict[str, Any]:
        """
        Calculate classification metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)
        
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }
        
        # Add ROC AUC if probabilities are provided
        if y_proba is not None:
            try:
                if y_proba.ndim == 2 and y_proba.shape[1] == 2:
                    # Binary classification
                    metrics['roc_auc'] = roc_auc_score(y_true, y_proba[:, 1])
                else:
                    # Multi-class
                    metrics['roc_auc'] = roc_auc_score(y_true, y_proba, multi_class='ovr', average='weighted')
            except Exception as e:
                logger.warning(f"Could not calculate ROC AUC: {e}")
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
        
        return metrics
    
    def evaluate(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray,
        y_proba: np.ndarray = None
    ) -> Dict[str, Any]:
        """
        Evaluate model based on problem type
        
        Args:
            y_true: True values/labels
            y_pred: Predicted values/labels
            y_proba: Predicted probabilities (for classification)
        
        Returns:
            Dictionary of metrics
        """
        if self.problem_type == 'regression':
            metrics = self.evaluate_regression(y_true, y_pred)
        else:
            metrics = self.evaluate_classification(y_true, y_pred, y_proba)
        
        # Log metrics
        self._log_metrics(metrics)
        
        return metrics
    
    def _log_metrics(self, metrics: Dict[str, Any]):
        """Log evaluation metrics"""
        logger.info(f"=== Model Evaluation ({self.problem_type}) ===")
        
        for key, value in metrics.items():
            if key == 'confusion_matrix':
                logger.info(f"\n{key}:\n{value}")
            elif isinstance(value, float):
                logger.info(f"{key}: {value:.4f}")
            else:
                logger.info(f"{key}: {value}")
    
    def compare_models(self, results: Dict[str, Dict]) -> pd.DataFrame:
        """
        Compare multiple models
        
        Args:
            results: Dictionary of model results
        
        Returns:
            DataFrame with model comparison
        """
        comparison = []
        
        for model_name, metrics in results.items():
            row = {'model': model_name}
            for metric, value in metrics.items():
                if isinstance(value, (int, float)):
                    row[metric] = value
            comparison.append(row)
        
        df = pd.DataFrame(comparison)
        
        if not df.empty:
            # Sort by primary metric
            if self.problem_type == 'regression':
                df = df.sort_values('rmse', ascending=True)
            else:
                df = df.sort_values('f1', ascending=False)
        
        logger.info(f"\n=== Model Comparison ===\n{df.to_string()}")
        
        return df
    
    def get_best_model(self, results: Dict[str, Dict]) -> str:
        """
        Get best performing model
        
        Args:
            results: Dictionary of model results
        
        Returns:
            Name of best model
        """
        comparison = self.compare_models(results)
        
        if comparison.empty:
            return None
        
        best_model = comparison.iloc[0]['model']
        logger.info(f"Best model: {best_model}")
        
        return best_model