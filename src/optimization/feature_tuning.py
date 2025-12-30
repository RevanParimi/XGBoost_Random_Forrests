"""
Model evaluation validation and cross-validation strategies
"""
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from sklearn.model_selection import (
    KFold, 
    StratifiedKFold, 
    cross_val_score,
    cross_validate
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class CrossValidator:
    """Cross-validation strategies for model evaluation"""
    
    def __init__(
        self, 
        problem_type: str = 'regression',
        n_splits: int = 5,
        random_state: int = 42
    ):
        """
        Initialize cross-validator
        
        Args:
            problem_type: 'regression' or 'classification'
            n_splits: Number of folds
            random_state: Random seed
        """
        self.problem_type = problem_type
        self.n_splits = n_splits
        self.random_state = random_state
        
        # Select appropriate CV strategy
        if problem_type == 'classification':
            self.cv = StratifiedKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=random_state
            )
        else:
            self.cv = KFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=random_state
            )
    
    def cross_validate_model(
        self,
        model,
        X: pd.DataFrame,
        y: pd.Series,
        scoring: str = None
    ) -> Dict[str, Any]:
        """
        Perform cross-validation on a model
        
        Args:
            model: Model to validate
            X: Features
            y: Target
            scoring: Scoring metric (optional)
        
        Returns:
            Dictionary with CV results
        """
        # Determine scoring if not provided
        if scoring is None:
            if self.problem_type == 'regression':
                scoring = 'neg_root_mean_squared_error'
            else:
                scoring = 'f1_weighted'
        
        logger.info(f"Running {self.n_splits}-fold cross-validation...")
        
        # Run cross-validation
        cv_results = cross_validate(
            model.model if hasattr(model, 'model') else model,
            X,
            y,
            cv=self.cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1
        )
        
        # Process results
        test_scores = cv_results['test_score']
        train_scores = cv_results['train_score']
        
        # Convert negative scores to positive (for RMSE)
        if scoring.startswith('neg_'):
            test_scores = -test_scores
            train_scores = -train_scores
        
        results = {
            'test_scores': test_scores,
            'train_scores': train_scores,
            'test_mean': test_scores.mean(),
            'test_std': test_scores.std(),
            'train_mean': train_scores.mean(),
            'train_std': train_scores.std(),
            'fit_time': cv_results['fit_time'].mean(),
            'score_time': cv_results['score_time'].mean()
        }
        
        # Check for overfitting
        score_diff = train_scores.mean() - test_scores.mean()
        if self.problem_type == 'regression':
            # For regression (lower is better)
            if score_diff < -0.1:  # Train score much lower than test
                results['overfitting'] = True
                logger.warning("Possible overfitting detected")
            else:
                results['overfitting'] = False
        else:
            # For classification (higher is better)
            if score_diff > 0.1:  # Train score much higher than test
                results['overfitting'] = True
                logger.warning("Possible overfitting detected")
            else:
                results['overfitting'] = False
        
        logger.info(f"CV Results - Test: {results['test_mean']:.4f} (+/- {results['test_std']:.4f})")
        logger.info(f"CV Results - Train: {results['train_mean']:.4f} (+/- {results['train_std']:.4f})")
        
        return results
    
    def validate_multiple_models(
        self,
        models: Dict[str, Any],
        X: pd.DataFrame,
        y: pd.Series,
        scoring: str = None
    ) -> pd.DataFrame:
        """
        Cross-validate multiple models and compare
        
        Args:
            models: Dictionary of models {name: model}
            X: Features
            y: Target
            scoring: Scoring metric
        
        Returns:
            DataFrame with comparison results
        """
        results = []
        
        for model_name, model in models.items():
            logger.info(f"\nValidating {model_name}...")
            
            cv_results = self.cross_validate_model(model, X, y, scoring)
            
            row = {
                'model': model_name,
                'test_mean': cv_results['test_mean'],
                'test_std': cv_results['test_std'],
                'train_mean': cv_results['train_mean'],
                'train_std': cv_results['train_std'],
                'overfitting': cv_results['overfitting'],
                'fit_time': cv_results['fit_time']
            }
            results.append(row)
        
        comparison_df = pd.DataFrame(results)
        
        # Sort by test performance
        if self.problem_type == 'regression':
            comparison_df = comparison_df.sort_values('test_mean', ascending=True)
        else:
            comparison_df = comparison_df.sort_values('test_mean', ascending=False)
        
        logger.info(f"\n=== Cross-Validation Comparison ===\n{comparison_df.to_string()}")
        
        return comparison_df


class PredictionValidator:
    """Validate predictions and check for issues"""
    
    def __init__(self, problem_type: str = 'regression'):
        """
        Initialize prediction validator
        
        Args:
            problem_type: 'regression' or 'classification'
        """
        self.problem_type = problem_type
    
    def validate_predictions(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, Any]:
        """
        Validate predictions for issues
        
        Args:
            y_true: True values
            y_pred: Predicted values
        
        Returns:
            Dictionary with validation results
        """
        results = {
            'is_valid': True,
            'warnings': [],
            'stats': {}
        }
        
        # Check shapes match
        if len(y_true) != len(y_pred):
            results['is_valid'] = False
            results['warnings'].append("Prediction and true value lengths don't match")
            return results
        
        # Check for NaN predictions
        nan_count = np.isnan(y_pred).sum()
        if nan_count > 0:
            results['warnings'].append(f"{nan_count} NaN predictions")
            results['stats']['nan_predictions'] = nan_count
        
        if self.problem_type == 'regression':
            # Check for infinite predictions
            inf_count = np.isinf(y_pred).sum()
            if inf_count > 0:
                results['warnings'].append(f"{inf_count} infinite predictions")
                results['stats']['inf_predictions'] = inf_count
            
            # Check prediction range
            results['stats']['pred_min'] = np.nanmin(y_pred)
            results['stats']['pred_max'] = np.nanmax(y_pred)
            results['stats']['pred_mean'] = np.nanmean(y_pred)
            results['stats']['true_min'] = np.nanmin(y_true)
            results['stats']['true_max'] = np.nanmax(y_true)
            results['stats']['true_mean'] = np.nanmean(y_true)
            
            # Check if predictions are in reasonable range
            true_range = results['stats']['true_max'] - results['stats']['true_min']
            pred_range = results['stats']['pred_max'] - results['stats']['pred_min']
            
            if pred_range > true_range * 2:
                results['warnings'].append("Predictions have much wider range than true values")
            
        else:  # classification
            # Check for valid class labels
            unique_pred = np.unique(y_pred)
            unique_true = np.unique(y_true)
            
            results['stats']['predicted_classes'] = unique_pred.tolist()
            results['stats']['true_classes'] = unique_true.tolist()
            
            # Check if predicted classes exist in true classes
            invalid_classes = set(unique_pred) - set(unique_true)
            if invalid_classes:
                results['warnings'].append(f"Predictions contain unseen classes: {invalid_classes}")
            
            # Check class distribution
            pred_dist = pd.Series(y_pred).value_counts(normalize=True)
            true_dist = pd.Series(y_true).value_counts(normalize=True)
            
            results['stats']['pred_distribution'] = pred_dist.to_dict()
            results['stats']['true_distribution'] = true_dist.to_dict()
        
        if results['warnings']:
            for warning in results['warnings']:
                logger.warning(warning)
        
        return results