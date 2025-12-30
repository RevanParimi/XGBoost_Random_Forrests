"""
Hyperparameter optimization using GridSearch
"""
import pandas as pd
import numpy as np
from typing import Dict, Any
from sklearn.model_selection import GridSearchCV, cross_val_score
from src.utils.logger import get_logger

logger = get_logger(__name__)


class HyperparameterOptimizer:
    """Optimize model hyperparameters"""
    
    def __init__(
        self, 
        problem_type: str = 'regression',
        cv_folds: int = 5,
        n_jobs: int = -1
    ):
        """
        Initialize optimizer
        
        Args:
            problem_type: 'regression' or 'classification'
            cv_folds: Number of cross-validation folds
            n_jobs: Number of parallel jobs
        """
        self.problem_type = problem_type
        self.cv_folds = cv_folds
        self.n_jobs = n_jobs
        self.best_params = {}
        self.best_score = None
    
    def get_scoring_metric(self) -> str:
        """Get appropriate scoring metric for problem type"""
        if self.problem_type == 'regression':
            return 'neg_root_mean_squared_error'
        else:
            return 'f1_weighted'
    
    def optimize(
        self, 
        model,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        param_grid: Dict[str, Any]
    ):
        """
        Perform grid search optimization
        
        Args:
            model: Model instance to optimize
            X_train: Training features
            y_train: Training target
            param_grid: Parameter grid for search
        
        Returns:
            Optimized model
        """
        if not param_grid:
            logger.info("No parameter grid provided. Skipping optimization.")
            return model
        
        logger.info(f"Starting GridSearch with {len(param_grid)} parameters")
        logger.info(f"Parameter grid: {param_grid}")
        
        scoring = self.get_scoring_metric()
        
        grid_search = GridSearchCV(
            estimator=model.model,
            param_grid=param_grid,
            cv=self.cv_folds,
            scoring=scoring,
            n_jobs=self.n_jobs,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        self.best_params = grid_search.best_params_
        self.best_score = grid_search.best_score_
        
        logger.info(f"Best parameters: {self.best_params}")
        logger.info(f"Best CV score: {self.best_score:.4f}")
        
        # Update model with best parameters
        model.set_params(**self.best_params)
        model.fit(X_train, y_train)
        
        return model
    
    def cross_validate(
        self, 
        model,
        X: pd.DataFrame,
        y: pd.Series
    ) -> Dict[str, float]:
        """
        Perform cross-validation
        
        Args:
            model: Model to validate
            X: Features
            y: Target
        
        Returns:
            Cross-validation scores
        """
        scoring = self.get_scoring_metric()
        
        scores = cross_val_score(
            model.model,
            X,
            y,
            cv=self.cv_folds,
            scoring=scoring,
            n_jobs=self.n_jobs
        )
        
        # Convert negative scores to positive (for RMSE)
        if scoring.startswith('neg_'):
            scores = -scores
        
        cv_results = {
            'mean_score': scores.mean(),
            'std_score': scores.std(),
            'scores': scores
        }
        
        logger.info(f"Cross-validation scores: {scores}")
        logger.info(f"Mean: {cv_results['mean_score']:.4f} (+/- {cv_results['std_score']:.4f})")
        
        return cv_results