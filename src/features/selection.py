"""
Feature selection module
"""
import pandas as pd
import numpy as np
from typing import List, Optional, Union
from sklearn.feature_selection import (
    SelectKBest, 
    f_classif, 
    f_regression,
    mutual_info_classif,
    mutual_info_regression
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class FeatureSelector:
    """Select most important features"""
    
    def __init__(
        self, 
        method: str = 'mutual_info',
        k: int = 20,
        problem_type: str = 'classification'
    ):
        """
        Initialize feature selector
        
        Args:
            method: Selection method ('mutual_info', 'f_test', 'correlation')
            k: Number of features to select
            problem_type: 'classification' or 'regression'
        """
        self.method = method
        self.k = k
        self.problem_type = problem_type
        self.selected_features = []
        self.feature_scores = {}
        self.selector = None
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'FeatureSelector':
        """
        Fit feature selector
        
        Args:
            X: Feature matrix
            y: Target variable
        
        Returns:
            Self
        """
        if self.method == 'correlation':
            self._select_by_correlation(X, y)
        else:
            self._select_by_statistical_test(X, y)
        
        logger.info(f"Selected {len(self.selected_features)} features using {self.method}")
        return self
    
    def _select_by_statistical_test(self, X: pd.DataFrame, y: pd.Series):
        """Select features using statistical tests"""
        if self.method == 'mutual_info':
            if self.problem_type == 'classification':
                score_func = mutual_info_classif
            else:
                score_func = mutual_info_regression
        elif self.method == 'f_test':
            if self.problem_type == 'classification':
                score_func = f_classif
            else:
                score_func = f_regression
        else:
            raise ValueError(f"Unknown method: {self.method}")
        
        # Select top k features
        k = min(self.k, X.shape[1])
        self.selector = SelectKBest(score_func=score_func, k=k)
        self.selector.fit(X, y)
        
        # Get feature scores
        scores = self.selector.scores_
        self.feature_scores = dict(zip(X.columns, scores))
        
        # Get selected features
        mask = self.selector.get_support()
        self.selected_features = X.columns[mask].tolist()
        
        # Log top features
        sorted_features = sorted(
            self.feature_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:10]
        logger.info(f"Top 10 features by {self.method}: {sorted_features}")
    
    def _select_by_correlation(self, X: pd.DataFrame, y: pd.Series):
        """Select features by correlation with target"""
        correlations = {}
        
        for col in X.columns:
            if X[col].dtype in [np.number]:
                corr = abs(X[col].corr(y))
                correlations[col] = corr
        
        # Sort by correlation and select top k
        sorted_features = sorted(
            correlations.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        k = min(self.k, len(sorted_features))
        self.selected_features = [f[0] for f in sorted_features[:k]]
        self.feature_scores = correlations
        
        logger.info(f"Top 10 features by correlation: {sorted_features[:10]}")
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform dataset to selected features
        
        Args:
            X: Feature matrix
        
        Returns:
            Transformed DataFrame with selected features
        """
        if not self.selected_features:
            logger.warning("No features selected. Returning original data.")
            return X
        
        return X[self.selected_features]
    
    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """
        Fit and transform in one step
        
        Args:
            X: Feature matrix
            y: Target variable
        
        Returns:
            Transformed DataFrame
        """
        self.fit(X, y)
        return self.transform(X)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance scores"""
        if not self.feature_scores:
            return pd.DataFrame()
        
        importance_df = pd.DataFrame(
            list(self.feature_scores.items()),
            columns=['feature', 'score']
        ).sort_values('score', ascending=False)
        
        return importance_df