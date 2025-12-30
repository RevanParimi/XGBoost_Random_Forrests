"""
Data validation module
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataValidator:
    """Validate dataset quality and characteristics"""
    
    def __init__(self):
        self.validation_results = {}
    
    def validate_dataframe(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform comprehensive data validation
        
        Args:
            df: DataFrame to validate
        
        Returns:
            Dictionary with validation results
        """
        results = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'stats': {}
        }
        
        # Check if empty
        if df.empty:
            results['is_valid'] = False
            results['errors'].append("DataFrame is empty")
            return results
        
        # Basic stats
        results['stats']['n_rows'] = len(df)
        results['stats']['n_columns'] = len(df.columns)
        results['stats']['memory_mb'] = df.memory_usage(deep=True).sum() / (1024**2)
        
        # Check for duplicate columns
        if df.columns.duplicated().any():
            duplicate_cols = df.columns[df.columns.duplicated()].tolist()
            results['errors'].append(f"Duplicate column names: {duplicate_cols}")
            results['is_valid'] = False
        
        # Check missing values
        missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
        cols_with_missing = missing_pct[missing_pct > 0]
        
        if len(cols_with_missing) > 0:
            results['warnings'].append(f"{len(cols_with_missing)} columns have missing values")
            results['stats']['missing_columns'] = cols_with_missing.to_dict()
            
            # Critical if >50% missing in any column
            critical_missing = missing_pct[missing_pct > 50]
            if len(critical_missing) > 0:
                results['warnings'].append(f"Columns with >50% missing: {critical_missing.index.tolist()}")
        
        # Check data types
        results['stats']['dtypes'] = df.dtypes.value_counts().to_dict()
        
        # Check for constant columns (no variance)
        constant_cols = []
        for col in df.columns:
            if df[col].nunique() == 1:
                constant_cols.append(col)
        
        if constant_cols:
            results['warnings'].append(f"Constant columns (no variance): {constant_cols}")
        
        # Check for high cardinality
        high_cardinality_cols = []
        for col in df.select_dtypes(include=['object', 'category']).columns:
            if df[col].nunique() > 50:
                high_cardinality_cols.append((col, df[col].nunique()))
        
        if high_cardinality_cols:
            results['warnings'].append(f"High cardinality columns: {high_cardinality_cols}")
        
        # Log results
        logger.info(f"Data validation completed: {results['stats']}")
        if results['errors']:
            logger.error(f"Validation errors: {results['errors']}")
        if results['warnings']:
            logger.warning(f"Validation warnings: {results['warnings']}")
        
        self.validation_results = results
        return results
    
    def validate_target(self, y: pd.Series, problem_type: str = None) -> Dict[str, Any]:
        """
        Validate target variable
        
        Args:
            y: Target series
            problem_type: 'classification' or 'regression' (optional)
        
        Returns:
            Dictionary with validation results
        """
        results = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'stats': {}
        }
        
        # Check if empty or all null
        if y.isnull().all():
            results['is_valid'] = False
            results['errors'].append("Target variable is all null")
            return results
        
        # Missing values
        missing_pct = (y.isnull().sum() / len(y)) * 100
        if missing_pct > 0:
            results['warnings'].append(f"Target has {missing_pct:.2f}% missing values")
        
        # Determine problem type if not provided
        if problem_type is None:
            if y.dtype in ['object', 'category'] or y.nunique() < 20:
                problem_type = 'classification'
            else:
                problem_type = 'regression'
        
        results['stats']['problem_type'] = problem_type
        results['stats']['dtype'] = str(y.dtype)
        results['stats']['n_unique'] = y.nunique()
        
        if problem_type == 'classification':
            # Check class balance
            class_counts = y.value_counts()
            results['stats']['class_distribution'] = class_counts.to_dict()
            
            # Check for severe imbalance
            if len(class_counts) > 1:
                imbalance_ratio = class_counts.max() / class_counts.min()
                results['stats']['imbalance_ratio'] = imbalance_ratio
                
                if imbalance_ratio > 10:
                    results['warnings'].append(f"Severe class imbalance: {imbalance_ratio:.2f}")
                elif imbalance_ratio > 3:
                    results['warnings'].append(f"Class imbalance detected: {imbalance_ratio:.2f}")
            
            # Check for too many classes
            if y.nunique() > 50:
                results['warnings'].append(f"Very high number of classes: {y.nunique()}")
        
        else:  # regression
            results['stats']['mean'] = y.mean()
            results['stats']['std'] = y.std()
            results['stats']['min'] = y.min()
            results['stats']['max'] = y.max()
            
            # Check for constant target
            if y.nunique() == 1:
                results['is_valid'] = False
                results['errors'].append("Target variable is constant (no variance)")
        
        logger.info(f"Target validation completed: {results['stats']}")
        if results['errors']:
            logger.error(f"Target validation errors: {results['errors']}")
        if results['warnings']:
            logger.warning(f"Target validation warnings: {results['warnings']}")
        
        return results
    
    def validate_train_test_split(
        self, 
        X_train: pd.DataFrame, 
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series
    ) -> Dict[str, Any]:
        """
        Validate train/test split
        
        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training target
            y_test: Test target
        
        Returns:
            Dictionary with validation results
        """
        results = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'stats': {}
        }
        
        # Check split sizes
        train_size = len(X_train)
        test_size = len(X_test)
        total_size = train_size + test_size
        
        results['stats']['train_size'] = train_size
        results['stats']['test_size'] = test_size
        results['stats']['test_ratio'] = test_size / total_size
        
        # Warn if split is unusual
        test_ratio = test_size / total_size
        if test_ratio < 0.1:
            results['warnings'].append(f"Very small test set: {test_ratio*100:.1f}%")
        elif test_ratio > 0.4:
            results['warnings'].append(f"Large test set: {test_ratio*100:.1f}%")
        
        # Check feature alignment
        if not X_train.columns.equals(X_test.columns):
            results['errors'].append("Train and test features don't match")
            results['is_valid'] = False
        
        # Check for data leakage (duplicate rows)
        train_index_set = set(X_train.index)
        test_index_set = set(X_test.index)
        overlap = train_index_set.intersection(test_index_set)
        
        if overlap:
            results['errors'].append(f"Data leakage detected: {len(overlap)} overlapping indices")
            results['is_valid'] = False
        
        logger.info(f"Split validation completed: {results['stats']}")
        if results['errors']:
            logger.error(f"Split validation errors: {results['errors']}")
        if results['warnings']:
            logger.warning(f"Split validation warnings: {results['warnings']}")
        
        return results