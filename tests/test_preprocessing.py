"""
Tests for preprocessing module
"""
import pytest
import pandas as pd
import numpy as np
from src.preprocessing.cleaner import DataCleaner
from src.preprocessing.scaler import FeatureScaler
from src.preprocessing.balancer import DataBalancer


@pytest.fixture
def sample_data():
    """Create sample dataset for testing"""
    np.random.seed(42)
    data = {
        'numeric_1': np.random.randn(100),
        'numeric_2': np.random.randn(100) * 10,
        'numeric_3': [np.nan if i % 10 == 0 else np.random.randn() for i in range(100)],
        'category_1': np.random.choice(['A', 'B', 'C'], 100),
        'category_2': np.random.choice(['X', 'Y'], 100),
        'target': np.random.choice([0, 1], 100)
    }
    return pd.DataFrame(data)


class TestDataCleaner:
    """Test DataCleaner class"""
    
    def test_handle_missing_values_mean(self, sample_data):
        cleaner = DataCleaner()
        df = sample_data.drop(columns=['target'])
        result = cleaner.handle_missing_values(df, strategy='mean')
        
        assert result.isnull().sum().sum() == 0, "Should have no missing values"
        assert result.shape == df.shape, "Shape should be unchanged"
    
    def test_handle_missing_values_median(self, sample_data):
        cleaner = DataCleaner()
        df = sample_data.drop(columns=['target'])
        result = cleaner.handle_missing_values(df, strategy='median')
        
        assert result.isnull().sum().sum() == 0, "Should have no missing values"
    
    def test_remove_duplicates(self, sample_data):
        cleaner = DataCleaner()
        # Add duplicates
        df_with_dupes = pd.concat([sample_data, sample_data.iloc[:5]], ignore_index=True)
        result = cleaner.remove_duplicates(df_with_dupes)
        
        assert len(result) < len(df_with_dupes), "Should remove duplicates"
        assert len(result) == len(sample_data), "Should match original length"
    
    def test_encode_categorical_onehot(self, sample_data):
        cleaner = DataCleaner()
        df = sample_data.drop(columns=['target'])
        result = cleaner.encode_categorical(df, method='onehot')
        
        assert result.shape[1] > df.shape[1], "Should have more columns after one-hot"
        assert result.select_dtypes(include=['object']).shape[1] == 0, "No object columns"
    
    def test_encode_categorical_label(self, sample_data):
        cleaner = DataCleaner()
        df = sample_data.drop(columns=['target'])
        result = cleaner.encode_categorical(df, method='label')
        
        assert result.select_dtypes(include=['object']).shape[1] == 0, "No object columns"
    
    def test_handle_outliers_iqr(self, sample_data):
        cleaner = DataCleaner()
        df = sample_data.drop(columns=['target', 'category_1', 'category_2'])
        result = cleaner.handle_outliers(df, method='iqr', threshold=1.5)
        
        assert result.shape == df.shape, "Shape should be unchanged"
    
    def test_handle_outliers_zscore(self, sample_data):
        cleaner = DataCleaner()
        df = sample_data.drop(columns=['target', 'category_1', 'category_2'])
        result = cleaner.handle_outliers(df, method='zscore', threshold=3.0)
        
        assert result.shape == df.shape, "Shape should be unchanged"


class TestFeatureScaler:
    """Test FeatureScaler class"""
    
    def test_standard_scaler(self, sample_data):
        scaler = FeatureScaler(method='standard')
        df = sample_data[['numeric_1', 'numeric_2']].fillna(0)
        result = scaler.fit_transform(df)
        
        assert result.shape == df.shape, "Shape should be unchanged"
        assert abs(result['numeric_1'].mean()) < 1e-10, "Mean should be ~0"
        assert abs(result['numeric_1'].std() - 1.0) < 0.1, "Std should be ~1"
    
    def test_minmax_scaler(self, sample_data):
        scaler = FeatureScaler(method='minmax')
        df = sample_data[['numeric_1', 'numeric_2']].fillna(0)
        result = scaler.fit_transform(df)
        
        assert result.shape == df.shape, "Shape should be unchanged"
        assert result['numeric_1'].min() >= 0, "Min should be >= 0"
        assert result['numeric_1'].max() <= 1, "Max should be <= 1"
    
    def test_robust_scaler(self, sample_data):
        scaler = FeatureScaler(method='robust')
        df = sample_data[['numeric_1', 'numeric_2']].fillna(0)
        result = scaler.fit_transform(df)
        
        assert result.shape == df.shape, "Shape should be unchanged"
    
    def test_transform_without_fit(self, sample_data):
        scaler = FeatureScaler(method='standard')
        df = sample_data[['numeric_1', 'numeric_2']].fillna(0)
        
        # Should raise error if transform before fit
        with pytest.raises(Exception):
            scaler.transform(df)


class TestDataBalancer:
    """Test DataBalancer class"""
    
    def test_check_imbalance(self, sample_data):
        balancer = DataBalancer(method='smote')
        y = sample_data['target']
        
        stats = balancer.check_imbalance(y)
        
        assert 'class_distribution' in stats
        assert 'imbalance_ratio' in stats
        assert 'is_imbalanced' in stats
    
    def test_balance_smote(self, sample_data):
        balancer = DataBalancer(method='smote')
        X = sample_data[['numeric_1', 'numeric_2']].fillna(0)
        y = pd.Series([0]*80 + [1]*20)  # Imbalanced
        
        X_balanced, y_balanced = balancer.balance(X, y)
        
        assert len(X_balanced) > len(X), "Should have more samples"
        assert y_balanced.value_counts()[0] == y_balanced.value_counts()[1], "Should be balanced"
    
    def test_balance_oversample(self, sample_data):
        balancer = DataBalancer(method='oversample')
        X = sample_data[['numeric_1', 'numeric_2']].fillna(0)
        y = pd.Series([0]*80 + [1]*20)
        
        X_balanced, y_balanced = balancer.balance(X, y)
        
        assert len(X_balanced) > len(X), "Should have more samples"
    
    def test_balance_undersample(self, sample_data):
        balancer = DataBalancer(method='undersample')
        X = sample_data[['numeric_1', 'numeric_2']].fillna(0)
        y = pd.Series([0]*80 + [1]*20)
        
        X_balanced, y_balanced = balancer.balance(X, y)
        
        assert len(X_balanced) < len(X), "Should have fewer samples"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])