"""
Tests for models module
"""
import pytest
import pandas as pd
import numpy as np
from src.models.linear_model import LinearModel
from src.models.random_forest import RandomForestModel
from src.models.xgboost_model import XGBoostModel
from src.models.model_selector import ModelSelector


@pytest.fixture
def regression_data():
    """Create regression dataset"""
    np.random.seed(42)
    X = pd.DataFrame({
        'feature_1': np.random.randn(100),
        'feature_2': np.random.randn(100),
        'feature_3': np.random.randn(100)
    })
    y = pd.Series(2 * X['feature_1'] + 3 * X['feature_2'] + np.random.randn(100) * 0.1)
    return X, y


@pytest.fixture
def classification_data():
    """Create classification dataset"""
    np.random.seed(42)
    X = pd.DataFrame({
        'feature_1': np.random.randn(100),
        'feature_2': np.random.randn(100),
        'feature_3': np.random.randn(100)
    })
    y = pd.Series((X['feature_1'] + X['feature_2'] > 0).astype(int))
    return X, y


class TestLinearModel:
    """Test LinearModel class"""
    
    def test_regression_fit_predict(self, regression_data):
        X, y = regression_data
        model = LinearModel(problem_type='regression')
        
        model.fit(X, y)
        predictions = model.predict(X)
        
        assert len(predictions) == len(y), "Predictions length should match"
        assert isinstance(predictions, np.ndarray), "Should return numpy array"
    
    def test_classification_fit_predict(self, classification_data):
        X, y = classification_data
        model = LinearModel(problem_type='classification')
        
        model.fit(X, y)
        predictions = model.predict(X)
        
        assert len(predictions) == len(y), "Predictions length should match"
        assert set(predictions).issubset({0, 1}), "Should predict 0 or 1"
    
    def test_classification_predict_proba(self, classification_data):
        X, y = classification_data
        model = LinearModel(problem_type='classification')
        
        model.fit(X, y)
        probas = model.predict_proba(X)
        
        assert probas.shape[0] == len(y), "Probabilities length should match"
        assert probas.shape[1] == 2, "Should have 2 probability columns"
        assert np.allclose(probas.sum(axis=1), 1.0), "Probabilities should sum to 1"


class TestRandomForestModel:
    """Test RandomForestModel class"""
    
    def test_regression_fit_predict(self, regression_data):
        X, y = regression_data
        model = RandomForestModel(problem_type='regression')
        
        model.fit(X, y)
        predictions = model.predict(X)
        
        assert len(predictions) == len(y), "Predictions length should match"
    
    def test_classification_fit_predict(self, classification_data):
        X, y = classification_data
        model = RandomForestModel(problem_type='classification')
        
        model.fit(X, y)
        predictions = model.predict(X)
        
        assert len(predictions) == len(y), "Predictions length should match"
    
    def test_feature_importance(self, regression_data):
        X, y = regression_data
        model = RandomForestModel(problem_type='regression')
        
        model.fit(X, y)
        importance = model.get_feature_importance()
        
        assert importance is not None, "Should return feature importance"
        assert len(importance) == X.shape[1], "Should have importance for all features"


class TestXGBoostModel:
    """Test XGBoostModel class"""
    
    def test_regression_fit_predict(self, regression_data):
        X, y = regression_data
        model = XGBoostModel(problem_type='regression')
        
        model.fit(X, y)
        predictions = model.predict(X)
        
        assert len(predictions) == len(y), "Predictions length should match"
    
    def test_classification_fit_predict(self, classification_data):
        X, y = classification_data
        model = XGBoostModel(problem_type='classification')
        
        model.fit(X, y)
        predictions = model.predict(X)
        
        assert len(predictions) == len(y), "Predictions length should match"
    
    def test_set_params(self, regression_data):
        X, y = regression_data
        model = XGBoostModel(problem_type='regression')
        
        model.fit(X, y)
        model.set_params(max_depth=10, learning_rate=0.05)
        
        assert model.model.max_depth == 10, "Params should be updated"


class TestModelSelector:
    """Test ModelSelector class"""
    
    def test_recommend_models_small_dataset(self, regression_data):
        X, y = regression_data
        selector = ModelSelector(problem_type='regression')
        
        recommended = selector.recommend_models(X, y)
        
        assert isinstance(recommended, list), "Should return list"
        assert len(recommended) > 0, "Should recommend at least one model"
        assert 'linear' in recommended, "Should recommend linear for small dataset"
    
    def test_recommend_models_classification(self, classification_data):
        X, y = classification_data
        selector = ModelSelector(problem_type='classification')
        
        recommended = selector.recommend_models(X, y)
        
        assert isinstance(recommended, list), "Should return list"
        assert len(recommended) > 0, "Should recommend at least one model"
    
    def test_get_model(self):
        selector = ModelSelector(problem_type='regression')
        
        linear = selector.get_model('linear')
        rf = selector.get_model('random_forest')
        xgb = selector.get_model('xgboost')
        
        assert isinstance(linear, LinearModel), "Should return LinearModel"
        assert isinstance(rf, RandomForestModel), "Should return RandomForestModel"
        assert isinstance(xgb, XGBoostModel), "Should return XGBoostModel"
    
    def test_get_all_models(self, regression_data):
        X, y = regression_data
        selector = ModelSelector(problem_type='regression')
        selector.recommend_models(X, y)
        
        models = selector.get_all_models()
        
        assert isinstance(models, dict), "Should return dictionary"
        assert len(models) > 0, "Should have at least one model"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])