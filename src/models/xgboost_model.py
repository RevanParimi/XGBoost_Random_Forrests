"""
XGBoost model
"""
import xgboost as xgb
from src.models.base_model import BaseModel


class XGBoostModel(BaseModel):
    """XGBoost Regressor or Classifier"""
    
    def build_model(self):
        """Build XGBoost model based on problem type"""
        default_params = {
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'random_state': 42,
            'n_jobs': -1
        }
        default_params.update(self.params)
        
        if self.problem_type == 'regression':
            self.model = xgb.XGBRegressor(**default_params)
        else:
            self.model = xgb.XGBClassifier(**default_params)