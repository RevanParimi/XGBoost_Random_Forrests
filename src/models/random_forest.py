"""
Random Forest model
"""
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from src.models.base_model import BaseModel


class RandomForestModel(BaseModel):
    """Random Forest Regressor or Classifier"""
    
    def build_model(self):
        """Build Random Forest model based on problem type"""
        default_params = {
            'n_estimators': 100,
            'max_depth': 10,
            'random_state': 42,
            'n_jobs': -1
        }
        default_params.update(self.params)
        
        if self.problem_type == 'regression':
            self.model = RandomForestRegressor(**default_params)
        else:
            self.model = RandomForestClassifier(**default_params)