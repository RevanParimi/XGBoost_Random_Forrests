"""
Linear Regression / Logistic Regression model
"""
from sklearn.linear_model import LinearRegression, LogisticRegression
from src.models.base_model import BaseModel


class LinearModel(BaseModel):
    """Linear Regression or Logistic Regression"""
    
    def build_model(self):
        """Build linear model based on problem type"""
        if self.problem_type == 'regression':
            self.model = LinearRegression(**self.params)
        else:
            self.model = LogisticRegression(
                max_iter=1000,
                random_state=42,
                **self.params
            )