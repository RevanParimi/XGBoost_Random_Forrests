"""
End-to-end training pipeline
"""
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
from sklearn.model_selection import train_test_split

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.utils.config import Config
from src.utils.logger import setup_logger
from src.data.loader import DataLoader
from src.preprocessing.cleaner import DataCleaner
from src.preprocessing.scaler import FeatureScaler
from src.preprocessing.balancer import DataBalancer
from src.features.selection import FeatureSelector
from src.models.model_selector import ModelSelector
from src.evaluation.metrics import ModelEvaluator
from src.optimization.hyperparameter import HyperparameterOptimizer


class MLPipeline:
    """Complete ML training pipeline"""
    
    def __init__(self, config_path: str = "configs/pipeline_config.yaml"):
        """
        Initialize pipeline
        
        Args:
            config_path: Path to configuration file
        """
        self.config = Config(config_path)
        
        # Setup logging
        log_file = os.path.join(
            self.config.get('output.logs_path'),
            f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )
        self.logger = setup_logger('MLPipeline', log_file, self.config.get('logging.level'))
        
        self.logger.info("=" * 50)
        self.logger.info("ML Pipeline Initialized")
        self.logger.info("=" * 50)
        
        # Initialize components
        self.data_loader = DataLoader(self.config.get('data.raw_path'))
        self.cleaner = DataCleaner()
        self.scaler = None
        self.balancer = None
        self.feature_selector = None
        self.model_selector = None
        self.evaluator = None
        self.optimizer = None
        
        # Data placeholders
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.target_column = None
        self.problem_type = None
        
        # Results
        self.trained_models = {}
        self.results = {}
        self.best_model = None
    
    def load_data(self, filename: str, target_column: str):
        """
        Load dataset
        
        Args:
            filename: Data file name
            target_column: Name of target column
        """
        self.logger.info(f"Loading data from {filename}")
        df = self.data_loader.load_csv(filename)
        
        self.target_column = target_column
        
        # Get data info
        info = self.data_loader.get_data_info(df)
        self.logger.info(f"Dataset loaded: {info['n_rows']} rows, {info['n_columns']} columns")
        
        # Detect problem type
        if df[target_column].dtype in ['object', 'category'] or df[target_column].nunique() < 20:
            self.problem_type = 'classification'
        else:
            self.problem_type = 'regression'
        
        self.logger.info(f"Detected problem type: {self.problem_type}")
        
        return df
    
    def preprocess_data(self, df: pd.DataFrame):
        """
        Preprocess the dataset
        
        Args:
            df: Input DataFrame
        
        Returns:
            Preprocessed DataFrame
        """
        self.logger.info("Starting data preprocessing...")
        
        # Separate features and target
        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]
        
        # 1. Handle missing values
        if self.config.get('preprocessing.handle_nulls'):
            self.logger.info("Handling missing values...")
            X = self.cleaner.handle_missing_values(
                X,
                strategy=self.config.get('preprocessing.null_strategy'),
                threshold=0.5
            )
        
        # 2. Remove duplicates
        combined = pd.concat([X, y], axis=1)
        combined = self.cleaner.remove_duplicates(combined)
        X = combined.drop(columns=[self.target_column])
        y = combined[self.target_column]
        
        # 3. Encode categorical variables
        if self.config.get('preprocessing.encode_categorical'):
            self.logger.info("Encoding categorical variables...")
            X = self.cleaner.encode_categorical(
                X,
                method=self.config.get('preprocessing.encoding_method')
            )
        
        # 4. Handle outliers
        if self.config.get('preprocessing.handle_outliers'):
            self.logger.info("Handling outliers...")
            X = self.cleaner.handle_outliers(
                X,
                method=self.config.get('preprocessing.outlier_method'),
                threshold=self.config.get('preprocessing.outlier_threshold')
            )
        
        # 5. Scale features
        if self.config.get('preprocessing.scale_features'):
            self.logger.info("Scaling features...")
            self.scaler = FeatureScaler(method=self.config.get('preprocessing.scaling_method'))
            X = self.scaler.fit_transform(X)
        
        self.logger.info("Preprocessing completed")
        return X, y
    
    def split_data(self, X: pd.DataFrame, y: pd.Series):
        """
        Split data into train and test sets
        
        Args:
            X: Features
            y: Target
        """
        self.logger.info("Splitting data into train and test sets...")
        
        test_size = self.config.get('data.test_size')
        random_seed = self.config.get('project.random_seed')
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_seed,
            stratify=y if self.problem_type == 'classification' else None
        )
        
        self.logger.info(f"Train set: {len(self.X_train)} samples")
        self.logger.info(f"Test set: {len(self.X_test)} samples")
    
    def handle_imbalance(self):
        """Handle class imbalance for classification"""
        if self.problem_type == 'classification' and self.config.get('balancing.handle_imbalance'):
            self.logger.info("Checking class imbalance...")
            
            self.balancer = DataBalancer(
                method=self.config.get('balancing.method'),
                random_state=self.config.get('project.random_seed')
            )
            
            # Check imbalance
            stats = self.balancer.check_imbalance(self.y_train)
            
            if stats['is_imbalanced']:
                self.logger.info("Imbalance detected. Applying balancing...")
                self.X_train, self.y_train = self.balancer.balance(self.X_train, self.y_train)
    
    def select_features(self):
        """Perform feature selection"""
        if self.config.get('feature_engineering.feature_selection'):
            self.logger.info("Performing feature selection...")
            
            self.feature_selector = FeatureSelector(
                method=self.config.get('feature_engineering.selection_method'),
                k=self.config.get('feature_engineering.n_features'),
                problem_type=self.problem_type
            )
            
            self.X_train = self.feature_selector.fit_transform(self.X_train, self.y_train)
            self.X_test = self.feature_selector.transform(self.X_test)
            
            self.logger.info(f"Selected {len(self.feature_selector.selected_features)} features")
    
    def train_models(self):
        """Train all enabled models"""
        self.logger.info("=" * 50)
        self.logger.info("Starting model training...")
        self.logger.info("=" * 50)
        
        # Initialize model selector
        self.model_selector = ModelSelector(problem_type=self.problem_type)
        
        # Get recommended models
        recommended = self.model_selector.recommend_models(self.X_train, self.y_train)
        
        # Get model configurations
        model_configs = {
            'linear': self.config.get('models.linear_regression.params', {}),
            'random_forest': self.config.get('models.random_forest.params', {}),
            'xgboost': self.config.get('models.xgboost.params', {})
        }
        
        # Train each model
        for model_name in recommended:
            if not self.config.get(f'models.{model_name}.enabled', True):
                continue
            
            self.logger.info(f"\nTraining {model_name}...")
            
            model = self.model_selector.get_model(model_name, model_configs.get(model_name))
            model.fit(self.X_train, self.y_train)
            
            self.trained_models[model_name] = model
            
            self.logger.info(f"{model_name} training completed")
    
    def optimize_models(self):
        """Optimize hyperparameters for trained models"""
        if not self.config.get('optimization.use_grid_search'):
            self.logger.info("Hyperparameter optimization disabled")
            return
        
        self.logger.info("=" * 50)
        self.logger.info("Starting hyperparameter optimization...")
        self.logger.info("=" * 50)
        
        self.optimizer = HyperparameterOptimizer(
            problem_type=self.problem_type,
            cv_folds=self.config.get('optimization.cv_folds')
        )
        
        # Get parameter grids
        param_grids = {
            'linear': self.config.get('optimization.linear_regression_grid', {}),
            'random_forest': self.config.get('optimization.random_forest_grid', {}),
            'xgboost': self.config.get('optimization.xgboost_grid', {})
        }
        
        # Optimize each model
        for model_name, model in self.trained_models.items():
            param_grid = param_grids.get(model_name, {})
            
            if param_grid:
                self.logger.info(f"\nOptimizing {model_name}...")
                self.trained_models[model_name] = self.optimizer.optimize(
                    model,
                    self.X_train,
                    self.y_train,
                    param_grid
                )
    
    def evaluate_models(self):
        """Evaluate all trained models"""
        self.logger.info("=" * 50)
        self.logger.info("Evaluating models...")
        self.logger.info("=" * 50)
        
        self.evaluator = ModelEvaluator(problem_type=self.problem_type)
        
        for model_name, model in self.trained_models.items():
            self.logger.info(f"\nEvaluating {model_name}...")
            
            # Make predictions
            y_pred = model.predict(self.X_test)
            y_proba = None
            
            if self.problem_type == 'classification':
                try:
                    y_proba = model.predict_proba(self.X_test)
                except:
                    pass
            
            # Evaluate
            metrics = self.evaluator.evaluate(self.y_test, y_pred, y_proba)
            self.results[model_name] = metrics
        
        # Compare models
        comparison = self.evaluator.compare_models(self.results)
        
        # Get best model
        best_model_name = self.evaluator.get_best_model(self.results)
        self.best_model = self.trained_models[best_model_name]
        
        return comparison
    
    def save_models(self):
        """Save trained models"""
        models_path = self.config.get('output.models_path')
        os.makedirs(models_path, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        for model_name, model in self.trained_models.items():
            filepath = os.path.join(models_path, f"{model_name}_{timestamp}.pkl")
            model.save_model(filepath)
        
        # Save best model separately
        if self.best_model:
            best_path = os.path.join(models_path, f"best_model_{timestamp}.pkl")
            self.best_model.save_model(best_path)
            self.logger.info(f"Best model saved to {best_path}")
    
    def run(self, filename: str, target_column: str):
        """
        Run complete pipeline
        
        Args:
            filename: Data filename
            target_column: Target column name
        """
        try:
            # 1. Load data
            df = self.load_data(filename, target_column)
            
            # 2. Preprocess
            X, y = self.preprocess_data(df)
            
            # 3. Split data
            self.split_data(X, y)
            
            # 4. Handle imbalance
            self.handle_imbalance()
            
            # 5. Feature selection
            self.select_features()
            
            # 6. Train models
            self.train_models()
            
            # 7. Optimize hyperparameters
            self.optimize_models()
            
            # 8. Evaluate
            comparison = self.evaluate_models()
            
            # 9. Save models
            self.save_models()
            
            self.logger.info("=" * 50)
            self.logger.info("Pipeline completed successfully!")
            self.logger.info("=" * 50)
            
            return comparison
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {str(e)}", exc_info=True)
            raise


if __name__ == "__main__":
    # Example usage
    pipeline = MLPipeline()
    
    # Replace with your dataset
    results = pipeline.run(
        filename="your_dataset.csv",
        target_column="target"
    )
    
    print("\nModel Comparison:")
    print(results)