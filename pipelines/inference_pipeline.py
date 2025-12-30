"""
Inference pipeline for making predictions with trained models
"""
import pandas as pd
import numpy as np
import os
import sys
import joblib
from typing import Union, Dict, Any, Optional

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.utils.config import Config
from src.utils.logger import setup_logger, get_logger
from src.data.loader import DataLoader
from src.preprocessing.cleaner import DataCleaner
from src.preprocessing.scaler import FeatureScaler


class InferencePipeline:
    """Pipeline for making predictions with trained models"""
    
    def __init__(
        self,
        model_path: str,
        config_path: str = "configs/pipeline_config.yaml"
    ):
        """
        Initialize inference pipeline
        
        Args:
            model_path: Path to trained model file
            config_path: Path to configuration file
        """
        self.config = Config(config_path)
        self.logger = setup_logger('InferencePipeline', level=self.config.get('logging.level'))
        
        self.logger.info("=" * 50)
        self.logger.info("Inference Pipeline Initialized")
        self.logger.info("=" * 50)
        
        # Load model
        self.model = self._load_model(model_path)
        self.model_path = model_path
        
        # Initialize components (will be loaded if available)
        self.scaler = None
        self.feature_columns = None
        
        self.logger.info(f"Model loaded from: {model_path}")
    
    def _load_model(self, model_path: str):
        """
        Load trained model
        
        Args:
            model_path: Path to model file
        
        Returns:
            Loaded model
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        model = joblib.load(model_path)
        self.logger.info(f"Loaded model: {type(model).__name__}")
        
        return model
    
    def load_preprocessing_artifacts(
        self,
        scaler_path: Optional[str] = None,
        feature_columns_path: Optional[str] = None
    ):
        """
        Load preprocessing artifacts (scaler, feature columns)
        
        Args:
            scaler_path: Path to saved scaler
            feature_columns_path: Path to saved feature columns list
        """
        if scaler_path and os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            self.logger.info(f"Loaded scaler from: {scaler_path}")
        
        if feature_columns_path and os.path.exists(feature_columns_path):
            self.feature_columns = joblib.load(feature_columns_path)
            self.logger.info(f"Loaded feature columns from: {feature_columns_path}")
    
    def preprocess_input(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess input data for prediction
        
        Args:
            df: Input DataFrame
        
        Returns:
            Preprocessed DataFrame
        """
        self.logger.info("Preprocessing input data...")
        
        df = df.copy()
        
        # Initialize cleaner
        cleaner = DataCleaner()
        
        # 1. Handle missing values
        if self.config.get('preprocessing.handle_nulls'):
            df = cleaner.handle_missing_values(
                df,
                strategy=self.config.get('preprocessing.null_strategy'),
                threshold=0.5
            )
        
        # 2. Encode categorical variables
        if self.config.get('preprocessing.encode_categorical'):
            df = cleaner.encode_categorical(
                df,
                method=self.config.get('preprocessing.encoding_method')
            )
        
        # 3. Handle outliers (cap, don't remove)
        if self.config.get('preprocessing.handle_outliers'):
            df = cleaner.handle_outliers(
                df,
                method=self.config.get('preprocessing.outlier_method'),
                threshold=self.config.get('preprocessing.outlier_threshold')
            )
        
        # 4. Scale features if scaler is available
        if self.scaler is not None:
            df = self.scaler.transform(df)
        
        # 5. Align with training features if available
        if self.feature_columns is not None:
            # Add missing columns with zeros
            missing_cols = set(self.feature_columns) - set(df.columns)
            for col in missing_cols:
                df[col] = 0
            
            # Remove extra columns
            df = df[self.feature_columns]
        
        self.logger.info("Preprocessing completed")
        return df
    
    def predict(
        self,
        data: Union[pd.DataFrame, str],
        return_proba: bool = False
    ) -> np.ndarray:
        """
        Make predictions on new data
        
        Args:
            data: DataFrame or path to CSV file
            return_proba: Return probabilities (classification only)
        
        Returns:
            Predictions array
        """
        self.logger.info("Making predictions...")
        
        # Load data if path provided
        if isinstance(data, str):
            loader = DataLoader(os.path.dirname(data))
            df = loader.load_csv(os.path.basename(data))
        else:
            df = data.copy()
        
        # Preprocess
        df_processed = self.preprocess_input(df)
        
        # Make predictions
        if return_proba and hasattr(self.model, 'predict_proba'):
            predictions = self.model.predict_proba(df_processed)
            self.logger.info(f"Generated probability predictions: {predictions.shape}")
        else:
            predictions = self.model.predict(df_processed)
            self.logger.info(f"Generated predictions: {len(predictions)}")
        
        return predictions
    
    def predict_single(
        self,
        input_dict: Dict[str, Any],
        return_proba: bool = False
    ) -> Union[float, np.ndarray]:
        """
        Make prediction for a single instance
        
        Args:
            input_dict: Dictionary with feature values
            return_proba: Return probabilities (classification only)
        
        Returns:
            Single prediction
        """
        # Convert to DataFrame
        df = pd.DataFrame([input_dict])
        
        # Make prediction
        prediction = self.predict(df, return_proba=return_proba)
        
        return prediction[0]
    
    def batch_predict(
        self,
        input_file: str,
        output_file: str,
        return_proba: bool = False
    ):
        """
        Make predictions for a batch of data and save to file
        
        Args:
            input_file: Path to input CSV file
            output_file: Path to save predictions
            return_proba: Return probabilities (classification only)
        """
        self.logger.info(f"Batch prediction: {input_file} -> {output_file}")
        
        # Load data
        loader = DataLoader(os.path.dirname(input_file))
        df = loader.load_csv(os.path.basename(input_file))
        
        # Make predictions
        predictions = self.predict(df, return_proba=return_proba)
        
        # Add predictions to DataFrame
        if return_proba and predictions.ndim == 2:
            # Multiple probability columns
            for i in range(predictions.shape[1]):
                df[f'prediction_proba_class_{i}'] = predictions[:, i]
        else:
            df['prediction'] = predictions
        
        # Save results
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        df.to_csv(output_file, index=False)
        
        self.logger.info(f"Predictions saved to: {output_file}")
    
    def explain_prediction(
        self,
        input_dict: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Explain a single prediction (basic version)
        
        Args:
            input_dict: Dictionary with feature values
        
        Returns:
            Dictionary with prediction and explanation
        """
        # Make prediction
        prediction = self.predict_single(input_dict)
        
        result = {
            'prediction': prediction,
            'input_features': input_dict
        }
        
        # Add feature importance if available
        if hasattr(self.model, 'feature_importances_'):
            df = pd.DataFrame([input_dict])
            df_processed = self.preprocess_input(df)
            
            importance = pd.DataFrame({
                'feature': df_processed.columns,
                'importance': self.model.feature_importances_,
                'value': df_processed.iloc[0].values
            }).sort_values('importance', ascending=False)
            
            result['feature_importance'] = importance.head(10).to_dict('records')
        
        return result


def main():
    """Example usage of inference pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description='ML Inference Pipeline')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--input', type=str, required=True, help='Path to input CSV')
    parser.add_argument('--output', type=str, required=True, help='Path to save predictions')
    parser.add_argument('--proba', action='store_true', help='Return probabilities')
    parser.add_argument('--scaler', type=str, help='Path to scaler file')
    parser.add_argument('--features', type=str, help='Path to feature columns file')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = InferencePipeline(
        model_path=args.model
    )
    
    # Load preprocessing artifacts if provided
    if args.scaler or args.features:
        pipeline.load_preprocessing_artifacts(
            scaler_path=args.scaler,
            feature_columns_path=args.features
        )
    
    # Batch predict
    pipeline.batch_predict(
        input_file=args.input,
        output_file=args.output,
        return_proba=args.proba
    )
    
    print(f"✓ Predictions saved to: {args.output}")


if __name__ == "__main__":
    main()