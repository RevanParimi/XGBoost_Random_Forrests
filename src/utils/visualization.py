"""
Visualization utilities for ML pipeline
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List, Dict, Any
import os
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


class MLVisualizer:
    """Visualization for ML pipeline results"""
    
    def __init__(self, output_dir: str = 'outputs/plots'):
        """
        Initialize visualizer
        
        Args:
            output_dir: Directory to save plots
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_feature_importance(
        self,
        importance_df: pd.DataFrame,
        top_n: int = 20,
        title: str = "Feature Importance",
        save_path: Optional[str] = None
    ):
        """
        Plot feature importance
        
        Args:
            importance_df: DataFrame with 'feature' and 'importance' columns
            top_n: Number of top features to show
            title: Plot title
            save_path: Path to save plot (optional)
        """
        plt.figure(figsize=(10, 8))
        
        # Get top N features
        top_features = importance_df.head(top_n)
        
        # Create barplot
        sns.barplot(
            data=top_features,
            x='importance',
            y='feature',
            palette='viridis'
        )
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Importance', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_model_comparison(
        self,
        results_df: pd.DataFrame,
        metric_col: str,
        title: str = "Model Comparison",
        save_path: Optional[str] = None
    ):
        """
        Plot model comparison
        
        Args:
            results_df: DataFrame with model results
            metric_col: Column name of metric to compare
            title: Plot title
            save_path: Path to save plot
        """
        plt.figure(figsize=(10, 6))
        
        # Create barplot
        sns.barplot(
            data=results_df,
            x='model',
            y=metric_col,
            palette='Set2'
        )
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Model', fontsize=12)
        plt.ylabel(metric_col.upper(), fontsize=12)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_confusion_matrix(
        self,
        confusion_matrix: np.ndarray,
        class_names: Optional[List[str]] = None,
        title: str = "Confusion Matrix",
        save_path: Optional[str] = None
    ):
        """
        Plot confusion matrix
        
        Args:
            confusion_matrix: Confusion matrix array
            class_names: Names of classes
            title: Plot title
            save_path: Path to save plot
        """
        plt.figure(figsize=(8, 6))
        
        # Create heatmap
        sns.heatmap(
            confusion_matrix,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=class_names or range(confusion_matrix.shape[1]),
            yticklabels=class_names or range(confusion_matrix.shape[0]),
            cbar_kws={'label': 'Count'}
        )
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_predictions_vs_actual(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        title: str = "Predictions vs Actual",
        save_path: Optional[str] = None
    ):
        """
        Plot predictions vs actual values (for regression)
        
        Args:
            y_true: True values
            y_pred: Predicted values
            title: Plot title
            save_path: Path to save plot
        """
        plt.figure(figsize=(10, 6))
        
        # Scatter plot
        plt.scatter(y_true, y_pred, alpha=0.5, edgecolors='k', linewidth=0.5)
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Actual Values', fontsize=12)
        plt.ylabel('Predicted Values', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_residuals(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        title: str = "Residual Plot",
        save_path: Optional[str] = None
    ):
        """
        Plot residuals (for regression)
        
        Args:
            y_true: True values
            y_pred: Predicted values
            title: Plot title
            save_path: Path to save plot
        """
        residuals = y_true - y_pred
        
        plt.figure(figsize=(10, 6))
        
        # Scatter plot of residuals
        plt.scatter(y_pred, residuals, alpha=0.5, edgecolors='k', linewidth=0.5)
        plt.axhline(y=0, color='r', linestyle='--', lw=2)
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Predicted Values', fontsize=12)
        plt.ylabel('Residuals', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_correlation_matrix(
        self,
        df: pd.DataFrame,
        title: str = "Feature Correlation Matrix",
        save_path: Optional[str] = None,
        top_n: Optional[int] = None
    ):
        """
        Plot correlation matrix
        
        Args:
            df: DataFrame with features
            title: Plot title
            save_path: Path to save plot
            top_n: Show only top N features
        """
        # Select numeric columns
        numeric_df = df.select_dtypes(include=[np.number])
        
        if top_n and top_n < len(numeric_df.columns):
            # Select top N features by variance
            variances = numeric_df.var().sort_values(ascending=False)
            top_features = variances.head(top_n).index
            numeric_df = numeric_df[top_features]
        
        # Calculate correlation
        corr = numeric_df.corr()
        
        plt.figure(figsize=(12, 10))
        
        # Create heatmap
        sns.heatmap(
            corr,
            annot=False,
            cmap='coolwarm',
            center=0,
            square=True,
            linewidths=0.5,
            cbar_kws={'label': 'Correlation'}
        )
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_distribution(
        self,
        data: pd.Series,
        title: str = "Data Distribution",
        bins: int = 30,
        save_path: Optional[str] = None
    ):
        """
        Plot data distribution
        
        Args:
            data: Series to plot
            title: Plot title
            bins: Number of bins for histogram
            save_path: Path to save plot
        """
        plt.figure(figsize=(10, 6))
        
        # Histogram with KDE
        sns.histplot(data, bins=bins, kde=True, color='skyblue', edgecolor='black')
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Value', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_learning_curve(
        self,
        train_scores: List[float],
        test_scores: List[float],
        title: str = "Learning Curve",
        save_path: Optional[str] = None
    ):
        """
        Plot learning curve
        
        Args:
            train_scores: Training scores
            test_scores: Test scores
            title: Plot title
            save_path: Path to save plot
        """
        plt.figure(figsize=(10, 6))
        
        epochs = range(1, len(train_scores) + 1)
        
        plt.plot(epochs, train_scores, 'o-', label='Training Score', linewidth=2)
        plt.plot(epochs, test_scores, 's-', label='Test Score', linewidth=2)
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Epoch/Iteration', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()