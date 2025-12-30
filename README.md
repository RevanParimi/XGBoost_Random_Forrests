# Fintech ML Pipeline

A production-ready machine learning pipeline for fintech applications with automated model selection, preprocessing, and optimization.

## Features

✅ **Smart Model Selection**: Automatically recommends Linear Regression, Random Forest, or XGBoost based on data characteristics  
✅ **Complete Preprocessing**: Handles nulls, outliers, imbalances, encoding, and scaling  
✅ **Feature Engineering**: Automated feature selection using mutual information, correlation, or statistical tests  
✅ **Hyperparameter Tuning**: GridSearch optimization with cross-validation  
✅ **Comprehensive Evaluation**: Multiple metrics for regression and classification  
✅ **Production Ready**: Logging, configuration management, and model versioning  

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <your-repo>
cd fintech-ml-pipeline

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Dataset

```bash
# Setup Kaggle API (one-time)
# Get your API token from https://www.kaggle.com/account
# Place kaggle.json in ~/.kaggle/

# Download a fintech dataset
python scripts/download_data.py
```

### 3. Run Pipeline

```python
from pipelines.train_pipeline import MLPipeline

# Initialize pipeline
pipeline = MLPipeline(config_path="configs/pipeline_config.yaml")

# Run end-to-end training
results = pipeline.run(
    filename="your_dataset.csv",  # Your CSV file in data/raw/
    target_column="target"         # Name of target column
)

# View results
print(results)
```

### 4. Use Simple Example

```python
# Quick example with credit risk dataset
from pipelines.train_pipeline import MLPipeline

pipeline = MLPipeline()

# Assuming you downloaded credit risk data
results = pipeline.run(
    filename="cs-training.csv",
    target_column="SeriousDlqin2yrs"
)
```

## Project Structure

```
fintech-ml-pipeline/
├── configs/
│   └── pipeline_config.yaml    # All configurations
├── data/
│   ├── raw/                    # Downloaded datasets
│   ├── processed/              # Cleaned data
│   └── features/               # Feature engineered data
├── src/
│   ├── data/                   # Data loading
│   ├── preprocessing/          # Cleaning, scaling, balancing
│   ├── features/               # Feature selection
│   ├── models/                 # Model implementations
│   ├── evaluation/             # Metrics and evaluation
│   ├── optimization/           # Hyperparameter tuning
│   └── utils/                  # Config, logging
├── pipelines/
│   └── train_pipeline.py       # Main training pipeline
├── scripts/
│   └── download_data.py        # Dataset downloader
├── models/                     # Saved models
└── logs/                       # Training logs
```

## Configuration

Edit `configs/pipeline_config.yaml` to customize:

- **Data**: Test size, validation split
- **Preprocessing**: Null handling, outlier methods, scaling
- **Balancing**: SMOTE, oversampling, undersampling
- **Feature Selection**: Method, number of features
- **Models**: Enable/disable models, set parameters
- **Optimization**: GridSearch parameters, CV folds
- **Output**: Where to save models and logs

## Supported Datasets

The pipeline works with any tabular fintech dataset. Recommended Kaggle datasets:

1. **Credit Risk**: Loan default prediction
2. **Fraud Detection**: Transaction fraud classification
3. **Bank Churn**: Customer attrition prediction
4. **Stock Prediction**: Time series forecasting

## What the Pipeline Does

### 1. Data Loading & Validation
- Loads CSV/Excel files
- Validates data types and structure
- Generates data statistics

### 2. Preprocessing
- **Null Handling**: Auto-detect best imputation strategy
- **Duplicate Removal**: Clean redundant rows
- **Outlier Handling**: IQR or Z-score methods (capping, not removal)
- **Encoding**: One-hot or label encoding for categorical variables
- **Scaling**: Standard, MinMax, or Robust scaling

### 3. Data Splitting
- Train/test split with stratification (classification)
- Handles class imbalance with SMOTE

### 4. Feature Engineering
- **Selection Methods**: Mutual information, correlation, F-test
- **Top K Features**: Automatically selects most important features
- **Feature Importance**: Tracks and logs feature scores

### 5. Model Training
- **Auto-Selection**: Recommends models based on data characteristics
- **Linear Regression**: Baseline model for interpretability
- **Random Forest**: Robust ensemble method
- **XGBoost**: High-performance gradient boosting

### 6. Hyperparameter Optimization
- GridSearchCV with cross-validation
- Customizable parameter grids
- Tracks best parameters and scores

### 7. Evaluation
- **Regression**: RMSE, MAE, R², MAPE
- **Classification**: Accuracy, Precision, Recall, F1, ROC-AUC
- **Model Comparison**: Side-by-side metrics
- **Best Model Selection**: Automatic winner

### 8. Model Persistence
- Saves all trained models
- Separate best model file
- Includes timestamp for versioning

## Example Output

```
=== Model Comparison ===
           model      rmse       mae        r2
0      xgboost    0.2145    0.1532    0.8934
1  random_forest  0.2289    0.1678    0.8756
2       linear    0.3124    0.2341    0.7621

Best model: xgboost
Model saved to: models/best_model_20250103_143025.pkl
```

## Integration with DIP

To integrate with your Data Intelligence Platform later:

1. Replace `DataLoader` with DIP connector
2. Point to Iceberg tables instead of CSV
3. Use Nessie catalog for data versioning
4. Add Marquez lineage tracking
5. Integrate with Airflow for scheduling
6. Monitor with Prometheus/Grafana

The pipeline structure supports these integrations without major refactoring.

## Next Steps

1. **Test with your dataset**: Download a fintech dataset and run the pipeline
2. **Tune configurations**: Adjust preprocessing and model parameters
3. **Add custom features**: Extend feature engineering for domain-specific features
4. **Deploy**: Create inference pipeline for production predictions
5. **Monitor**: Add model performance tracking over time

## Troubleshooting

**Import errors**: Make sure you're in the project root and virtual environment is activated

**Kaggle API**: Setup credentials from https://www.kaggle.com/account

**Memory issues**: Reduce dataset size or use sampling for initial testing

**Model performance**: Try different preprocessing strategies and feature selection methods

## License

MIT License

## Contributing

Contributions welcome! Please open an issue first to discuss changes.