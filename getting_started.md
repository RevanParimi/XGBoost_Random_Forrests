# Getting Started Guide

## Initial Setup (5 minutes)

### 1. Create Project Structure

```bash
# Create all directories
mkdir -p fintech-ml-pipeline/{data/{raw,processed,features},notebooks,src/{data,preprocessing,features,models,evaluation,optimization,utils},configs,tests,pipelines,scripts,models,logs}

# Navigate to project
cd fintech-ml-pipeline
```

### 2. Create Files

Copy all the generated code files into their respective locations:

**Core Files:**
- `requirements.txt` - Dependencies
- `setup.py` - Package setup
- `.gitignore` - Git ignore rules
- `README.md` - Documentation

**Configuration:**
- `configs/pipeline_config.yaml` - Main configuration

**Source Code (`src/` directory):**
- `src/utils/logger.py` - Logging utility
- `src/utils/config.py` - Config manager
- `src/data/loader.py` - Data loading
- `src/preprocessing/cleaner.py` - Data cleaning
- `src/preprocessing/scaler.py` - Feature scaling
- `src/preprocessing/balancer.py` - Imbalance handling
- `src/features/selection.py` - Feature selection
- `src/models/base_model.py` - Base model class
- `src/models/linear_model.py` - Linear model
- `src/models/random_forest.py` - Random Forest
- `src/models/xgboost_model.py` - XGBoost
- `src/models/model_selector.py` - Model selection logic
- `src/evaluation/metrics.py` - Evaluation metrics
- `src/optimization/hyperparameter.py` - Hyperparameter tuning

**Pipelines:**
- `pipelines/train_pipeline.py` - Main training pipeline

**Scripts:**
- `scripts/download_data.py` - Dataset downloader
- `scripts/test_pipeline.py` - Test with synthetic data

**Notebooks:**
- `notebooks/01_quick_start.ipynb` - Quick start notebook

### 3. Create `__init__.py` Files

```bash
# Create all __init__.py files
touch src/__init__.py
touch src/data/__init__.py
touch src/preprocessing/__init__.py
touch src/features/__init__.py
touch src/models/__init__.py
touch src/evaluation/__init__.py
touch src/optimization/__init__.py
touch src/utils/__init__.py
```

### 4. Create `.gitkeep` Files

```bash
# Keep empty directories in git
touch data/raw/.gitkeep
touch data/processed/.gitkeep
touch data/features/.gitkeep
touch models/.gitkeep
touch logs/.gitkeep
```

### 5. Install Dependencies

```bash
# Create virtual environment
python -m venv venv

# Activate it
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install packages
pip install -r requirements.txt

# Verify installation
python -c "import sklearn, xgboost, pandas; print('✓ All packages installed')"
```

## Quick Test (2 minutes)

### Test with Synthetic Data

```bash
# Run test script
python scripts/test_pipeline.py
```

This will:
- Create synthetic classification and regression datasets
- Run the full pipeline on both
- Verify everything works correctly
- Save models and logs

Expected output: `✓ ALL TESTS PASSED!`

## Working with Real Data

### Option 1: Download from Kaggle (Recommended)

```bash
# Setup Kaggle API (one-time)
# 1. Go to https://www.kaggle.com/account
# 2. Click "Create New API Token"
# 3. Save kaggle.json to ~/.kaggle/

# Make directory and set permissions (Linux/Mac)
mkdir -p ~/.kaggle
chmod 600 ~/.kaggle/kaggle.json

# Download dataset
python scripts/download_data.py
# Choose option 1-4 or enter custom dataset name
```

### Option 2: Use Your Own CSV

```bash
# Copy your CSV to data/raw/
cp /path/to/your/data.csv data/raw/

# Update the pipeline run command with your filename
```

## Running the Pipeline

### Method 1: Python Script

```python
from pipelines.train_pipeline import MLPipeline

# Initialize
pipeline = MLPipeline()

# Run pipeline
results = pipeline.run(
    filename="your_data.csv",      # Your CSV in data/raw/
    target_column="your_target"    # Name of target column
)

# View results
print(results)
```

### Method 2: Jupyter Notebook

```bash
# Start Jupyter
jupyter notebook

# Open notebooks/01_quick_start.ipynb
# Follow the cells step by step
```

### Method 3: Interactive Python

```bash
python
>>> from pipelines.train_pipeline import MLPipeline
>>> pipeline = MLPipeline()
>>> results = pipeline.run("data.csv", "target")
```

## Understanding the Output

### 1. Console Output

You'll see progress through each stage:
- Data loading and validation
- Preprocessing steps
- Feature selection
- Model training (each model)
- Hyperparameter optimization
- Evaluation metrics
- Model comparison

### 2. Log Files

Check `logs/training_YYYYMMDD_HHMMSS.log` for detailed execution logs.

### 3. Saved Models

Models are saved in `models/`:
- `linear_YYYYMMDD_HHMMSS.pkl`
- `random_forest_YYYYMMDD_HHMMSS.pkl`
- `xgboost_YYYYMMDD_HHMMSS.pkl`
- `best_model_YYYYMMDD_HHMMSS.pkl` (best performing model)

### 4. Results DataFrame

```
           model      rmse       mae        r2
0      xgboost    0.2145    0.1532    0.8934
1  random_forest  0.2289    0.1678    0.8756
2       linear    0.3124    0.2341    0.7621
```

## Customization

### Adjust Configuration

Edit `configs/pipeline_config.yaml`:

```yaml
# Change preprocessing strategy
preprocessing:
  null_strategy: "median"  # or "mean", "mode", "drop"
  outlier_method: "zscore" # or "iqr"
  scaling_method: "minmax" # or "standard", "robust"

# Adjust model parameters
models:
  xgboost:
    params:
      n_estimators: 200
      max_depth: 8
      learning_rate: 0.05

# Fine-tune optimization
optimization:
  use_grid_search: true
  cv_folds: 10
```

### Enable/Disable Models

```yaml
models:
  linear_regression:
    enabled: false  # Skip linear regression
  random_forest:
    enabled: true
  xgboost:
    enabled: true
```

## Common Use Cases

### 1. Credit Risk Modeling

```python
pipeline = MLPipeline()
results = pipeline.run(
    filename="credit_data.csv",
    target_column="default"  # 0 = no default, 1 = default
)
```

### 2. Fraud Detection

```python
pipeline = MLPipeline()
results = pipeline.run(
    filename="transactions.csv",
    target_column="fraud"  # 0 = legitimate, 1 = fraud
)
```

### 3. Customer Churn

```python
pipeline = MLPipeline()
results = pipeline.run(
    filename="customers.csv",
    target_column="churned"  # 0 = retained, 1 = churned
)
```

### 4. Loan Amount Prediction

```python
pipeline = MLPipeline()
results = pipeline.run(
    filename="loans.csv",
    target_column="loan_amount"  # Continuous value
)
```

## Troubleshooting

### Import Errors

```bash
# Make sure you're in project root
cd fintech-ml-pipeline

# Check Python path
python -c "import sys; print(sys.path)"

# Re-install packages
pip install -r requirements.txt --upgrade
```

### Kaggle API Issues

```bash
# Verify kaggle.json exists
ls -la ~/.kaggle/kaggle.json

# Test Kaggle CLI
kaggle datasets list

# Re-download API token if needed
```

### Memory Issues

```yaml
# In pipeline_config.yaml, reduce data size
data:
  sample_size: 10000  # Add this to limit rows
```

### Model Performance Issues

1. Check class imbalance: Enable balancing
2. Try different scaling methods
3. Increase feature selection count
4. Adjust hyperparameter grids

## Next Steps

### Week 1: Get Comfortable
- Run test pipeline ✓
- Try different Kaggle datasets
- Experiment with configurations
- Understand the logs

### Week 2: Customize
- Add domain-specific features
- Tune hyperparameters for your data
- Try different preprocessing strategies
- Compare results

### Week 3: Enhance
- Add custom evaluation metrics
- Create visualization notebooks
- Implement cross-validation analysis
- Add model interpretability (SHAP, LIME)

### Week 4: Productionize
- Create inference pipeline
- Add API endpoint (FastAPI)
- Integrate with your DIP
- Setup monitoring

## Integration with DIP

Once this works, integrate with your Data Intelligence Platform:

### Phase 1: Data Source
```python
# Replace DataLoader with DIP connector
from dip_connector import DIPDataLoader

class DIPDataLoader:
    def load_from_iceberg(self, table_name, nessie_catalog):
        # Connect to Iceberg table via Nessie
        pass
```

### Phase 2: Lineage Tracking
```python
# Add Marquez lineage
from marquez_client import MarquezClient

def track_lineage(dataset, model, metrics):
    client = MarquezClient()
    client.log_run(dataset, model, metrics)
```

### Phase 3: Orchestration
```python
# Airflow DAG
from airflow import DAG

dag = DAG('ml_training_pipeline')
# Add tasks for each pipeline stage
```

### Phase 4: Monitoring
```python
# Prometheus metrics
from prometheus_client import Gauge

model_accuracy = Gauge('model_accuracy', 'Model accuracy score')
model_accuracy.set(results['accuracy'])
```

## Support

- Check logs in `logs/` directory
- Review README.md for detailed documentation
- Verify all packages installed: `pip list`
- Test with synthetic data first

## Success Checklist

- [ ] All dependencies installed
- [ ] Test pipeline runs successfully
- [ ] Downloaded a real dataset
- [ ] Pipeline runs on real data
- [ ] Models saved successfully
- [ ] Understood the results
- [ ] Experimented with configurations
- [ ] Ready to integrate with DIP

---

**You're all set! Start with the test pipeline and work your way up to real fintech data.** 🚀