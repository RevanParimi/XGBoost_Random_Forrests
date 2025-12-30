"""
Test pipeline with synthetic data
Use this to verify the pipeline works before using real data
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification, make_regression


def create_synthetic_classification_data(n_samples=1000):
    """
    Create synthetic classification dataset
    
    Args:
        n_samples: Number of samples to generate
    
    Returns:
        DataFrame with features and target
    """
    print(f"Creating synthetic classification data ({n_samples} samples)...")
    
    np.random.seed(42)
    
    # Generate classification data
    X, y = make_classification(
        n_samples=n_samples,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        n_classes=2,
        weights=[0.7, 0.3],  # Imbalanced classes
        random_state=42
    )
    
    # Create DataFrame
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    # Add some missing values
    missing_indices = np.random.choice(df.index, size=50, replace=False)
    df.loc[missing_indices, 'feature_0'] = np.nan
    
    # Add categorical features
    df['category_1'] = np.random.choice(['A', 'B', 'C'], size=n_samples)
    df['category_2'] = np.random.choice(['X', 'Y'], size=n_samples)
    
    print(f"✓ Dataset created: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"✓ Target distribution:\n{df['target'].value_counts()}")
    print(f"✓ Missing values: {df.isnull().sum().sum()}")
    
    return df


def create_synthetic_regression_data(n_samples=1000):
    """
    Create synthetic regression dataset
    
    Args:
        n_samples: Number of samples to generate
    
    Returns:
        DataFrame with features and target
    """
    print(f"Creating synthetic regression data ({n_samples} samples)...")
    
    np.random.seed(42)
    
    # Generate regression data
    X, y = make_regression(
        n_samples=n_samples,
        n_features=20,
        n_informative=15,
        noise=10.0,
        random_state=42
    )
    
    # Create DataFrame
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    # Add some missing values
    missing_indices = np.random.choice(df.index, size=50, replace=False)
    df.loc[missing_indices, 'feature_0'] = np.nan
    
    # Add categorical features
    df['category_1'] = np.random.choice(['A', 'B', 'C'], size=n_samples)
    df['category_2'] = np.random.choice(['X', 'Y'], size=n_samples)
    
    print(f"✓ Dataset created: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"✓ Target - mean: {df['target'].mean():.2f}, std: {df['target'].std():.2f}")
    print(f"✓ Missing values: {df.isnull().sum().sum()}")
    
    return df


def test_classification_pipeline():
    """Test the full pipeline with classification data"""
    print("\n" + "=" * 70)
    print("TEST 1: CLASSIFICATION PIPELINE")
    print("=" * 70)
    
    try:
        # Create data
        df = create_synthetic_classification_data(n_samples=1000)
        
        # Save to CSV
        os.makedirs('data/raw', exist_ok=True)
        filepath = 'data/raw/test_classification.csv'
        df.to_csv(filepath, index=False)
        print(f"\n✓ Saved dataset to: {filepath}")
        
        # Import and run pipeline
        print("\n" + "-" * 70)
        print("Running ML Pipeline...")
        print("-" * 70)
        
        from pipelines.train_pipeline import MLPipeline
        
        pipeline = MLPipeline()
        results = pipeline.run(
            filename='test_classification.csv',
            target_column='target'
        )
        
        print("\n" + "-" * 70)
        print("CLASSIFICATION RESULTS")
        print("-" * 70)
        print(results)
        
        print("\n✓ Classification pipeline completed successfully!")
        return True
        
    except Exception as e:
        print("\n" + "=" * 70)
        print("✗ CLASSIFICATION TEST FAILED")
        print("=" * 70)
        print(f"\nError: {str(e)}")
        print("\nFull traceback:")
        import traceback
        traceback.print_exc()
        return False


def test_regression_pipeline():
    """Test the full pipeline with regression data"""
    print("\n" + "=" * 70)
    print("TEST 2: REGRESSION PIPELINE")
    print("=" * 70)
    
    try:
        # Create data
        df = create_synthetic_regression_data(n_samples=1000)
        
        # Save to CSV
        os.makedirs('data/raw', exist_ok=True)
        filepath = 'data/raw/test_regression.csv'
        df.to_csv(filepath, index=False)
        print(f"\n✓ Saved dataset to: {filepath}")
        
        # Import and run pipeline
        print("\n" + "-" * 70)
        print("Running ML Pipeline...")
        print("-" * 70)
        
        from pipelines.train_pipeline import MLPipeline
        
        pipeline = MLPipeline()
        results = pipeline.run(
            filename='test_regression.csv',
            target_column='target'
        )
        
        print("\n" + "-" * 70)
        print("REGRESSION RESULTS")
        print("-" * 70)
        print(results)
        
        print("\n✓ Regression pipeline completed successfully!")
        return True
        
    except Exception as e:
        print("\n" + "=" * 70)
        print("✗ REGRESSION TEST FAILED")
        print("=" * 70)
        print(f"\nError: {str(e)}")
        print("\nFull traceback:")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("\n" + "=" * 70)
    print("FINTECH ML PIPELINE - TEST SUITE")
    print("=" * 70)
    print("\nThis script will test the pipeline with synthetic data")
    print("to verify everything is working correctly.\n")
    
    results = {
        'classification': False,
        'regression': False
    }
    
    # Test classification
    results['classification'] = test_classification_pipeline()
    
    # Test regression
    results['regression'] = test_regression_pipeline()
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"Classification: {'✓ PASSED' if results['classification'] else '✗ FAILED'}")
    print(f"Regression:     {'✓ PASSED' if results['regression'] else '✗ FAILED'}")
    print("=" * 70)
    
    if all(results.values()):
        print("\n🎉 ALL TESTS PASSED!")
        print("\nYour pipeline is working correctly!")
        print("\nNext steps:")
        print("  1. Download real fintech data: python scripts/download_data.py")
        print("  2. Run pipeline on real data")
        print("  3. Check logs/ folder for detailed logs")
        print("  4. Check models/ folder for saved models")
        return 0
    else:
        print("\n⚠️  SOME TESTS FAILED")
        print("\nPlease check the error messages above and:")
        print("  1. Verify all dependencies are installed")
        print("  2. Check that all source files are in place")
        print("  3. Make sure you're running from the project root")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)