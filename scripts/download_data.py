"""
Download dataset from Kaggle
Setup: 
1. Install kaggle: pip install kaggle
2. Get API token from kaggle.com/account
3. Place kaggle.json in ~/.kaggle/
"""
import os
import sys

# Example datasets - choose one
FINTECH_DATASETS = {
    'credit_risk': 'brycecf/give-me-some-credit-dataset',
    'loan_default': 'ankitkalauni/loan-defaulter-prediction',
    'fraud_detection': 'mlg-ulb/creditcardfraud',
    'bank_churn': 'shubh0799/churn-modelling'
}


def download_dataset(dataset_name: str, output_path: str = 'data/raw/'):
    """
    Download dataset from Kaggle
    
    Args:
        dataset_name: Kaggle dataset identifier
        output_path: Where to save the data
    """
    try:
        import kaggle
        
        os.makedirs(output_path, exist_ok=True)
        
        print(f"Downloading dataset: {dataset_name}")
        print(f"Saving to: {output_path}")
        
        kaggle.api.dataset_download_files(
            dataset_name,
            path=output_path,
            unzip=True
        )
        
        print(f"✓ Download completed!")
        print(f"Files saved in: {output_path}")
        
        # List downloaded files
        files = os.listdir(output_path)
        print(f"\nDownloaded files:")
        for f in files:
            print(f"  - {f}")
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure you have kaggle installed: pip install kaggle")
        print("2. Setup API credentials: https://github.com/Kaggle/kaggle-api#api-credentials")
        sys.exit(1)


if __name__ == "__main__":
    print("=" * 60)
    print("Fintech ML Pipeline - Dataset Downloader")
    print("=" * 60)
    
    print("\nAvailable datasets:")
    for i, (key, value) in enumerate(FINTECH_DATASETS.items(), 1):
        print(f"{i}. {key}: {value}")
    
    # Choose dataset
    choice = input("\nSelect dataset (1-4) or enter custom Kaggle dataset name: ").strip()
    
    if choice.isdigit() and 1 <= int(choice) <= len(FINTECH_DATASETS):
        dataset_key = list(FINTECH_DATASETS.keys())[int(choice) - 1]
        dataset_name = FINTECH_DATASETS[dataset_key]
    else:
        dataset_name = choice
    
    # Download
    download_dataset(dataset_name)