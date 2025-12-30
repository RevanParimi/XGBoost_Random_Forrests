"""
Setup script to initialize the project environment
"""
import os
import sys
import subprocess


def create_directories():
    """Create all required directories"""
    directories = [
        'data/raw',
        'data/processed',
        'data/features',
        'models',
        'logs',
        'outputs/plots',
        'outputs/reports',
        'notebooks',
        'configs',
        'tests',
        'src/data',
        'src/preprocessing',
        'src/features',
        'src/models',
        'src/evaluation',
        'src/optimization',
        'src/utils',
        'pipelines',
        'scripts'
    ]
    
    print("Creating project directories...")
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"  ✓ {directory}")
    
    # Create .gitkeep files for empty directories
    gitkeep_dirs = ['data/raw', 'data/processed', 'data/features', 'models', 'logs']
    for directory in gitkeep_dirs:
        gitkeep_path = os.path.join(directory, '.gitkeep')
        open(gitkeep_path, 'a').close()
    
    print("\n✓ All directories created")


def create_init_files():
    """Create __init__.py files for all packages"""
    init_files = [
        'src/__init__.py',
        'src/data/__init__.py',
        'src/preprocessing/__init__.py',
        'src/features/__init__.py',
        'src/models/__init__.py',
        'src/evaluation/__init__.py',
        'src/optimization/__init__.py',
        'src/utils/__init__.py',
        'tests/__init__.py',
        'pipelines/__init__.py',
        'scripts/__init__.py'
    ]
    
    print("\nCreating __init__.py files...")
    for init_file in init_files:
        if not os.path.exists(init_file):
            with open(init_file, 'w') as f:
                f.write('"""\nPackage initialization\n"""\n')
            print(f"  ✓ {init_file}")
    
    print("\n✓ All __init__.py files created")


def install_dependencies():
    """Install required packages"""
    print("\nInstalling dependencies...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("\n✓ All dependencies installed")
    except subprocess.CalledProcessError:
        print("\n✗ Failed to install dependencies")
        print("Please run manually: pip install -r requirements.txt")


def verify_installation():
    """Verify that all packages are installed"""
    print("\nVerifying installation...")
    
    required_packages = [
        'pandas',
        'numpy',
        'scikit-learn',
        'xgboost',
        'imbalanced-learn',
        'matplotlib',
        'seaborn',
        'yaml'
    ]
    
    missing = []
    for package in required_packages:
        try:
            if package == 'yaml':
                __import__('yaml')
            elif package == 'scikit-learn':
                __import__('sklearn')
            elif package == 'imbalanced-learn':
                __import__('imblearn')
            else:
                __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            missing.append(package)
            print(f"  ✗ {package}")
    
    if missing:
        print(f"\n✗ Missing packages: {', '.join(missing)}")
        print("Please install them: pip install " + " ".join(missing))
        return False
    else:
        print("\n✓ All packages verified")
        return True


def create_gitignore():
    """Create .gitignore file"""
    gitignore_content = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
ENV/
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Jupyter Notebook
.ipynb_checkpoints

# Data
data/raw/*
data/processed/*
data/features/*
!data/raw/.gitkeep
!data/processed/.gitkeep
!data/features/.gitkeep

# Models
models/*
!models/.gitkeep

# Logs
logs/*
!logs/.gitkeep

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db

# Environment
.env
.venv

# Outputs
outputs/
"""
    
    print("\nCreating .gitignore...")
    with open('.gitignore', 'w') as f:
        f.write(gitignore_content)
    print("  ✓ .gitignore created")


def main():
    """Main setup function"""
    print("=" * 60)
    print("Fintech ML Pipeline - Environment Setup")
    print("=" * 60)
    
    # Create directories
    create_directories()
    
    # Create __init__.py files
    create_init_files()
    
    # Create .gitignore
    create_gitignore()
    
    # Install dependencies
    response = input("\nInstall dependencies from requirements.txt? (y/n): ").lower()
    if response == 'y':
        install_dependencies()
        verify_installation()
    else:
        print("\nSkipping dependency installation")
        print("Install manually: pip install -r requirements.txt")
    
    print("\n" + "=" * 60)
    print("✓ Environment Setup Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Download dataset: python scripts/download_data.py")
    print("2. Test pipeline: python scripts/test_pipeline.py")
    print("3. Run training: python pipelines/train_pipeline.py")
    print("4. Or use Jupyter: jupyter notebook notebooks/01_quick_start.ipynb")


if __name__ == "__main__":
    main()