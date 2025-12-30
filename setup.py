"""
Setup script for the fintech ML pipeline
"""
from setuptools import setup, find_packages

setup(
    name="fintech-ml-pipeline",
    version="1.0.0",
    description="Production-ready ML pipeline for fintech applications",
    author="Your Name",
    packages=find_packages(),
    install_requires=[
        'pandas>=2.0.3',
        'numpy>=1.24.3',
        'scikit-learn>=1.3.0',
        'xgboost>=2.0.0',
        'imbalanced-learn>=0.11.0',
        'scipy>=1.11.1',
        'matplotlib>=3.7.2',
        'seaborn>=0.12.2',
        'pyyaml>=6.0.1',
        'tqdm>=4.65.0',
        'jupyter>=1.0.0',
        'pytest>=7.4.0',
        'kaggle>=1.5.16',
    ],
    python_requires='>=3.8',
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
    ],
)