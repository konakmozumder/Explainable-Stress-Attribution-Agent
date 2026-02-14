"""
Data preprocessing module for Stress XAI System
Handles data loading, cleaning, and train/test splitting
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Tuple
from .config import ALL_FEATURES, TARGET, RANDOM_STATE, TEST_SIZE, DATA_PATH


def load_data(filepath: str = DATA_PATH) -> pd.DataFrame:
    """
    Load stress dataset from CSV file
    
    Args:
        filepath: Path to the CSV file
        
    Returns:
        DataFrame with loaded data
    """
    df = pd.read_csv(filepath)
    print(f"Loaded data shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    return df


def validate_features(df: pd.DataFrame) -> None:
    """
    Validate that all required features exist in the dataset
    
    Args:
        df: Input DataFrame
        
    Raises:
        ValueError: If required features are missing
    """
    required_cols = ALL_FEATURES + [TARGET]
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    print("✓ All required features present")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset by handling missing values and invalid entries
    
    Args:
        df: Input DataFrame
        
    Returns:
        Cleaned DataFrame
    """
    # Select only required columns
    df_clean = df[ALL_FEATURES + [TARGET]].copy()
    
    # Check for missing values
    missing_count = df_clean.isnull().sum().sum()
    if missing_count > 0:
        print(f"Warning: Found {missing_count} missing values. Dropping rows with missing data.")
        df_clean = df_clean.dropna()
    
    # Ensure target is integer
    df_clean[TARGET] = df_clean[TARGET].astype(int)
    
    print(f"Cleaned data shape: {df_clean.shape}")
    print(f"Target distribution:\n{df_clean[TARGET].value_counts().sort_index()}")
    
    return df_clean


def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into training and testing sets
    
    Args:
        df: Input DataFrame
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    X = df[ALL_FEATURES]
    y = df[TARGET]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=TEST_SIZE, 
        random_state=RANDOM_STATE,
        stratify=y  # Maintain class distribution
    )
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    
    return X_train, X_test, y_train, y_test


def preprocess_pipeline(filepath: str = DATA_PATH) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Complete preprocessing pipeline
    
    Args:
        filepath: Path to the CSV file
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    print("=" * 60)
    print("STARTING DATA PREPROCESSING")
    print("=" * 60)
    
    # Load data
    df = load_data(filepath)
    
    # Validate features
    validate_features(df)
    
    # Clean data
    df_clean = clean_data(df)
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(df_clean)
    
    print("=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    
    return X_train, X_test, y_train, y_test
