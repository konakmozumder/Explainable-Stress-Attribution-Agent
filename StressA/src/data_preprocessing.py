"""
Data Preprocessing Module for Student Stress Diagnostic Agent

This module handles loading, cleaning, and preprocessing of both stress datasets.
Implements label encoding, one-hot encoding, and standardization as specified in the proposal.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, List
import joblib
import os


class DataLoader:
    """Load and validate stress datasets."""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.stress_level_path = os.path.join(data_dir, "StressLevelDataset.csv")
        self.stress_type_path = os.path.join(data_dir, "Stress_Dataset.csv")
    
    def load_stress_level_dataset(self) -> pd.DataFrame:
        """Load stress level dataset (Dataset 01)."""
        df = pd.read_csv(self.stress_level_path)
        print(f"Loaded Stress Level Dataset: {df.shape}")
        print(f"Target distribution:\n{df['stress_level'].value_counts()}")
        return df
    
    def load_stress_type_dataset(self) -> pd.DataFrame:
        """Load stress type dataset (Dataset 02)."""
        df = pd.read_csv(self.stress_type_path)
        print(f"Loaded Stress Type Dataset: {df.shape}")
        # Last column is the target
        target_col = df.columns[-1]
        print(f"Target distribution:\n{df[target_col].value_counts()}")
        return df
    
    def load_both_datasets(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load both datasets."""
        df_level = self.load_stress_level_dataset()
        df_type = self.load_stress_type_dataset()
        return df_level, df_type


class DataCleaner:
    """Clean and prepare datasets."""
    
    @staticmethod
    def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate rows from dataset."""
        initial_shape = df.shape
        df_clean = df.drop_duplicates()
        removed = initial_shape[0] - df_clean.shape[0]
        print(f"Removed {removed} duplicate rows. New shape: {df_clean.shape}")
        return df_clean
    
    @staticmethod
    def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values if any."""
        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(f"Missing values found:\n{missing[missing > 0]}")
            # For numerical columns, fill with median
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if df[col].isnull().sum() > 0:
                    df[col].fillna(df[col].median(), inplace=True)
            # For categorical columns, fill with mode
            cat_cols = df.select_dtypes(include=['object']).columns
            for col in cat_cols:
                if df[col].isnull().sum() > 0:
                    df[col].fillna(df[col].mode()[0], inplace=True)
        return df


class FeatureEncoder:
    """Encode categorical features using label encoding and one-hot encoding."""
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_names = []
    
    def identify_feature_types(self, df: pd.DataFrame, target_col: str) -> Dict[str, List[str]]:
        """Identify binary, categorical, and continuous features."""
        features = df.drop(columns=[target_col])
        
        binary_features = []
        categorical_features = []
        continuous_features = []
        
        for col in features.columns:
            unique_values = df[col].nunique()
            if unique_values == 2:
                binary_features.append(col)
            elif unique_values <= 10 and df[col].dtype == 'object':
                categorical_features.append(col)
            else:
                continuous_features.append(col)
        
        return {
            'binary': binary_features,
            'categorical': categorical_features,
            'continuous': continuous_features
        }
    
    def encode_binary_features(self, df: pd.DataFrame, binary_cols: List[str]) -> pd.DataFrame:
        """Apply label encoding to binary features."""
        df_encoded = df.copy()
        for col in binary_cols:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                df_encoded[col] = self.label_encoders[col].fit_transform(df[col])
            else:
                df_encoded[col] = self.label_encoders[col].transform(df[col])
        return df_encoded
    
    def encode_categorical_features(self, df: pd.DataFrame, cat_cols: List[str]) -> pd.DataFrame:
        """Apply one-hot encoding to multi-class categorical features."""
        if not cat_cols:
            return df
        df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)
        return df_encoded
    
    def normalize_continuous_features(self, df: pd.DataFrame, cont_cols: List[str], 
                                     fit: bool = True) -> pd.DataFrame:
        """Apply StandardScaler to continuous features."""
        df_normalized = df.copy()
        if fit:
            df_normalized[cont_cols] = self.scaler.fit_transform(df[cont_cols])
        else:
            df_normalized[cont_cols] = self.scaler.transform(df[cont_cols])
        return df_normalized
    
    def encode_target(self, y: pd.Series, target_name: str = 'target') -> np.ndarray:
        """Encode target variable."""
        if target_name not in self.label_encoders:
            self.label_encoders[target_name] = LabelEncoder()
            y_encoded = self.label_encoders[target_name].fit_transform(y)
        else:
            y_encoded = self.label_encoders[target_name].transform(y)
        return y_encoded
    
    def save_encoders(self, save_dir: str = "models"):
        """Save encoders and scaler for later use."""
        os.makedirs(save_dir, exist_ok=True)
        joblib.dump(self.label_encoders, os.path.join(save_dir, "label_encoders.pkl"))
        joblib.dump(self.scaler, os.path.join(save_dir, "scaler.pkl"))
        joblib.dump(self.feature_names, os.path.join(save_dir, "feature_names.pkl"))
        print(f"Encoders saved to {save_dir}/")
    
    def load_encoders(self, save_dir: str = "models"):
        """Load saved encoders and scaler."""
        self.label_encoders = joblib.load(os.path.join(save_dir, "label_encoders.pkl"))
        self.scaler = joblib.load(os.path.join(save_dir, "scaler.pkl"))
        self.feature_names = joblib.load(os.path.join(save_dir, "feature_names.pkl"))
        print(f"Encoders loaded from {save_dir}/")


class DataPreprocessor:
    """Main preprocessing pipeline orchestrator."""
    
    def __init__(self, data_dir: str = "data"):
        self.loader = DataLoader(data_dir)
        self.cleaner = DataCleaner()
        self.encoder = FeatureEncoder()
    
    def preprocess_stress_level_dataset(self, test_size: float = 0.2, 
                                       random_state: int = 42) -> Tuple:
        """
        Preprocess stress level dataset (Dataset 01).
        
        Returns:
            X_train, X_test, y_train, y_test, feature_names
        """
        print("\n" + "="*80)
        print("PREPROCESSING STRESS LEVEL DATASET")
        print("="*80)
        
        # Load data
        df = self.loader.load_stress_level_dataset()
        
        # Clean data
        df = self.cleaner.handle_missing_values(df)
        
        # Separate features and target
        target_col = 'stress_level'
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # Identify feature types
        feature_types = self.encoder.identify_feature_types(df, target_col)
        print(f"\nFeature types identified:")
        print(f"  Binary: {len(feature_types['binary'])} features")
        print(f"  Categorical: {len(feature_types['categorical'])} features")
        print(f"  Continuous: {len(feature_types['continuous'])} features")
        
        # Encode binary features
        X = self.encoder.encode_binary_features(X, feature_types['binary'])
        
        # Encode categorical features (one-hot)
        X = self.encoder.encode_categorical_features(X, feature_types['categorical'])
        
        # Normalize continuous features
        X = self.encoder.normalize_continuous_features(X, feature_types['continuous'], fit=True)
        
        # Save scaling metadata
        joblib.dump(feature_types['continuous'], "models/continuous_cols_level.pkl")
        
        # Store feature names for stress level model
        feature_names_level = list(X.columns)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\nTrain set: {X_train.shape}, Test set: {X_test.shape}")
        print(f"Target distribution in train set:\n{pd.Series(y_train).value_counts()}")
        
        return X_train, X_test, y_train, y_test, feature_names_level
    
    def preprocess_stress_type_dataset(self, test_size: float = 0.2, 
                                      random_state: int = 42) -> Tuple:
        """
        Preprocess stress type dataset (Dataset 02).
        
        Returns:
            X_train, X_test, y_train, y_test, feature_names
        """
        print("\n" + "="*80)
        print("PREPROCESSING STRESS TYPE DATASET")
        print("="*80)
        
        # Load data
        df = self.loader.load_stress_type_dataset()
        
        # Remove duplicates (as specified in proposal)
        df = self.cleaner.remove_duplicates(df)
        
        # Clean data
        df = self.cleaner.handle_missing_values(df)
        
        # Separate features and target (last column)
        target_col = df.columns[-1]
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # Identify feature types
        feature_types = self.encoder.identify_feature_types(df, target_col)
        print(f"\nFeature types identified:")
        print(f"  Binary: {len(feature_types['binary'])} features")
        print(f"  Categorical: {len(feature_types['categorical'])} features")
        print(f"  Continuous: {len(feature_types['continuous'])} features")
        
        # Encode binary features
        X = self.encoder.encode_binary_features(X, feature_types['binary'])
        
        # Encode categorical features (one-hot)
        X = self.encoder.encode_categorical_features(X, feature_types['categorical'])
        
        # Normalize continuous features
        X = self.encoder.normalize_continuous_features(X, feature_types['continuous'], fit=True)
        
        # Encode target
        y_encoded = self.encoder.encode_target(y, target_name='stress_type')
        
        # Store feature names
        self.encoder.feature_names = list(X.columns)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
        )
        
        print(f"\nTrain set: {X_train.shape}, Test set: {X_test.shape}")
        print(f"Target distribution in train set:\n{pd.Series(y_train).value_counts()}")
        
        return X_train, X_test, y_train, y_test, self.encoder.feature_names
    
    def save_preprocessor(self, save_dir: str = "models"):
        """Save preprocessing artifacts."""
        self.encoder.save_encoders(save_dir)


if __name__ == "__main__":
    # Test preprocessing pipeline
    preprocessor = DataPreprocessor()
    
    # Preprocess stress level dataset
    X_train_level, X_test_level, y_train_level, y_test_level, features_level = \
        preprocessor.preprocess_stress_level_dataset()
    
    # Preprocess stress type dataset
    X_train_type, X_test_type, y_train_type, y_test_type, features_type = \
        preprocessor.preprocess_stress_type_dataset()
    
    # Save preprocessor
    preprocessor.save_preprocessor()
    
    print("\n" + "="*80)
    print("PREPROCESSING COMPLETE")
    print("="*80)
