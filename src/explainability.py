"""
Explainability module for Stress XAI System
Implements feature-level and domain-level attribution with faithful methods
"""

import numpy as np
import pandas as pd
import shap
from interpret import show
from typing import Dict, Any, Tuple
from .config import DOMAIN_MAPPING, ALL_FEATURES


def get_ebm_feature_importance(model: Any, X: pd.DataFrame) -> pd.DataFrame:
    """
    Get feature-level attributions from EBM (native method)
    
    Args:
        model: Trained EBM model
        X: Input features (single sample or batch)
        
    Returns:
        DataFrame with feature names and their importance scores
    """
    # EBM provides global feature importance
    global_importance = model.explain_global()
    
    # Extract feature names and importance scores
    feature_names = global_importance.data()['names']
    importance_scores = global_importance.data()['scores']
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance_scores
    })
    
    return importance_df


def get_ebm_local_explanation(model: Any, X: pd.DataFrame, index: int = 0) -> Dict[str, float]:
    """
    Get local (instance-level) explanation from EBM
    
    Args:
        model: Trained EBM model
        X: Input features
        index: Index of the sample to explain
        
    Returns:
        Dictionary mapping feature names to contribution scores (as floats)
    """
    # Get local explanation for a single instance
    local_exp = model.explain_local(X.iloc[[index]])
    
    # Extract feature contributions
    feature_names = local_exp.data(0)['names']
    feature_scores = local_exp.data(0)['scores']
    
    # Create dictionary with scalar values
    contributions = {}
    for name, score in zip(feature_names, feature_scores):
        # Convert numpy arrays to scalars
        if hasattr(score, '__iter__') and not isinstance(score, str):
            score_val = float(score[0]) if len(score) > 0 else 0.0
        else:
            score_val = float(score)
        contributions[name] = score_val
    
    return contributions


def get_rf_shap_explanation(model: Any, X: pd.DataFrame, X_background: pd.DataFrame = None) -> np.ndarray:
    """
    Get SHAP values for RandomForest model
    
    Args:
        model: Trained RandomForest model
        X: Input features to explain
        X_background: Background dataset for SHAP (optional, uses X if None)
        
    Returns:
        SHAP values array
    """
    if X_background is None:
        X_background = X
    
    # Create SHAP explainer
    explainer = shap.TreeExplainer(model, X_background)
    
    # Calculate SHAP values
    shap_values = explainer.shap_values(X)
    
    return shap_values


def aggregate_to_domains(feature_contributions: Dict[str, float]) -> Dict[str, float]:
    """
    Aggregate feature-level contributions to domain-level
    
    Args:
        feature_contributions: Dictionary mapping feature names to contribution scores
        
    Returns:
        Dictionary mapping domain names to aggregated contribution scores
    """
    domain_contributions = {}
    
    for domain, features in DOMAIN_MAPPING.items():
        # Sum absolute contributions for features in this domain
        # Convert to float to handle numpy arrays
        domain_score = 0.0
        for feat in features:
            contrib = feature_contributions.get(feat, 0.0)
            # Handle numpy arrays
            if hasattr(contrib, '__iter__') and not isinstance(contrib, str):
                contrib = float(contrib[0]) if len(contrib) > 0 else 0.0
            else:
                contrib = float(contrib)
            domain_score += abs(contrib)
        
        domain_contributions[domain] = domain_score
    
    return domain_contributions


def normalize_domain_contributions(domain_contributions: Dict[str, float]) -> Dict[str, float]:
    """
    Normalize domain contributions to percentages
    
    Args:
        domain_contributions: Dictionary of raw domain contribution scores
        
    Returns:
        Dictionary of normalized domain contributions (percentages)
    """
    # Convert values to float to handle numpy arrays
    domain_scores = {k: float(v) for k, v in domain_contributions.items()}
    total = sum(domain_scores.values())
    
    if total == 0 or total < 1e-10:
        # If all contributions are zero, distribute equally
        return {domain: 100.0 / len(domain_scores) for domain in domain_scores}
    
    normalized = {domain: (score / total) * 100 for domain, score in domain_scores.items()}
    
    return normalized


def generate_explanation_text(domain_percentages: Dict[str, float], 
                              feature_contributions: Dict[str, float],
                              prediction: int) -> str:
    """
    Generate human-readable explanation text
    
    Args:
        domain_percentages: Normalized domain contribution percentages
        feature_contributions: Feature-level contributions
        prediction: Predicted stress level
        
    Returns:
        Human-readable explanation string
    """
    # Stress level interpretation
    stress_labels = {
        0: "No Stress",
        1: "Moderate Stress",
        2: "High Stress"
    }
    
    stress_label = stress_labels.get(prediction, f"Stress Level {prediction}")
    
    # Sort domains by contribution
    sorted_domains = sorted(domain_percentages.items(), key=lambda x: x[1], reverse=True)
    
    # Build explanation
    explanation = f"**Predicted Stress Level: {stress_label}**\n\n"
    explanation += "**Domain-Level Stress Contributions:**\n\n"
    
    for domain, percentage in sorted_domains:
        explanation += f"- **{domain}**: {percentage:.1f}%\n"
    
    # Identify top contributing domain and its features
    top_domain, top_percentage = sorted_domains[0]
    top_features = DOMAIN_MAPPING[top_domain]
    
    # Find top contributing features in the top domain
    domain_feature_contribs = {
        feat: abs(feature_contributions.get(feat, 0.0)) 
        for feat in top_features
    }
    sorted_features = sorted(domain_feature_contribs.items(), key=lambda x: x[1], reverse=True)
    
    explanation += f"\n**Primary Stress Source:**\n"
    explanation += f"{top_domain} pressure contributes {top_percentage:.1f}% of your stress, "
    
    if sorted_features:
        top_feature_names = [feat.replace('_', ' ').title() for feat, _ in sorted_features[:2]]
        if len(top_feature_names) == 1:
            explanation += f"mainly due to {top_feature_names[0]}."
        else:
            explanation += f"mainly due to {top_feature_names[0]} and {top_feature_names[1]}."
    
    return explanation


def explain_prediction(model: Any, X: pd.DataFrame, model_type: str = 'ebm',
                       X_background: pd.DataFrame = None) -> Dict[str, Any]:
    """
    Complete explanation pipeline for a single prediction
    
    Args:
        model: Trained model (EBM, RandomForest, or XGBoost)
        X: Input features (single sample as DataFrame)
        model_type: Type of model ('ebm', 'rf', or 'xgb')
        X_background: Background data for SHAP (only for RF and XGBoost)
        
    Returns:
        Dictionary containing prediction, feature contributions, domain contributions, and explanation text
    """
    # Make prediction
    prediction = model.predict(X)[0]
    
    # Get feature-level contributions
    if model_type == 'ebm':
        feature_contributions = get_ebm_local_explanation(model, X, index=0)
    elif model_type in ['rf', 'xgb']:
        shap_values = get_rf_shap_explanation(model, X, X_background)
        
        # Handle SHAP values structure for multi-class
        # SHAP returns a list of arrays for multi-class: [class0_values, class1_values, class2_values]
        if isinstance(shap_values, list):
            # Use SHAP values for the predicted class
            shap_values_pred = shap_values[int(prediction)][0]
        elif len(shap_values.shape) == 2:
            # Single sample, single output
            shap_values_pred = shap_values[0]
        else:
            # Fallback
            shap_values_pred = shap_values.flatten()
        
        feature_contributions = {feat: val for feat, val in zip(ALL_FEATURES, shap_values_pred)}
    else:
        raise ValueError(f"Unknown model type: {model_type}. Supported types: 'ebm', 'rf', 'xgb'")
    
    # Aggregate to domains
    domain_contributions = aggregate_to_domains(feature_contributions)
    
    # Normalize to percentages
    domain_percentages = normalize_domain_contributions(domain_contributions)
    
    # Generate explanation text
    explanation_text = generate_explanation_text(domain_percentages, feature_contributions, prediction)
    
    return {
        'prediction': int(prediction),
        'feature_contributions': feature_contributions,
        'domain_contributions': domain_contributions,
        'domain_percentages': domain_percentages,
        'explanation_text': explanation_text
    }
