"""
Hybrid Agent Logic for Student Stress Diagnostic Agent

Implements the complete diagnostic pipeline:
1. Input validation
2. Stress predictions (level + type)
3. Feature importance extraction
4. Rule-based recommendations
5. Diagnostic report generation
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import joblib
import os


class InputValidator:
    """Validate and sanitize user inputs."""
    
    def __init__(self):
        self.validation_rules = self._define_validation_rules()
    
    def _define_validation_rules(self) -> Dict:
        """Define validation rules for each feature."""
        return {
            'anxiety_level': (0, 30),
            'self_esteem': (0, 30),
            'mental_health_history': (0, 1),
            'depression': (0, 30),
            'headache': (0, 5),
            'blood_pressure': (1, 3),
            'sleep_quality': (0, 5),
            'breathing_problem': (0, 5),
            'noise_level': (0, 5),
            'living_conditions': (1, 5),
            'safety': (1, 5),
            'basic_needs': (0, 5),
            'academic_performance': (1, 5),
            'study_load': (0, 5),
            'teacher_student_relationship': (1, 5),
            'future_career_concerns': (1, 5),
            'social_support': (0, 5),
            'peer_pressure': (1, 5),
            'extracurricular_activities': (0, 5),
            'bullying': (1, 5),
        }
    
    def validate_input(self, user_data: Dict) -> Tuple[bool, str]:
        """
        Validate user input data.
        
        Returns:
            (is_valid, error_message)
        """
        for feature, (min_val, max_val) in self.validation_rules.items():
            if feature in user_data:
                value = user_data[feature]
                if not isinstance(value, (int, float)):
                    return False, f"{feature} must be a number"
                if not (min_val <= value <= max_val):
                    return False, f"{feature} must be between {min_val} and {max_val}"
        
        return True, "Input valid"


class PredictionEngine:
    """Coordinate model predictions."""
    
    def __init__(self, model_dir: str = "models"):
        self.model_dir = model_dir
        self.stress_level_model = None
        self.stress_type_model = None
        self.preprocessor = None
        self.feature_names_level = None
        self.feature_names_type = None
        self._load_models()
    
    def _load_models(self):
        """Load trained models and preprocessors."""
        try:
            # Load stress level model
            self.stress_level_model = joblib.load(
                os.path.join(self.model_dir, "stress_level_rf.pkl")
            )
            
            # Load stress type model
            self.stress_type_model = joblib.load(
                os.path.join(self.model_dir, "stress_type_gb.pkl")
            )
            
            # Load preprocessor components
            self.label_encoders = joblib.load(
                os.path.join(self.model_dir, "label_encoders.pkl")
            )
            self.scaler = joblib.load(
                os.path.join(self.model_dir, "scaler.pkl")
            )
            
            # Load feature names for stress level model
            self.feature_names_level = joblib.load(
                os.path.join(self.model_dir, "feature_names_level.pkl")
            )
            
            # Load feature names for stress type model  
            self.feature_names_type = joblib.load(
                os.path.join(self.model_dir, "feature_names_type.pkl")
            )
            
            # Load continuous columns for scaling
            try:
                self.continuous_cols_level = joblib.load(
                    os.path.join(self.model_dir, "continuous_cols_level.pkl")
                )
            except:
                self.continuous_cols_level = []
            
            print(f"Models loaded successfully!")
            print(f"Stress level model expects {len(self.feature_names_level)} features")
            print(f"Stress type model expects {len(self.feature_names_type)} features")
        except Exception as e:
            print(f"Error loading models: {e}")
            raise
    
    def preprocess_input(self, user_data: Dict, feature_names: list, 
                               scale: bool = False) -> pd.DataFrame:
        """Preprocess user input for prediction."""
        # Create DataFrame from user input
        df = pd.DataFrame([user_data])
        
        # Ensure all expected features are present, fill missing with 0
        for feature in feature_names:
            if feature not in df.columns:
                df[feature] = 0
        
        # Reorder columns to match training
        df = df[feature_names]
        
        # Apply scaling if requested (for Stress Level model)
        if scale and self.scaler and self.continuous_cols_level:
            try:
                # Only scale the continuous columns the scaler was fit on
                df_scaled = df.copy()
                df_scaled[self.continuous_cols_level] = self.scaler.transform(df[self.continuous_cols_level])
                return df_scaled
            except Exception as e:
                print(f"Scaling error: {e}")
                return df
        
        return df
    
    def _map_d1_to_d2_features(self, user_data: Dict) -> Dict:
        """
        Map Dataset 1 (Stress Level) features to Dataset 2 (Stress Type) features.
        """
        # Improved mapping logic to be more sensitive
        anxiety = user_data.get('anxiety_level', 15)
        depression = user_data.get('depression', 15)
        sleep = user_data.get('sleep_quality', 3)
        study = user_data.get('study_load', 3)
        
        # Scale 0-30 to 1-5 for D2 (Dataset 2 uses roughly 1-5 scale)
        def scale_30_to_5(val):
            return max(1, min(5, (val / 6)))

        d2_data = {
            'Gender': 1,
            'Age': 20,
            'Study load': study,
            'Relationship with Professor': user_data.get('teacher_student_relationship', 3),
            'Study hours': study * 2, # Approximation
            'Peer Pressure': user_data.get('peer_pressure', 3),
            'Relationship with family': user_data.get('social_support', 3),
            'Relationship with Friends': user_data.get('social_support', 3),
            'Financial situation': 3,
            'Health issues': 2 if user_data.get('breathing_problem', 0) > 2 else 1,
            'Extracurricular activities': user_data.get('extracurricular_activities', 3),
            'Living in PG or Hostel?': 1,
            'Work pressure': study,
            'Self-harming thoughts': 1 if depression > 20 else 0,
            'Communication issues': 3 if user_data.get('social_support', 5) < 3 else 1,
            'Rapid heartbeat': max(1, user_data.get('breathing_problem', 0)),
            'Anxiety': scale_30_to_5(anxiety),
            'Depression': scale_30_to_5(depression),
            'Headaches': user_data.get('headache', 3),
            'Sleep problems': 5 - sleep,
            'Sweating': scale_30_to_5(anxiety),
            'Dizziness': 2 if anxiety > 20 else 1,
            'Lack of concentration': study,
            'Social isolation': 5 - user_data.get('social_support', 3),
            'Difficulty in making decisions': 3 if anxiety > 15 else 1,
            'Loss of interest': 3 if depression > 15 else 1,
            'Mood swings': 3 if depression > 15 else 1,
            'Hopelessness': 3 if depression > 20 else 1,
            'Feeling overwhelmed': study,
            'Feeling irritable': 3 if anxiety > 15 else 1,
            'Fatigue': 5 - sleep,
            'Have you gained/lost weight?': 1 if abs(15-depression) > 10 else 0
        }
        
        return d2_data
    
    def predict_stress_level(self, user_data: Dict) -> Tuple[int, np.ndarray]:
        """
        Predict stress level.
        """
        X = self.preprocess_input(user_data, self.feature_names_level, scale=True)
        prediction = self.stress_level_model.predict(X)[0]
        probabilities = self.stress_level_model.predict_proba(X)[0]
        return int(prediction), probabilities
    
    def predict_stress_type(self, user_data: Dict) -> Tuple[str, np.ndarray]:
        """
        Predict stress type.
        """
        d2_data = self._map_d1_to_d2_features(user_data)
        X = self.preprocess_input(d2_data, self.feature_names_type, scale=False)
        prediction = self.stress_type_model.predict(X)[0]
        probabilities = self.stress_type_model.predict_proba(X)[0]
        
        stress_types = ['Distress', 'Eustress', 'No Stress']
        predicted_type = stress_types[prediction] if prediction < len(stress_types) else 'Unknown'
        
        return predicted_type, probabilities


class ExplanationEngine:
    """Generate explanations using feature importance."""
    
    def __init__(self, model_dir: str = "models"):
        self.model_dir = model_dir
    
    def get_feature_importance(self, model, feature_names: List[str], 
                              top_n: int = 5) -> pd.DataFrame:
        """
        Extract feature importance from model.
        
        Returns:
            DataFrame with top N most important features
        """
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            return importance_df.head(top_n)
        else:
            return pd.DataFrame()
    
    def explain_prediction(self, model, user_data: Dict, 
                          feature_names: List[str], top_n: int = 5) -> Dict:
        """
        Generate explanation for a prediction.
        
        Returns:
            Dictionary with top contributing factors
        """
        importance_df = self.get_feature_importance(model, feature_names, top_n)
        
        explanations = []
        for _, row in importance_df.iterrows():
            feature = row['feature']
            importance = row['importance']
            
            # Get user's value for this feature
            user_value = user_data.get(feature, 'N/A')
            
            explanations.append({
                'factor': feature,
                'importance': float(importance),
                'user_value': user_value
            })
        
        return {
            'top_factors': explanations,
            'explanation_text': self._generate_explanation_text(explanations)
        }
    
    def _generate_explanation_text(self, explanations: List[Dict]) -> str:
        """Generate human-readable explanation text."""
        if not explanations:
            return "Unable to generate explanation."
        
        text = "Your stress is primarily influenced by:\n"
        for i, exp in enumerate(explanations, 1):
            factor = exp['factor'].replace('_', ' ').title()
            importance = exp['importance'] * 100
            text += f"{i}. {factor} (contributes {importance:.1f}%)\n"
        
        return text


class DiagnosticAgent:
    """Main diagnostic agent orchestrator."""
    
    def __init__(self, model_dir: str = "models"):
        self.validator = InputValidator()
        self.predictor = PredictionEngine(model_dir)
        self.explainer = ExplanationEngine(model_dir)
        
        # Import rules engine
        try:
            from .rules import RuleEngine
        except (ImportError, ValueError):
            try:
                from rules import RuleEngine
            except ImportError:
                from src.rules import RuleEngine
        
        self.rule_engine = RuleEngine()
    
    def diagnose(self, user_data: Dict) -> Dict:
        """
        Complete diagnostic pipeline.
        
        Returns:
            Comprehensive diagnostic report
        """
        # Step 1: Validate input
        is_valid, error_msg = self.validator.validate_input(user_data)
        if not is_valid:
            return {'error': error_msg}
        
        # Step 2: Predict stress level
        stress_level, level_proba = self.predictor.predict_stress_level(user_data)
        level_labels = ['Low', 'Medium', 'High']
        stress_level_label = level_labels[stress_level] if stress_level < len(level_labels) else 'Unknown'
        
        # Step 3: Predict stress type
        stress_type, type_proba = self.predictor.predict_stress_type(user_data)
        
        # Step 4: Generate explanations
        level_explanation = self.explainer.explain_prediction(
            self.predictor.stress_level_model,
            user_data,
            self.predictor.feature_names_level,
            top_n=5
        )
        
        # Step 5: Map factors to categories
        importance_df = pd.DataFrame(level_explanation['top_factors'])
        stress_factors = self.rule_engine.map_features_to_factors(
            importance_df.rename(columns={'factor': 'feature'}),
            threshold=0.05
        )
        
        # Step 6: Generate recommendations
        recommendations = self.rule_engine.get_recommendations(
            stress_factors,
            max_recommendations=5
        )
        
        # Step 7: Compile diagnostic report
        report = {
            'stress_level': {
                'prediction': stress_level_label,
                'confidence': float(level_proba[stress_level]),
                'probabilities': {
                    'Low': float(level_proba[0]),
                    'Medium': float(level_proba[1]) if len(level_proba) > 1 else 0.0,
                    'High': float(level_proba[2]) if len(level_proba) > 2 else 0.0,
                }
            },
            'stress_type': {
                'prediction': stress_type,
                'confidence': float(max(type_proba)),
            },
            'contributing_factors': level_explanation['top_factors'],
            'explanation': level_explanation['explanation_text'],
            'recommendations': recommendations,
            'stress_factor_categories': stress_factors
        }
        
        return report
    
    def format_report(self, report: Dict) -> str:
        """Format diagnostic report as readable text."""
        if 'error' in report:
            return f"Error: {report['error']}"
        
        text = "="*80 + "\n"
        text += "STUDENT STRESS DIAGNOSTIC REPORT\n"
        text += "="*80 + "\n\n"
        
        # Stress Level
        text += f"STRESS LEVEL: {report['stress_level']['prediction']}\n"
        text += f"Confidence: {report['stress_level']['confidence']*100:.1f}%\n\n"
        
        # Stress Type
        text += f"STRESS TYPE: {report['stress_type']['prediction']}\n"
        text += f"Confidence: {report['stress_type']['confidence']*100:.1f}%\n\n"
        
        # Contributing Factors
        text += "TOP CONTRIBUTING FACTORS:\n"
        text += report['explanation'] + "\n"
        
        # Recommendations
        text += "PERSONALIZED RECOMMENDATIONS:\n"
        for i, rec in enumerate(report['recommendations'], 1):
            text += f"{i}. {rec}\n"
        
        text += "\n" + "="*80
        
        return text


if __name__ == "__main__":
    # Test diagnostic agent
    agent = DiagnosticAgent()
    
    # Sample user data
    test_data = {
        'anxiety_level': 18,
        'self_esteem': 12,
        'mental_health_history': 1,
        'depression': 15,
        'headache': 4,
        'blood_pressure': 3,
        'sleep_quality': 1,
        'breathing_problem': 3,
        'noise_level': 4,
        'living_conditions': 2,
        'safety': 2,
        'basic_needs': 2,
        'academic_performance': 2,
        'study_load': 4,
        'teacher_student_relationship': 1,
        'future_career_concerns': 4,
        'social_support': 1,
        'peer_pressure': 4,
        'extracurricular_activities': 4,
        'bullying': 5,
    }
    
    # Run diagnosis
    report = agent.diagnose(test_data)
    
    # Print formatted report
    print(agent.format_report(report))
