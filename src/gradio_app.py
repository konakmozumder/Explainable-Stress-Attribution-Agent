"""
Gradio application for Stress XAI System
Interactive web interface for stress prediction with explanations
Uses the best performing model automatically
"""

import gradio as gr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Dict
import os
import sys
import json

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import ALL_FEATURES, DOMAIN_MAPPING
from src.model_training import load_model
from src.explainability import explain_prediction
from src.data_preprocessing import load_data, clean_data


# Load best model
print("Loading best model...")
with open("models/best_model.json", 'r') as f:
    best_model_info = json.load(f)

model = load_model(best_model_info['filename'])
model_name = best_model_info['name']
model_type = 'ebm' if model_name == 'EBM' else ('rf' if model_name == 'RandomForest' else 'xgb')

print(f"✓ {model_name} model loaded (Accuracy: {best_model_info['accuracy']:.2%})")

# Load background data for SHAP (needed for tree-based models)
print("Loading background data for SHAP...")
df = load_data()
df_clean = clean_data(df)
X_background = df_clean[ALL_FEATURES].sample(n=min(100, len(df_clean)), random_state=42)
print(f"✓ Background data loaded ({len(X_background)} samples)")


# Feature descriptions and ranges
FEATURE_INFO = {
    # Psychological Domain
    'anxiety_level': {
        'label': 'Anxiety Level',
        'range': (0, 21),
        'description': 'GAD-7 score: 0-4=Minimal, 5-9=Mild, 10-14=Moderate, 15-21=Severe'
    },
    'depression': {
        'label': 'Depression Level',
        'range': (0, 27),
        'description': 'PHQ-9 score: 0-4=None, 5-9=Mild, 10-14=Moderate, 15-19=Moderately Severe, 20-27=Severe'
    },
    'self_esteem': {
        'label': 'Self-Esteem',
        'range': (0, 30),
        'description': 'Rosenberg scale: 0-15=Low, 16-25=Normal, 26-30=High (higher is better)'
    },
    'mental_health_history': {
        'label': 'Mental Health History',
        'range': (0, 1),
        'description': '0 = No previous mental health issues, 1 = Has history'
    },
    
    # Physiological Domain
    'headache': {
        'label': 'Headache Frequency',
        'range': (0, 5),
        'description': '0=Never, 1=Rarely, 2=Sometimes, 3=Often, 4=Very Often, 5=Always'
    },
    'blood_pressure': {
        'label': 'Blood Pressure Issues',
        'range': (0, 5),
        'description': '0=Normal, 1=Slightly Elevated, 2=Elevated, 3=High, 4=Very High, 5=Critical'
    },
    'sleep_quality': {
        'label': 'Sleep Quality',
        'range': (0, 5),
        'description': '0=Excellent, 1=Good, 2=Fair, 3=Poor, 4=Very Poor, 5=Terrible'
    },
    'breathing_problem': {
        'label': 'Breathing Problems',
        'range': (0, 5),
        'description': '0=None, 1=Mild, 2=Moderate, 3=Significant, 4=Severe, 5=Critical'
    },
    
    # Academic Domain
    'study_load': {
        'label': 'Study Load/Workload',
        'range': (0, 5),
        'description': '0=Very Light, 1=Light, 2=Moderate, 3=Heavy, 4=Very Heavy, 5=Overwhelming'
    },
    'academic_performance': {
        'label': 'Academic Performance Satisfaction',
        'range': (0, 5),
        'description': '0=Very Satisfied, 1=Satisfied, 2=Neutral, 3=Dissatisfied, 4=Very Dissatisfied, 5=Extremely Dissatisfied'
    },
    'teacher_student_relationship': {
        'label': 'Teacher-Student Relationship',
        'range': (0, 5),
        'description': '0=Excellent, 1=Good, 2=Fair, 3=Poor, 4=Very Poor, 5=Terrible'
    },
    
    # Social Domain
    'peer_pressure': {
        'label': 'Peer Pressure',
        'range': (0, 5),
        'description': '0=None, 1=Minimal, 2=Moderate, 3=High, 4=Very High, 5=Extreme'
    },
    'bullying': {
        'label': 'Bullying Experience',
        'range': (0, 5),
        'description': '0=Never, 1=Rarely, 2=Sometimes, 3=Often, 4=Very Often, 5=Constantly'
    },
    'social_support': {
        'label': 'Social Support',
        'range': (0, 5),
        'description': '0=Excellent, 1=Good, 2=Fair, 3=Poor, 4=Very Poor, 5=None'
    },
    
    # Environmental Domain
    'noise_level': {
        'label': 'Environmental Noise',
        'range': (0, 5),
        'description': '0=Very Quiet, 1=Quiet, 2=Moderate, 3=Noisy, 4=Very Noisy, 5=Extremely Noisy'
    },
    'living_conditions': {
        'label': 'Living Conditions',
        'range': (0, 5),
        'description': '0=Excellent, 1=Good, 2=Fair, 3=Poor, 4=Very Poor, 5=Terrible'
    },
    'safety': {
        'label': 'Safety Concerns',
        'range': (0, 5),
        'description': '0=Very Safe, 1=Safe, 2=Somewhat Safe, 3=Unsafe, 4=Very Unsafe, 5=Extremely Unsafe'
    },
    'basic_needs': {
        'label': 'Basic Needs Met',
        'range': (0, 5),
        'description': '0=Fully Met, 1=Mostly Met, 2=Partially Met, 3=Barely Met, 4=Not Met, 5=Severely Lacking'
    }
}


def create_feature_inputs():
    """Create Gradio input components for all features with detailed descriptions"""
    inputs = []
    
    # Group features by domain for better UX
    for domain, features in DOMAIN_MAPPING.items():
        with gr.Group():
            gr.Markdown(f"### {domain} Factors")
            for feature in features:
                info = FEATURE_INFO[feature]
                min_val, max_val = info['range']
                
                slider = gr.Slider(
                    minimum=min_val,
                    maximum=max_val,
                    value=min_val,  # Start at minimum (best case)
                    step=1,
                    label=info['label'],
                    info=info['description']
                )
                inputs.append(slider)
    
    return inputs


def create_pie_chart(domain_percentages: Dict[str, float]) -> plt.Figure:
    """
    Create pie chart visualization of domain contributions
    
    Args:
        domain_percentages: Dictionary of domain contribution percentages
        
    Returns:
        Matplotlib figure
    """
    plt.close('all')  # Close previous figures to prevent memory leak
    fig, ax = plt.subplots(figsize=(10, 7))
    
    domains = list(domain_percentages.keys())
    percentages = list(domain_percentages.values())
    
    # Color scheme - vibrant and distinct
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
    
    # Create pie chart with better styling
    wedges, texts, autotexts = ax.pie(
        percentages,
        labels=domains,
        autopct='%1.1f%%',
        startangle=90,
        colors=colors,
        textprops={'fontsize': 13, 'weight': 'bold'},
        explode=[0.05] * len(domains)  # Slightly separate slices
    )
    
    # Enhance text
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontsize(12)
        autotext.set_weight('bold')
    
    ax.set_title('Stress Contribution by Life Domain', fontsize=16, weight='bold', pad=20)
    
    plt.tight_layout()
    return fig


def create_feature_importance_chart(feature_contributions: Dict[str, float]) -> plt.Figure:
    """
    Create horizontal bar chart of top contributing features
    
    Args:
        feature_contributions: Dictionary of feature contributions
        
    Returns:
        Matplotlib figure
    """
    # Get top 10 features by absolute contribution
    sorted_features = sorted(feature_contributions.items(), 
                            key=lambda x: abs(x[1]), 
                            reverse=True)[:10]
    
    features = [FEATURE_INFO[f]['label'] for f, _ in sorted_features]
    values = [v for _, v in sorted_features]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create horizontal bar chart
    colors = ['#FF6B6B' if v > 0 else '#4ECDC4' for v in values]
    bars = ax.barh(features, values, color=colors, alpha=0.8)
    
    ax.set_xlabel('Contribution Score', fontsize=12, weight='bold')
    ax.set_title('Top 10 Contributing Features', fontsize=14, weight='bold', pad=15)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    return fig


def predict_stress(*feature_values) -> Tuple[str, plt.Figure, plt.Figure, str, str]:
    """
    Make prediction and generate comprehensive explanation
    
    Args:
        *feature_values: Variable number of feature values from Gradio inputs
        
    Returns:
        Tuple of (prediction text, pie chart, feature chart, explanation text, stats text)
    """
    try:
        # Create DataFrame from inputs
        X = pd.DataFrame([feature_values], columns=ALL_FEATURES)
        
        # Get explanation with background data for SHAP
        result = explain_prediction(model, X, model_type=model_type, X_background=X_background)
        
        # Format prediction with emoji and color
        stress_labels = {
            0: "😌 No Stress Detected",
            1: "😐 Moderate Stress Level",
            2: "😰 High Stress Level"
        }
        prediction_text = stress_labels.get(result['prediction'], f"Stress Level {result['prediction']}")
        
        # Create visualizations
        pie_chart = create_pie_chart(result['domain_percentages'])
        feature_chart = create_feature_importance_chart(result['feature_contributions'])
        
        # Get explanation text
        explanation = result['explanation_text']
        
        # Create statistics summary
        stats = f"""### 📊 Prediction Statistics
        
**Model Used:** {model_name}  
**Model Accuracy:** {best_model_info['accuracy']:.2%}  
**Prediction Confidence:** Based on {model_name} with SHAP explanations

**Domain Breakdown:**
"""
        for domain, percentage in sorted(result['domain_percentages'].items(), 
                                        key=lambda x: x[1], reverse=True):
            bar_length = int(percentage / 5)
            bar = "█" * bar_length
            stats += f"\n- **{domain}**: {percentage:.1f}% {bar}"
        
        return prediction_text, pie_chart, feature_chart, explanation, stats
        
    except Exception as e:
        error_msg = f"Error during prediction: {str(e)}"
        print(error_msg)
        import traceback
        traceback.print_exc()
        return error_msg, None, None, error_msg, error_msg


# Example inputs for quick testing
# Order matches ALL_FEATURES:
# 0: anxiety_level, 1: depression, 2: self_esteem, 3: mental_health_history
# 4: headache, 5: blood_pressure, 6: breathing_problem, 7: sleep_quality
# 8: study_load, 9: academic_performance, 10: teacher_student_relationship
# 11: peer_pressure, 12: bullying, 13: social_support
# 14: noise_level, 15: living_conditions, 16: safety, 17: basic_needs
EXAMPLES = [
    # Low Stress Example
    [5, 2, 28, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1],
    # Moderate Stress Example
    [12, 10, 15, 0, 2, 2, 2, 2, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2],
    # High Stress Example
    [20, 18, 5, 1, 4, 4, 4, 4, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4]
]


def create_app():
    """Create and configure Gradio application"""
    
    with gr.Blocks(title="Stress XAI System") as app:
        gr.Markdown(
            f"""
            # 🧠 Explainable Stress Attribution System
            
            This system predicts stress levels and explains **which life domains contribute most** to your stress.
            
            **Current Model:** {model_name} (Accuracy: {best_model_info['accuracy']:.2%})
            
            ### How to use:
            1. Adjust the sliders below based on your current situation (hover over ⓘ for detailed descriptions)
            2. Click "Analyze My Stress Level" to get comprehensive results
            3. Review domain breakdowns, feature importance, and personalized recommendations
            
            ---
            """
        )
        
        # Create input components
        with gr.Row():
            with gr.Column(scale=2):
                gr.Markdown("## 📊 Input Your Information")
                gr.Markdown("*Adjust each slider according to your current situation. Hover over the ⓘ icon for detailed descriptions.*")
                feature_inputs = create_feature_inputs()
                
                predict_btn = gr.Button("🔮 Analyze My Stress Level", variant="primary", size="lg")
                
                # Add example inputs
                gr.Markdown("### 📋 Quick Test Examples")
                gr.Examples(
                    examples=EXAMPLES,
                    inputs=feature_inputs,
                    label="Click an example to load values",
                    examples_per_page=3
                )
                
                gr.Markdown("""
                ---
                **Privacy Note:** All analysis is performed locally. No data is stored or transmitted.
                """)
        
        # Create output components
        with gr.Row():
            with gr.Column(scale=3):
                gr.Markdown("## 📈 Analysis Results")
                
                prediction_output = gr.Textbox(
                    label="Predicted Stress Level",
                    interactive=False,
                    lines=1,
                    show_label=True
                )
                
                with gr.Row():
                    pie_chart_output = gr.Plot(label="Domain Contribution Breakdown")
                    feature_chart_output = gr.Plot(label="Top Contributing Features")
                
                with gr.Row():
                    with gr.Column():
                        explanation_output = gr.Markdown(label="Detailed Explanation")
                    with gr.Column():
                        stats_output = gr.Markdown(label="Statistics")
        
        # Connect button to prediction function
        predict_btn.click(
            fn=predict_stress,
            inputs=feature_inputs,
            outputs=[prediction_output, pie_chart_output, feature_chart_output, 
                    explanation_output, stats_output]
        )
        
        gr.Markdown(
            f"""
            ---
            ### About the System
            
            This system uses **{model_name}** with SHAP (SHapley Additive exPlanations) to provide 
            faithful, interpretable explanations for stress predictions.
            
            **Domains Analyzed:**
            - 🧠 **Psychological**: Anxiety, depression, self-esteem, mental health history
            - 💪 **Physiological**: Headache, blood pressure, breathing, sleep quality
            - 📚 **Academic**: Study load, performance, teacher relationships
            - 👥 **Social**: Peer pressure, bullying, social support
            - 🏠 **Environmental**: Noise, living conditions, safety, basic needs
            
            **Model Performance:**
            - Accuracy: {best_model_info['accuracy']:.2%}
            - Precision: {best_model_info['precision']:.2%}
            - Recall: {best_model_info['recall']:.2%}
            - F1 Score: {best_model_info['f1']:.2%}
            """
        )
    
    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(
        share=False, 
        server_name="0.0.0.0", 
        server_port=7860,
        show_error=True
    )
