"""
Gradio Deployment Interface for Student Stress Diagnostic Agent

Interactive web application for stress diagnosis and recommendations.
"""

import gradio as gr
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from agent import DiagnosticAgent


class GradioApp:
    """Gradio application wrapper."""
    
    def __init__(self, model_dir: str = "models"):
        self.agent = DiagnosticAgent(model_dir)
    
    def predict_and_explain(self, anxiety_level, self_esteem, mental_health_history,
                           depression, headache, blood_pressure, sleep_quality,
                           breathing_problem, noise_level, living_conditions,
                           safety, basic_needs, academic_performance, study_load,
                           teacher_student_relationship, future_career_concerns,
                           social_support, peer_pressure, extracurricular_activities,
                           bullying):
        """
        Process user input and return diagnostic report.
        """
        # Prepare user data
        user_data = {
            'anxiety_level': anxiety_level,
            'self_esteem': self_esteem,
            'mental_health_history': mental_health_history,
            'depression': depression,
            'headache': headache,
            'blood_pressure': blood_pressure,
            'sleep_quality': sleep_quality,
            'breathing_problem': breathing_problem,
            'noise_level': noise_level,
            'living_conditions': living_conditions,
            'safety': safety,
            'basic_needs': basic_needs,
            'academic_performance': academic_performance,
            'study_load': study_load,
            'teacher_student_relationship': teacher_student_relationship,
            'future_career_concerns': future_career_concerns,
            'social_support': social_support,
            'peer_pressure': peer_pressure,
            'extracurricular_activities': extracurricular_activities,
            'bullying': bullying,
        }
        
        # Run diagnosis
        report = self.agent.diagnose(user_data)
        
        if 'error' in report:
            return f"Error: {report['error']}", "", "", ""
        
        # Format outputs
        stress_level_output = f"""
### Stress Level: **{report['stress_level']['prediction']}**
**Confidence:** {report['stress_level']['confidence']*100:.1f}%

**Probability Distribution:**
- Low: {report['stress_level']['probabilities']['Low']*100:.1f}%
- Medium: {report['stress_level']['probabilities']['Medium']*100:.1f}%
- High: {report['stress_level']['probabilities']['High']*100:.1f}%
"""
        
        stress_type_output = f"""
### Stress Type: **{report['stress_type']['prediction']}**
**Confidence:** {report['stress_type']['confidence']*100:.1f}%

**Type Descriptions:**
- **Eustress**: Positive stress that motivates and enhances performance
- **Distress**: Negative stress that causes anxiety and impairs well-being
- **No Stress**: Currently experiencing minimal to no stress
"""
        
        factors_output = "### Top Contributing Factors:\n\n"
        for i, factor in enumerate(report['contributing_factors'], 1):
            factor_name = factor['factor'].replace('_', ' ').title()
            importance = factor['importance'] * 100
            factors_output += f"{i}. **{factor_name}** - Contributes {importance:.1f}%\n"
        
        recommendations_output = "### Personalized Recommendations:\n\n"
        for i, rec in enumerate(report['recommendations'], 1):
            recommendations_output += f"{i}. {rec}\n\n"
        
        return stress_level_output, stress_type_output, factors_output, recommendations_output
    
    def create_interface(self):
        """Create Gradio interface."""
        with gr.Blocks(title="Student Stress Diagnostic Agent", theme=gr.themes.Soft()) as demo:
            gr.Markdown("""
            # 🎓 Student Stress Diagnostic Agent
            
            A hybrid ML + rule-based system that predicts stress levels, explains contributing factors, 
            and provides evidence-based recommendations.
            
            ### How to use:
            1. Adjust the sliders and radio buttons below to reflect your current state
            2. Click "Diagnose" to get your personalized stress assessment
            3. Review your results and recommendations
            """)
            
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### 📊 Psychological Factors")
                    anxiety_level = gr.Slider(0, 30, value=10, step=1, label="Anxiety Level (0-30)")
                    self_esteem = gr.Slider(0, 30, value=15, step=1, label="Self-Esteem (0-30)")
                    depression = gr.Slider(0, 30, value=10, step=1, label="Depression Level (0-30)")
                    mental_health_history = gr.Radio([0, 1], value=0, label="Mental Health History (0=No, 1=Yes)")
                    
                    gr.Markdown("### 🏥 Physical Symptoms")
                    headache = gr.Slider(0, 5, value=2, step=1, label="Headache Frequency (0-5)")
                    blood_pressure = gr.Slider(1, 3, value=2, step=1, label="Blood Pressure (1=Low, 2=Normal, 3=High)")
                    sleep_quality = gr.Slider(0, 5, value=3, step=1, label="Sleep Quality (0=Poor, 5=Excellent)")
                    breathing_problem = gr.Slider(0, 5, value=1, step=1, label="Breathing Problems (0-5)")
                    
                    gr.Markdown("### 🏠 Environmental Factors")
                    noise_level = gr.Slider(0, 5, value=2, step=1, label="Noise Level (0-5)")
                    living_conditions = gr.Slider(1, 5, value=3, step=1, label="Living Conditions (1=Poor, 5=Excellent)")
                    safety = gr.Slider(1, 5, value=3, step=1, label="Safety Level (1=Unsafe, 5=Very Safe)")
                    basic_needs = gr.Slider(0, 5, value=3, step=1, label="Basic Needs Met (0-5)")
                
                with gr.Column():
                    gr.Markdown("### 📚 Academic Factors")
                    academic_performance = gr.Slider(1, 5, value=3, step=1, label="Academic Performance (1=Poor, 5=Excellent)")
                    study_load = gr.Slider(0, 5, value=3, step=1, label="Study Load (0=Light, 5=Heavy)")
                    teacher_student_relationship = gr.Slider(1, 5, value=3, step=1, label="Teacher-Student Relationship (1=Poor, 5=Excellent)")
                    future_career_concerns = gr.Slider(1, 5, value=3, step=1, label="Future Career Concerns (1=Low, 5=High)")
                    
                    gr.Markdown("### 👥 Social Factors")
                    social_support = gr.Slider(0, 5, value=3, step=1, label="Social Support (0=None, 5=Strong)")
                    peer_pressure = gr.Slider(1, 5, value=2, step=1, label="Peer Pressure (1=Low, 5=High)")
                    extracurricular_activities = gr.Slider(0, 5, value=2, step=1, label="Extracurricular Activities (0-5)")
                    bullying = gr.Slider(1, 5, value=1, step=1, label="Bullying Experience (1=None, 5=Severe)")
            
            diagnose_btn = gr.Button("🔍 Diagnose", variant="primary", size="lg")
            
            gr.Markdown("---")
            gr.Markdown("## 📋 Diagnostic Results")
            
            with gr.Row():
                with gr.Column():
                    stress_level_output = gr.Markdown(label="Stress Level")
                with gr.Column():
                    stress_type_output = gr.Markdown(label="Stress Type")
            
            with gr.Row():
                with gr.Column():
                    factors_output = gr.Markdown(label="Contributing Factors")
                with gr.Column():
                    recommendations_output = gr.Markdown(label="Recommendations")
            
            # Connect button to function
            diagnose_btn.click(
                fn=self.predict_and_explain,
                inputs=[
                    anxiety_level, self_esteem, mental_health_history,
                    depression, headache, blood_pressure, sleep_quality,
                    breathing_problem, noise_level, living_conditions,
                    safety, basic_needs, academic_performance, study_load,
                    teacher_student_relationship, future_career_concerns,
                    social_support, peer_pressure, extracurricular_activities,
                    bullying
                ],
                outputs=[stress_level_output, stress_type_output, factors_output, recommendations_output]
            )
            
            gr.Markdown("""
            ---
            ### ℹ️ About
            This system uses:
            - **RandomForest** for stress level prediction
            - **GradientBoosting** for stress type classification
            - **Feature Importance** for explanation
            - **Rule-Based Engine** for personalized recommendations
            
            **Note:** This tool is for educational purposes only and should not replace professional medical advice.
            """)
        
        return demo
    
    def launch(self, share: bool = False):
        """Launch Gradio app."""
        demo = self.create_interface()
        demo.launch(share=share)


if __name__ == "__main__":
    # Launch app
    app = GradioApp(model_dir="../models")
    app.launch(share=False)
