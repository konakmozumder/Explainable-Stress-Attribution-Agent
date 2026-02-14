"""
Main entry point for Stress XAI System
Launches the Gradio web application
"""

import os
import sys

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.gradio_app import create_app
import gradio as gr


def main():
    """Launch the Gradio application"""
    print("\n" + "="*80)
    print("STRESS XAI SYSTEM - GRADIO APPLICATION")
    print("="*80 + "\n")
    
    print("Starting Gradio web interface...")
    print("The application will be available at: http://localhost:7860")
    print("Press Ctrl+C to stop the server\n")
    
    app = create_app()
    app.launch(
        share=False,
        show_error=True
    )


if __name__ == "__main__":
    main()
