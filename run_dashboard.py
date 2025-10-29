#!/usr/bin/env python3
"""
Launch script for the Customer Churn Prediction Streamlit Dashboard
==================================================================

This script launches the Streamlit dashboard for customer churn prediction.
"""

import subprocess
import sys
from pathlib import Path

def main():
    """Launch the Streamlit dashboard."""
    
    print("🚀 Launching Customer Churn Prediction Dashboard...")
    print("=" * 60)
    
    # Check if app.py exists
    app_path = Path("app.py")
    if not app_path.exists():
        print("❌ Error: app.py not found in current directory")
        print("Please run this script from the project root directory")
        sys.exit(1)
    
    # Check if model exists
    model_path = Path("models/final_model_package.joblib")
    if not model_path.exists():
        print("⚠️  Warning: Trained model not found!")
        print("The dashboard will show an error until you train the model.")
        print("To train the model, run: python main.py")
        print()
        
        response = input("Continue launching dashboard anyway? (y/n): ")
        if response.lower() != 'y':
            print("Cancelled.")
            sys.exit(0)
    
    try:
        print("📊 Starting Streamlit dashboard...")
        print("🌐 The dashboard will open in your default web browser")
        print("🔗 URL: http://localhost:8501")
        print()
        print("💡 Tips:")
        print("   - Use Ctrl+C to stop the dashboard")
        print("   - The dashboard will auto-reload when you modify app.py")
        print("   - Check the terminal for any error messages")
        print()
        
        # Launch Streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.headless", "false",
            "--server.port", "8501",
            "--browser.gatherUsageStats", "false"
        ], check=True)
        
    except KeyboardInterrupt:
        print("\n🛑 Dashboard stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error launching dashboard: {e}")
        print("Make sure Streamlit is installed: pip install streamlit")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()