# Entry point wrapper for Streamlit Cloud deployment compatibility
import os
import sys

# Add root directory to sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

# Execute Overview.py logic
import Overview
