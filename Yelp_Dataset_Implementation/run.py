"""
Restaurant Recommendation System - Main Entry Point
Context-Aware Recommender with LLM Chatbot Integration
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from api.app import app

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8080)
