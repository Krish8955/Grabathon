"""
Streamlit Utility Functions
==========================

Utility functions for the Project Nova Streamlit application.
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def load_demo_data():
    """Load demo data from the provided CSV file (1000 random rows)"""
    try:
        demo_file_path = "/Users/vasunandan/Desktop/grabathon/nova_unlabeled.csv"
        # Load the full dataset first
        df_full = pd.read_csv(demo_file_path)
        
        # Randomly sample 1000 rows
        if len(df_full) > 1000:
            df = df_full.sample(n=1000, random_state=42).reset_index(drop=True)
            st.info(f"📊 Loaded 1,000 random rows from {len(df_full):,} total records")
        else:
            df = df_full
            st.info(f"📊 Loaded all {len(df):,} records (less than 1,000)")
        
        return df
    except Exception as e:
        st.error(f"Error loading demo data: {str(e)}")
        return None

def initialize_session_state():
    """Initialize session state variables"""
    if 'pipeline_state' not in st.session_state:
        st.session_state.pipeline_state = {
            'data_loaded': False,
            'qa_completed': False,
            'features_engineered': False,
            'models_trained': False,
            'fairness_applied': False,
            'results_generated': False
        }

    if 'data' not in st.session_state:
        st.session_state.data = {}

def get_custom_css():
    """Get custom CSS for the application"""
    return """
    <style>
        .main-header {
            font-size: 3rem;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 2rem;
            background: linear-gradient(90deg, #1f77b4, #ff7f0e);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }
        .section-header {
            font-size: 2rem;
            color: #ff7f0e;
            border-bottom: 3px solid #ff7f0e;
            padding-bottom: 0.5rem;
            margin: 2rem 0 1rem 0;
            background: linear-gradient(90deg, #ff7f0e, #2ca02c);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }
        .metric-card {
            background: linear-gradient(135deg, #f0f2f6, #e8f4fd);
            padding: 1.5rem;
            border-radius: 1rem;
            border-left: 5px solid #1f77b4;
            margin: 0.5rem 0;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            transition: transform 0.2s;
        }
        .metric-card:hover {
            transform: translateY(-2px);
        }
        .success-box {
            background: linear-gradient(135deg, #d4edda, #c3e6cb);
            border: 2px solid #28a745;
            border-radius: 0.5rem;
            padding: 1rem;
            margin: 1rem 0;
            box-shadow: 0 2px 4px rgba(40, 167, 69, 0.2);
        }
        .warning-box {
            background: linear-gradient(135deg, #fff3cd, #ffeaa7);
            border: 2px solid #ffc107;
            border-radius: 0.5rem;
            padding: 1rem;
            margin: 1rem 0;
            box-shadow: 0 2px 4px rgba(255, 193, 7, 0.2);
        }
        .error-box {
            background: linear-gradient(135deg, #f8d7da, #f5c6cb);
            border: 2px solid #dc3545;
            border-radius: 0.5rem;
            padding: 1rem;
            margin: 1rem 0;
            box-shadow: 0 2px 4px rgba(220, 53, 69, 0.2);
        }
        .info-box {
            background: linear-gradient(135deg, #d1ecf1, #bee5eb);
            border: 2px solid #17a2b8;
            border-radius: 0.5rem;
            padding: 1rem;
            margin: 1rem 0;
            box-shadow: 0 2px 4px rgba(23, 162, 184, 0.2);
        }
        .stProgress > div > div > div > div {
            background: linear-gradient(90deg, #1f77b4, #ff7f0e);
        }
        .stButton > button {
            background: linear-gradient(90deg, #1f77b4, #ff7f0e);
            color: white;
            border: none;
            border-radius: 0.5rem;
            padding: 0.5rem 1rem;
            font-weight: bold;
            transition: all 0.3s;
        }
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        }
        .sidebar .sidebar-content {
            background: linear-gradient(180deg, #f8f9fa, #e9ecef);
        }
    </style>
    """

def display_header():
    """Display the main application header"""
    st.markdown('<h1 class="main-header">🚀 Project Nova - NovaScore Pipeline</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem;">
        <p style="font-size: 1.2rem; color: #666;">
            Comprehensive credit scoring pipeline with advanced fairness framework
        </p>
    </div>
    """, unsafe_allow_html=True)

def display_sidebar():
    """Display the sidebar with pipeline status"""
    st.sidebar.title("🎛️ Pipeline Control")
    st.sidebar.markdown("---")
    
    # Pipeline status
    st.sidebar.subheader("📊 Pipeline Status")
    for step, status in st.session_state.pipeline_state.items():
        icon = "✅" if status else "⏳"
        st.sidebar.write(f"{icon} {step.replace('_', ' ').title()}")
    
    st.sidebar.markdown("---")

def create_tabs():
    """Create the main application tabs"""
    return st.tabs([
        "📁 Data Upload", 
        "🔍 Quality Assurance", 
        "🔧 Feature Engineering", 
        "🤖 Model Training", 
        "⚖️ Fairness Analysis", 
        "📊 Results"
    ])

def display_metric_cards(metrics, columns=4):
    """Display metrics in a grid layout"""
    cols = st.columns(columns)
    for i, (title, value) in enumerate(metrics.items()):
        with cols[i % columns]:
            st.metric(title, value)

def display_dataframe_with_style(df, title=None, use_container_width=True):
    """Display a dataframe with optional title and styling"""
    if title:
        st.write(f"**{title}**")
    st.dataframe(df, use_container_width=use_container_width)

def display_success_message(message):
    """Display a success message with styling"""
    st.markdown(f"""
    <div class="success-box">
        <h4>✅ {message}</h4>
    </div>
    """, unsafe_allow_html=True)

def display_warning_message(message):
    """Display a warning message with styling"""
    st.markdown(f"""
    <div class="warning-box">
        <h4>⚠️ {message}</h4>
    </div>
    """, unsafe_allow_html=True)

def display_error_message(message):
    """Display an error message with styling"""
    st.markdown(f"""
    <div class="error-box">
        <h4>❌ {message}</h4>
    </div>
    """, unsafe_allow_html=True)

def display_info_message(message):
    """Display an info message with styling"""
    st.markdown(f"""
    <div class="info-box">
        <h4>ℹ️ {message}</h4>
    </div>
    """, unsafe_allow_html=True)

def create_progress_tracker():
    """Create a progress tracker for long-running operations"""
    progress_bar = st.progress(0)
    status_text = st.empty()
    return progress_bar, status_text

def update_progress(progress_bar, status_text, progress, message):
    """Update progress bar and status text"""
    progress_bar.progress(progress)
    status_text.text(message)

def display_section_header(title, icon=""):
    """Display a section header with icon"""
    st.markdown(f'<h2 class="section-header">{icon} {title}</h2>', unsafe_allow_html=True)
