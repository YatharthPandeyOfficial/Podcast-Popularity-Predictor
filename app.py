"""
Podcast Popularity Predictor - Streamlit App
Frontend application for predicting podcast popularity.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
from scipy.sparse import hstack

# Page configuration
st.set_page_config(
    page_title="Podcast Popularity Predictor",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Initialize session state for login
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False

@st.cache_resource
def load_models():
    """Load trained models and vectorizers."""
    try:
        clf_model = joblib.load('model_classification.pkl')
        reg_model = joblib.load('model_regression.pkl')
        vectorizer = joblib.load('vectorizer.pkl')
        try:
            title_vectorizer = joblib.load('title_vectorizer.pkl')
        except:
            title_vectorizer = None
        numerical_features = joblib.load('numerical_features.pkl')
        try:
            use_xgboost = joblib.load('use_xgboost.pkl')
        except:
            use_xgboost = False
        try:
            label_encoder = joblib.load('label_encoder.pkl')
        except:
            label_encoder = None
        return clf_model, reg_model, vectorizer, title_vectorizer, numerical_features, use_xgboost, label_encoder
    except FileNotFoundError as e:
        st.error(f"Model files not found. Please run 'python train_model.py' first.")
        st.stop()

def preprocess_text(text):
    """Clean and preprocess text data."""
    if pd.isna(text) or text == "":
        return ""
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

def extract_numerical_features(title, description, combined_text):
    """Extract comprehensive numerical features from text."""
    title_length = len(title) if title else 0
    description_length = len(description) if description else 0
    combined_length = len(combined_text)
    title_word_count = len(title.split()) if title else 0
    description_word_count = len(description.split()) if description else 0
    combined_word_count = len(combined_text.split())
    
    # Sentence count
    description_sentence_count = len(re.split(r'[.!?]+', description or '')) - 1
    
    # Expanded keyword lists
    keywords_high = [
        'expert', 'leader', 'leaders', 'insightful', 'inspiring', 'motivational', 
        'amazing', 'deep', 'practical', 'trends', 'interviews', 'interview',
        'tips', 'tools', 'stories', 'professional', 'professionals', 'real stories',
        'featuring guests', 'guest interview', 'expert interview', 'shapes daily life',
        'subscribe', 'don\'t miss', 'perfect for', 'latest', 'essential ideas'
    ]
    keywords_low = [
        'short', 'quick', 'brief', 'mini-series', 'weekly', 'hour', 'sessions',
        'cast', 'show', 'podcast', 'explained', 'simple', 'basic', 'basics'
    ]
    keywords_action = [
        'perfect for your commute', 'subscribe for more', 'new episodes every week',
        'don\'t miss', 'season finale', 'special episode', 'live q&a', 'guest interview'
    ]
    topics = [
        'ai', 'technology', 'science', 'health', 'education', 'business', 'startup',
        'music', 'sports', 'comedy', 'movies', 'travel', 'food', 'fitness',
        'design', 'parenting', 'relationships', 'mindfulness', 'religion', 'history', 'economy'
    ]
    
    high_keywords = sum(1 for keyword in keywords_high if keyword in combined_text)
    low_keywords = sum(1 for keyword in keywords_low if keyword in combined_text)
    action_keywords = sum(1 for keyword in keywords_action if keyword in combined_text)
    topic_diversity = sum(1 for topic in topics if topic in combined_text)
    
    high_keyword_density = high_keywords / (combined_word_count + 1)
    low_keyword_density = low_keywords / (combined_word_count + 1)
    
    has_featuring_guests = 1 if 'featuring guests' in combined_text or 'guest' in combined_text else 0
    has_trends_tools = 1 if 'trends' in combined_text and 'tools' in combined_text else 0
    has_professional = 1 if 'professional' in combined_text or 'professionals' in combined_text else 0
    has_subscribe = 1 if 'subscribe' in combined_text else 0
    title_has_colon = 1 if ':' in (title or '') else 0
    title_has_ampersand = 1 if '&' in (title or '') else 0
    
    return [
        title_length, description_length, combined_length,
        title_word_count, description_word_count, combined_word_count,
        description_sentence_count,
        high_keywords, low_keywords, action_keywords, topic_diversity,
        high_keyword_density, low_keyword_density,
        has_featuring_guests, has_trends_tools, has_professional, has_subscribe,
        title_has_colon, title_has_ampersand
    ]

def predict_popularity(title, description, clf_model, reg_model, vectorizer, title_vectorizer, numerical_features, use_xgboost, label_encoder):
    """Predict podcast popularity."""
    # Preprocess text
    title_clean = preprocess_text(title)
    description_clean = preprocess_text(description)
    combined_text = title_clean + ' ' + description_clean
    
    # Create TF-IDF features
    X_text = vectorizer.transform([combined_text])
    
    # Create title TF-IDF features if available
    if title_vectorizer is not None:
        X_title_text = title_vectorizer.transform([title_clean])
    else:
        from scipy.sparse import csr_matrix
        X_title_text = csr_matrix((1, 0))
    
    # Extract numerical features
    numerical_vals = extract_numerical_features(title, description, combined_text)
    
    # Ensure numerical features match expected length
    if len(numerical_vals) < len(numerical_features):
        numerical_vals.extend([0] * (len(numerical_features) - len(numerical_vals)))
    elif len(numerical_vals) > len(numerical_features):
        numerical_vals = numerical_vals[:len(numerical_features)]
    
    X_numerical = np.array(numerical_vals).reshape(1, -1)
    
    # Combine features
    if title_vectorizer is not None:
        X = hstack([X_text, X_title_text, X_numerical])
    else:
        X = hstack([X_text, X_numerical])
    
    # Convert to dense if using XGBoost
    if use_xgboost:
        X = X.toarray()
    
    # Predict
    popularity_label_encoded = clf_model.predict(X)[0]
    
    # Decode label if using XGBoost (it returns encoded labels)
    if use_xgboost and label_encoder is not None:
        popularity_label = label_encoder.inverse_transform([popularity_label_encoded])[0]
    else:
        popularity_label = popularity_label_encoded
    
    popularity_score = reg_model.predict(X)[0]
    
    # Get probabilities for classification
    label_probs = clf_model.predict_proba(X)[0]
    
    # Get label classes (decode if needed)
    if use_xgboost and label_encoder is not None:
        label_classes = label_encoder.classes_
    else:
        label_classes = clf_model.classes_
    
    prob_dict = dict(zip(label_classes, label_probs))
    
    return popularity_label, popularity_score, prob_dict

def login_page():
    """Display login page."""
    # Center the login form
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("<br><br><br>", unsafe_allow_html=True)
        st.markdown(
            """
            <div style="text-align: center;">
                <h1 style="font-size: 3em;">🎙️</h1>
                <h1>Podcast Popularity Predictor</h1>
                <p style="color: #666; font-size: 1.1em;">Please login to continue</p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Login form
        with st.form("login_form"):
            login_id = st.text_input("Login ID", placeholder="Enter your login ID")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            submit_button = st.form_submit_button("Login", type="primary", use_container_width=True)
            
            if submit_button:
                # Dummy authentication - accept any credentials
                if login_id and password:
                    st.session_state.logged_in = True
                    st.rerun()
                else:
                    st.warning("⚠️ Please enter both Login ID and Password")
        
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown(
            """
            <div style="text-align: center; color: #999; font-size: 0.9em;">
                <p>Enter any credentials to access the application</p>
            </div>
            """,
            unsafe_allow_html=True
        )

# Main app
def main():
    st.title("🎙️ Podcast Popularity Predictor")
    st.markdown("### Predict the popularity of your podcast based on title and description")
    st.markdown("---")
    
    # Load models
    try:
        clf_model, reg_model, vectorizer, title_vectorizer, numerical_features, use_xgboost, label_encoder = load_models()
    except:
        st.error("Failed to load models. Please ensure model files exist.")
        return
    
    # Sidebar with information
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This app predicts podcast popularity using machine learning.
        
        **How it works:**
        1. Enter your podcast title and description
        2. The model analyzes the text features
        3. Get predictions for popularity label and score
        
        **Popularity Labels:**
        - **Low**: 0-19 score
        - **Medium**: 20-29 score  
        - **High**: 30+ score
        """)
        
        st.markdown("---")
        st.markdown("**Dataset Info:**")
        st.markdown("- 1,501 podcast samples")
        st.markdown("- Trained on title & description")
        st.markdown("- Random Forest model")
    
    # Main input section
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Enter Podcast Details")
        title = st.text_input(
            "Podcast Title",
            placeholder="e.g., AI Stories: Honest Edition",
            help="Enter the title of your podcast"
        )
        
        description = st.text_area(
            "Podcast Description",
            placeholder="e.g., We uncovers trends, tools, and tips for professionals interested in AI. Perfect for your commute.",
            help="Enter a detailed description of your podcast",
            height=150
        )
        
        predict_button = st.button("🔮 Predict Popularity", type="primary", use_container_width=True)
    
    with col2:
        st.subheader("Example")
        st.markdown("""
        **Title:**
        ```
        AI Stories: Honest Edition
        ```
        
        **Description:**
        ```
        We uncovers trends, tools, 
        and tips for professionals 
        interested in AI. Perfect 
        for your commute.
        ```
        
        **Expected:** Medium/High
        """)
    
    # Prediction section
    if predict_button:
        if not title or not description:
            st.warning("⚠️ Please enter both title and description to make a prediction.")
        else:
            with st.spinner("Analyzing your podcast..."):
                popularity_label, popularity_score, prob_dict = predict_popularity(
                    title, description, clf_model, reg_model, vectorizer, title_vectorizer, numerical_features, use_xgboost, label_encoder
                )
            
            st.markdown("---")
            st.subheader("📊 Prediction Results")
            
            # Display results in columns
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Popularity Score", f"{popularity_score:.1f}")
            
            with col2:
                # Color code the label
                label_colors = {
                    "Low": "🔴",
                    "Medium": "🟡",
                    "High": "🟢"
                }
                st.metric(
                    "Popularity Label",
                    f"{label_colors.get(popularity_label, '⚪')} {popularity_label}"
                )
            
            with col3:
                # Show confidence
                confidence = prob_dict.get(popularity_label, 0) * 100
                st.metric("Confidence", f"{confidence:.1f}%")
            
            # Probability breakdown
            st.markdown("#### Probability Breakdown")
            prob_df = pd.DataFrame({
                'Label': list(prob_dict.keys()),
                'Probability': [f"{p*100:.2f}%" for p in prob_dict.values()]
            })
            st.dataframe(prob_df, use_container_width=True, hide_index=True)
            
            # Visualizations
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Label Probabilities")
                prob_df_viz = pd.DataFrame({
                    'Label': list(prob_dict.keys()),
                    'Probability': list(prob_dict.values())
                })
                st.bar_chart(prob_df_viz.set_index('Label'))
            
            with col2:
                st.markdown("#### Score Distribution")
                # Show score range
                if popularity_score < 20:
                    score_range = "Low (0-19)"
                    color = "red"
                elif popularity_score < 30:
                    score_range = "Medium (20-29)"
                    color = "orange"
                else:
                    score_range = "High (30+)"
                    color = "green"
                
                st.markdown(f"""
                <div style="text-align: center; padding: 20px; border: 2px solid {color}; border-radius: 10px;">
                    <h2 style="color: {color};">{popularity_score:.1f}</h2>
                    <p>{score_range}</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Recommendations
            st.markdown("---")
            st.subheader("💡 Recommendations")
            
            if popularity_label == "Low":
                st.info("""
                **Suggestions to improve popularity:**
                - Add more engaging keywords (expert, leader, insightful, inspiring)
                - Include information about guest interviews or expert insights
                - Highlight practical tips and trends
                - Make the description more detailed and compelling
                """)
            elif popularity_label == "Medium":
                st.info("""
                **Your podcast has moderate popularity potential:**
                - Consider adding more specific details about content
                - Highlight unique selling points
                - Include mentions of experts or industry leaders
                - Add call-to-action phrases
                """)
            else:
                st.success("""
                **Great! Your podcast shows high popularity potential:**
                - Your title and description contain engaging elements
                - Consider maintaining consistent quality content
                - Keep using keywords that resonate with your audience
                """)

if __name__ == "__main__":
    # Check if user is logged in
    if not st.session_state.logged_in:
        login_page()
    else:
        main()

