"""
Podcast Popularity Predictor - Model Training Script
Trains a machine learning model on podcast data to predict popularity.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, mean_squared_error, r2_score, accuracy_score
import joblib
import re

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available, using Random Forest")

def preprocess_text(text):
    """Clean and preprocess text data."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    # Remove special characters but keep spaces
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

def extract_features(df):
    """Extract comprehensive features from the dataset."""
    # Combine title and description
    df['title_clean'] = df['title'].fillna('').apply(preprocess_text)
    df['description_clean'] = df['description'].fillna('').apply(preprocess_text)
    df['combined_text'] = df['title_clean'] + ' ' + df['description_clean']
    
    # Extract text length features
    df['title_length'] = df['title'].fillna('').apply(len)
    df['description_length'] = df['description'].fillna('').apply(len)
    df['combined_length'] = df['combined_text'].apply(len)
    df['title_word_count'] = df['title_clean'].apply(lambda x: len(x.split()))
    df['description_word_count'] = df['description_clean'].apply(lambda x: len(x.split()))
    df['combined_word_count'] = df['combined_text'].apply(lambda x: len(x.split()))
    
    # Extract sentence count from description
    df['description_sentence_count'] = df['description'].fillna('').apply(
        lambda x: len(re.split(r'[.!?]+', str(x))) - 1
    )
    
    # Count keywords that might indicate popularity - expanded lists
    keywords_high = [
        'expert', 'leader', 'leaders', 'insightful', 'inspiring', 'motivational', 
        'amazing', 'deep', 'practical', 'trends', 'interviews', 'interview',
        'tips', 'tools', 'stories', 'professional', 'professionals', 'real stories',
        'featuring guests', 'guest interview', 'expert interview', 'shapes daily life',
        'subscribe', 'don\'t miss', 'perfect for', 'latest', 'essential ideas',
        'insights', 'explores', 'reveals', 'uncovers', 'discusses', 'analyzes',
        'celebrates', 'conversation', 'conversations', 'edition', 'series'
    ]
    
    keywords_low = [
        'short', 'quick', 'brief', 'mini-series', 'weekly', 'hour', 'sessions',
        'cast', 'show', 'podcast', 'explained', 'simple', 'basic', 'basics'
    ]
    
    # Action/engagement keywords
    keywords_action = [
        'perfect for your commute', 'subscribe for more', 'new episodes every week',
        'don\'t miss', 'season finale', 'special episode', 'live q&a', 'guest interview',
        'special', 'episode', 'episodes'
    ]
    
    # Topic diversity (count unique topics mentioned)
    topics = [
        'ai', 'technology', 'science', 'health', 'education', 'business', 'startup',
        'music', 'sports', 'comedy', 'movies', 'travel', 'food', 'fitness',
        'design', 'parenting', 'relationships', 'mindfulness', 'religion', 'history',
        'economy', 'comedy', 'entertainment'
    ]
    
    # Count keywords
    df['high_keywords'] = df['combined_text'].apply(
        lambda x: sum(1 for keyword in keywords_high if keyword in x)
    )
    df['low_keywords'] = df['combined_text'].apply(
        lambda x: sum(1 for keyword in keywords_low if keyword in x)
    )
    df['action_keywords'] = df['combined_text'].apply(
        lambda x: sum(1 for keyword in keywords_action if keyword in x)
    )
    df['topic_diversity'] = df['combined_text'].apply(
        lambda x: sum(1 for topic in topics if topic in x)
    )
    
    # Keyword density (keywords per word)
    df['high_keyword_density'] = df['high_keywords'] / (df['combined_word_count'] + 1)
    df['low_keyword_density'] = df['low_keywords'] / (df['combined_word_count'] + 1)
    
    # Check for specific high-value phrases
    df['has_featuring_guests'] = df['combined_text'].apply(
        lambda x: 1 if 'featuring guests' in x or 'guest' in x else 0
    )
    df['has_trends_tools'] = df['combined_text'].apply(
        lambda x: 1 if 'trends' in x and 'tools' in x else 0
    )
    df['has_professional'] = df['combined_text'].apply(
        lambda x: 1 if 'professional' in x or 'professionals' in x else 0
    )
    df['has_subscribe'] = df['combined_text'].apply(
        lambda x: 1 if 'subscribe' in x else 0
    )
    
    # Title patterns
    df['title_has_colon'] = df['title'].fillna('').apply(lambda x: 1 if ':' in str(x) else 0)
    df['title_has_ampersand'] = df['title'].fillna('').apply(lambda x: 1 if '&' in str(x) else 0)
    
    return df

def train_model():
    """Train the podcast popularity prediction model."""
    print("Loading dataset...")
    df = pd.read_csv('podcast_dataset.csv')
    print(f"Dataset loaded: {len(df)} samples")
    
    # Remove rows with missing popularity scores
    df = df.dropna(subset=['popularity_score', 'popularity_label'])
    
    # Extract features
    print("Extracting features...")
    df = extract_features(df)
    
    # Prepare features
    # Text features using TF-IDF with more features
    print("Creating TF-IDF features...")
    vectorizer = TfidfVectorizer(
        max_features=1500, 
        ngram_range=(1, 3),  # Include trigrams
        min_df=2, 
        max_df=0.9,
        sublinear_tf=True,  # Apply sublinear tf scaling
        smooth_idf=True
    )
    X_text = vectorizer.fit_transform(df['combined_text'])
    
    # Also create separate TF-IDF for title only (often has strong signals)
    title_vectorizer = TfidfVectorizer(
        max_features=300,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )
    X_title_text = title_vectorizer.fit_transform(df['title_clean'])
    
    # Numerical features - expanded list
    numerical_features = [
        'title_length', 'description_length', 'combined_length',
        'title_word_count', 'description_word_count', 'combined_word_count',
        'description_sentence_count',
        'high_keywords', 'low_keywords', 'action_keywords', 'topic_diversity',
        'high_keyword_density', 'low_keyword_density',
        'has_featuring_guests', 'has_trends_tools', 'has_professional', 'has_subscribe',
        'title_has_colon', 'title_has_ampersand'
    ]
    X_numerical = df[numerical_features].values
    
    # Combine all features
    from scipy.sparse import hstack
    X = hstack([X_text, X_title_text, X_numerical])
    
    print(f"Total features: {X.shape[1]}")
    print(f"  - Combined text TF-IDF: {X_text.shape[1]}")
    print(f"  - Title TF-IDF: {X_title_text.shape[1]}")
    print(f"  - Numerical features: {len(numerical_features)}")
    
    # Target variables
    y_label = df['popularity_label']
    y_score = df['popularity_score']
    
    # Encode labels for XGBoost (it needs numeric labels)
    label_encoder = LabelEncoder()
    y_label_encoded = label_encoder.fit_transform(y_label)
    
    # Split data
    X_train, X_test, y_label_train, y_label_test, y_score_train, y_score_test, y_label_train_encoded, y_label_test_encoded = train_test_split(
        X, y_label, y_score, y_label_encoded, test_size=0.2, random_state=42, stratify=y_label
    )
    
    # Convert sparse matrix to dense for XGBoost (if available)
    if XGBOOST_AVAILABLE:
        print("\nUsing XGBoost for better performance...")
        X_train_dense = X_train.toarray()
        X_test_dense = X_test.toarray()
        
        # Train classification model with XGBoost
        print("\nTraining classification model (popularity_label)...")
        clf_model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            eval_metric='mlogloss'
        )
        clf_model.fit(X_train_dense, y_label_train_encoded)
        
        # Evaluate classification model
        y_label_pred_encoded = clf_model.predict(X_test_dense)
        y_label_pred = label_encoder.inverse_transform(y_label_pred_encoded)
        accuracy = accuracy_score(y_label_test, y_label_pred)
        print(f"\nClassification Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_label_test, y_label_pred))
        
        # Train regression model with XGBoost
        print("\nTraining regression model (popularity_score)...")
        reg_model = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
        reg_model.fit(X_train_dense, y_score_train)
    else:
        print("\nUsing Random Forest (XGBoost not available)...")
        # Train classification model for popularity_label
        print("\nTraining classification model (popularity_label)...")
        clf_model = RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        clf_model.fit(X_train, y_label_train)
        
        # Evaluate classification model
        y_label_pred = clf_model.predict(X_test)
        accuracy = accuracy_score(y_label_test, y_label_pred)
        print(f"\nClassification Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_label_test, y_label_pred))
        
        # Train regression model for popularity_score
        print("\nTraining regression model (popularity_score)...")
        reg_model = RandomForestRegressor(
            n_estimators=300,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        reg_model.fit(X_train, y_score_train)
    
    # Evaluate regression model
    if XGBOOST_AVAILABLE:
        y_score_pred = reg_model.predict(X_test_dense)
    else:
        y_score_pred = reg_model.predict(X_test)
    mse = mean_squared_error(y_score_test, y_score_pred)
    r2 = r2_score(y_score_test, y_score_pred)
    print(f"\nRegression Metrics:")
    print(f"Mean Squared Error: {mse:.2f}")
    print(f"R² Score: {r2:.4f}")
    print(f"Root Mean Squared Error: {np.sqrt(mse):.2f}")
    
    # Save models and vectorizers
    print("\nSaving models...")
    joblib.dump(clf_model, 'model_classification.pkl')
    joblib.dump(reg_model, 'model_regression.pkl')
    joblib.dump(vectorizer, 'vectorizer.pkl')
    joblib.dump(title_vectorizer, 'title_vectorizer.pkl')
    joblib.dump(numerical_features, 'numerical_features.pkl')
    joblib.dump(XGBOOST_AVAILABLE, 'use_xgboost.pkl')
    joblib.dump(label_encoder, 'label_encoder.pkl')
    
    print("\nModels saved successfully!")
    print("Files created:")
    print("  - model_classification.pkl")
    print("  - model_regression.pkl")
    print("  - vectorizer.pkl")
    print("  - title_vectorizer.pkl")
    print("  - numerical_features.pkl")
    print("  - use_xgboost.pkl")
    print("  - label_encoder.pkl")

if __name__ == "__main__":
    train_model()

