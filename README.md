# 🎙️ Podcast Popularity Predictor

A machine learning application that predicts podcast popularity based on title and description using Random Forest models.

## Features

- **Text Analysis**: Uses TF-IDF vectorization to analyze podcast titles and descriptions
- **Dual Prediction**: 
  - Classification model predicts popularity label (Low/Medium/High)
  - Regression model predicts popularity score (0-57)
- **Interactive UI**: Streamlit-based web interface for easy predictions
- **Feature Engineering**: Extracts numerical features like text length and keyword counts

## Installation

1. Clone or download this repository

2. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Train the Model

First, train the machine learning model on the dataset:

```bash
python train_model.py
```

This will:
- Load the `podcast_dataset.csv` file
- Extract features from titles and descriptions
- Train classification and regression models
- Save the models as `.pkl` files

### Step 2: Run the Streamlit App

Start the Streamlit application:

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### Step 3: Make Predictions

1. Enter a podcast title
2. Enter a podcast description
3. Click "Predict Popularity"
4. View the predicted label, score, and probability breakdown

## Model Details

- **Algorithm**: Random Forest
- **Features**: 
  - TF-IDF text features (500 features, unigrams and bigrams)
  - Text length features (title, description, combined)
  - Keyword counts (high/low popularity indicators)
- **Training**: 80/20 train-test split with stratification
- **Target Variables**:
  - `popularity_label`: Low, Medium, or High
  - `popularity_score`: Continuous score (0-57)

## Dataset

The model is trained on `podcast_dataset.csv` containing:
- 1,501 podcast samples
- Title and description text
- Popularity scores and labels

## Files Structure

```
.
├── podcast_dataset.csv      # Training dataset
├── train_model.py          # Model training script
├── app.py                  # Streamlit application
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── model_classification.pkl  # Classification model (generated)
├── model_regression.pkl     # Regression model (generated)
├── vectorizer.pkl          # TF-IDF vectorizer (generated)
└── numerical_features.pkl  # Feature list (generated)
```

## Example Predictions

**High Popularity:**
- Title: "AI Stories: Honest Edition"
- Description: "We uncovers trends, tools, and tips for professionals interested in AI. Perfect for your commute."

**Low Popularity:**
- Title: "Mindfulness Weekly"
- Description: "A deep, short conversation on Mindfulness, featuring guests who are leaders in the space."

## Popularity Thresholds

- **Low**: 0-19 score
- **Medium**: 20-29 score
- **High**: 30+ score

## License

This project is open source and available for educational purposes.

## Notes

- The model performance depends on the quality and diversity of the training data
- Predictions are based on text patterns learned from the training dataset
- For best results, ensure your input text is similar in style to the training data

