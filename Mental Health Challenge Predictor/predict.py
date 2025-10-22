import joblib
import pandas as pd
import numpy as np
from data_preprocessing import normalize_text
from feature_engineering import extract_sentiment
from sklearn.metrics import f1_score, accuracy_score
import matplotlib.pyplot as plt
from collections import Counter
# Define the 10 major emotion groups and map the 110 categories to them
EMOTION_GROUPS = {
    "Positive Emotions": ['acceptance', 'accomplishment', 'admiration', 'adoration', 'affection', 'calmness', 'contentment', 'enjoyment', 'euphoria', 'excitement', 'gratitude', 'happiness', 'hope', 'inspiration', 'joy', 'love', 'positive', 'pride', 'serenity', 'zest'],
    "Negative Emotions": ['anger', 'anxiety', 'betrayal', 'bitter', 'bitterness', 'despair', 'disappointment', 'disgust', 'fear', 'frustration', 'grief', 'hate', 'helplessness', 'jealousy', 'loss', 'negative', 'regret', 'resentment', 'sadness', 'shame', 'sorrow'],
    "Curiosity & Exploration": ['adventure', 'arousal', 'curiosity', 'exploration', 'free-spirited', 'inspired', 'mischievous', 'playful', 'wonder'],
    "Calm & Serenity": ['calmness', 'harmony', 'reflection', 'tranquility'],
    "Love & Compassion": ['compassion', 'compassionate', 'kind', 'tenderness'],
    "Hope & Determination": ['determination', 'hopeful', 'resilience'],
    "Surprise & Awe": ['awe', 'captivation', 'enchantment', 'reverence', 'surprise'],
    "Neutral or Mixed Emotions": ['ambivalence', 'neutral', 'nostalgia', 'numbness', 'whimsy'],
    "Sadness & Melancholy": ['melancholy', 'isolation', 'heartbreak', 'yearning'],
    "Miscellaneous": ['bad', 'emotion', 'elation', 'empathetic', 'empowerment', 'indifference', 'overwhelmed', 'radiance', 'thrill']
}

# Reverse the mapping to quickly find the group for each emotion
EMOTION_TO_GROUP = {emotion: group for group, emotions in EMOTION_GROUPS.items() for emotion in emotions}

def categorize_predictions(predictions):
    """
    Categorize predictions into the 10 major emotion groups.
    """
    grouped_predictions = [EMOTION_TO_GROUP.get(pred, "Miscellaneous") for pred in predictions]
    return grouped_predictions


def get_emotion_group_counts(predictions):
    """
    Categorize predictions into the 10 major emotion groups and return their counts.
    """
    # Categorize predictions into emotion groups
    grouped_predictions = categorize_predictions(predictions)
    
    # Count the occurrences of each group
    group_counts = Counter(grouped_predictions)
    
    # Prepare data for returning
    groups = list(EMOTION_GROUPS.keys())
    counts = {group: group_counts.get(group, 0) for group in groups}
    
    return counts


# Load the trained model
try:
    model = joblib.load('models/mental_impact_model.joblib')
except FileNotFoundError:
    print("Error: Trained model file not found. Please ensure 'models/mental_impact_model.joblib' exists.")
    model = None

# Load the TF-IDF vectorizer
try:
    tfidf_vectorizer = joblib.load('models/tfidf_vectorizer.joblib')
except FileNotFoundError:
    print("Error: TF-IDF vectorizer file not found. Please ensure 'models/tfidf_vectorizer.joblib' exists.")
    tfidf_vectorizer = None

def predict_impact(new_data):
    """
    Loads the trained model and predicts the mental impact for new data.
    """
    if model is None or tfidf_vectorizer is None:
        return "Error: Model or vectorizer not loaded.", None

    # Handle input data
    if isinstance(new_data, str):
        new_df = pd.DataFrame({'text': [new_data]})
    elif isinstance(new_data, pd.Series):
        new_df = pd.DataFrame(new_data).T
    elif isinstance(new_data, pd.DataFrame):
        new_df = new_data.copy()
    else:
        return "Error: Invalid input data format.", None
    
    if 'text' in new_df.columns:
        # Preprocess text
        new_df['cleaned_text'] = new_df['text'].apply(normalize_text)
        
        # Extract TF-IDF features
        tfidf_features = tfidf_vectorizer.transform(new_df['cleaned_text']).toarray()
        tfidf_columns = tfidf_vectorizer.get_feature_names_out()
        tfidf_df = pd.DataFrame(tfidf_features, columns=tfidf_columns)
        
        # Extract sentiment score
        new_df['sentiment_score'] = new_df['cleaned_text'].apply(extract_sentiment)
        
        # Select numerical features
        numerical_cols = ['sentiment_score']  # Add 'normalized_likes' if confirmed in training
        numerical_features = new_df[numerical_cols].reset_index(drop=True)
        
        # Combine features
        processed_features = pd.concat([numerical_features, tfidf_df], axis=1)
        
        # Load model columns
        try:
            model_columns = joblib.load('models/model_columns.joblib')
        except FileNotFoundError:
            model_columns = numerical_cols + list(tfidf_columns)
            print("Warning: model_columns not found. Using default columns.")
        
        # Align features
        for col in model_columns:
            if col not in processed_features.columns:
                processed_features[col] = 0
        processed_features = processed_features[model_columns]
        
        # Verify feature count
        expected_features = len(model_columns)
        if processed_features.shape[1] != expected_features:
            return f"Error: Feature mismatch. Expected {expected_features} features, got {processed_features.shape[1]}.", None

        predictions = model.predict(processed_features)
        y_test = new_df['label']
        accuracy = accuracy_score(y_test,predictions)
        print("accuracy", accuracy,"\n")
        idx = np.where(model.classes_ == 'negative')
        # probabilities =  (model.predict_proba(processed_features)[:, idx])
    #     probabilities = np.array([])
    #     input_texts = new_data['text']
    #     for category in range(len(predictions)):
    #         # Get index of the category
    #         idx = list(model.classes_).index(predictions[category])
    #         probabilities = np.append(probabilities, (model.predict_proba(processed_features)[category, idx]))
        predictions_rs = get_emotion_group_counts(predictions)
        return predictions_rs
    else:
        return "Error: 'text' column not found in the input data.", None