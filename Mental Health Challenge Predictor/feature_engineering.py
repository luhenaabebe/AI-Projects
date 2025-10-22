# feature_engineering.py
import pandas as pd
# from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import pipeline, TFDistilBertForSequenceClassification, DistilBertTokenizer
# import joblib

# Load the TensorFlow version of the pre-trained model and tokenizer
model_name = "distilbert-base-uncased-finetuned-sst-2-english"
try:
    sentiment_model_tf = TFDistilBertForSequenceClassification.from_pretrained(model_name)
    tokenizer_tf = DistilBertTokenizer.from_pretrained(model_name)
    sentiment_analyzer = pipeline("sentiment-analysis", model=sentiment_model_tf, tokenizer=tokenizer_tf, framework="tf")
except Exception as e:
    print(f"Error loading TensorFlow sentiment analysis model: {e}")
    sentiment_analyzer = None

def extract_sentiment(text):    
    """
    Extracts sentiment score (positive or negative) from the text using the TensorFlow model.
    """
    if sentiment_analyzer:
        try:
            result = sentiment_analyzer(text)[0]
            if result['label'] == 'POSITIVE':
                return result['score']
            else:
                return -result['score']
        except Exception as e:
            print(f"Error during sentiment analysis: {e}")
            return 0.0
    else:
        print("Sentiment analyzer not initialized.")
        return 0.0

def extract_engagement_features(df):
    engagement_cols = ['Likes','Retweets']
    for col in engagement_cols:
        if col in df.columns:
            df[f'normalized_{col}'] = df[col] / df[col].max()
    return df

def create_labels(df, label_column='label'):
    """
    Creates labels based on a specified column in your dataset.
    You'll need to define how mental impact is labeled in your data.
    """
    if label_column in df.columns:
        return df[label_column]
    else:
        print(f"Warning: Label column '{label_column}' not found.")
        return None

def extract_features(df):
    """
    Main function to orchestrate feature extraction.
    """
    if 'cleaned_text' in df.columns:
        df['sentiment_score'] = df['cleaned_text'].apply(extract_sentiment)
    return df.drop(columns=['text'], errors='ignore')
