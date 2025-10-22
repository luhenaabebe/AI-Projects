import pandas as pd
import re
import emoji
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag

#import nltk
#nltk.download('averaged_perceptron_tagger_eng')

# Global variables
stop_words = set(stopwords.words('english')) - {'not', 'never', 'no'}  # Keep negation words for mental health analysis
lemmatizer = WordNetLemmatizer()

def get_wordnet_pos(word, tag):
    """
    Map NLTK POS tags to WordNet POS tags for lemmatization.
    """
    if tag.startswith('J'):  # Adjective
        return 'a'
    elif tag.startswith('V'):  # Verb
        return 'v'
    elif tag.startswith('N'):  # Noun
        return 'n'
    elif tag.startswith('R'):  # Adverb
        return 'r'
    return 'n'  # Default to noun

def normalize_text(text):
    """
    Normalizes text by lowercasing, removing all emojis, URLs, punctuation, special characters,
    and stopwords (except negation words), and lemmatizing nouns, verbs, adjectives, and adverbs.
    Optimized for mental health text analysis.
    """
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

    # Remove all emojis
    if emoji:
        text = emoji.replace_emoji(text, replace=' ')
    else:
        # Fallback: remove common emoji ranges (incomplete)
        text = re.sub(r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F700-\U0001F77F\U0001F780-\U0001F7FF\U0001F800-\U0001F8FF\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF\U00002702-\U000027B0\U000024C2-\U0001F251]', ' ', text)

    # Remove punctuation and special characters, keep alphanumeric and whitespace
    text = re.sub(r'[^a-z0-9\s]', ' ', text)

    # Normalize whitespace
    text = ' '.join(text.split())

    # Tokenize
    text_tokens = text.split()

    # POS tagging and lemmatization
    try:
        tagged = pos_tag(text_tokens)
        text_tokens = [
            lemmatizer.lemmatize(word, get_wordnet_pos(word, tag))
            for word, tag in tagged
            if word not in stop_words
        ]
    except Exception as e:
        print(f"Warning: POS tagging failed ({e}). Falling back to basic lemmatization.")
        text_tokens = [
            lemmatizer.lemmatize(word)
            for word in text_tokens
            if word not in stop_words
        ]

    return " ".join(text_tokens)

def handle_missing_duplicates(df):
    """
    Handles missing values (e.g., imputation or removal) and duplicate rows.
    This will depend on the nature and extent of missing data in your datasets.
    For now, it removes duplicate rows.
    """
    df = df.drop_duplicates()
    # Placeholder for handling missing values
    return df

def clean_data(df, text_column='text'):  # Added text_column parameter with default 'text'
    """
    Main function to orchestrate the data cleaning process.
    """
    # a column named 'text' containing the challenge description or user comments
    if text_column in df.columns:
        df['cleaned_text'] = df[text_column].apply(normalize_text)
    df = handle_missing_duplicates(df)
    return df
     