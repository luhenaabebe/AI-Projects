import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
import joblib
from sklearn.tree import DecisionTreeClassifier

def train_model(df, label_column='label'):
    """
    Trains a logistic regression model, including fitting the TF-IDF vectorizer and saving both.
    """
    X = df.drop(columns=[label_column], errors='ignore')
    y = df[label_column]

    # Check class distribution and filter underrepresented classes
    class_counts = y.value_counts()
    if any(class_counts < 2):
        print(f"Classes with fewer than 2 samples: {class_counts[class_counts < 2]}")
        df = df[df[label_column].map(df[label_column].value_counts()) > 1]
        X = df.drop(columns=[label_column], errors='ignore')
        y = df[label_column]

    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Initialize and fit the TF-IDF vectorizer
    tfidf_vectorizer = TfidfVectorizer(max_features=310)
    tfidf_vectorizer.fit(X_train['cleaned_text'])

    # Transform text features
    X_train_tfidf = tfidf_vectorizer.transform(X_train['cleaned_text']).toarray()
    X_test_tfidf = tfidf_vectorizer.transform(X_test['cleaned_text']).toarray()
    tfidf_columns = tfidf_vectorizer.get_feature_names_out().tolist()
    X_train_tfidf_df = pd.DataFrame(X_train_tfidf, columns=tfidf_columns, index=X_train.index)
    X_test_tfidf_df = pd.DataFrame(X_test_tfidf, columns=tfidf_columns, index=X_test.index)

    # Handle numerical columns
    numerical_cols = [col for col in X_train.columns if X_train[col].dtype in ['int64', 'float64']]
    print("Numerical columns in training:", numerical_cols)
    X_train_numerical = X_train[numerical_cols].reset_index(drop=True)
    X_test_numerical = X_test[numerical_cols].reset_index(drop=True)

    # Combine numerical and text features as DataFrame
    X_train_processed = pd.concat([X_train_numerical, X_train_tfidf_df.reset_index(drop=True)], axis=1)
    X_test_processed = pd.concat([X_test_numerical, X_test_tfidf_df.reset_index(drop=True)], axis=1)
    print("X_train_processed shape:", X_train_processed.shape)

    # Train the model
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train_processed, y_train)

    # Evaluate the model
    y_pred = model.predict(X_test_processed)
    f1 = f1_score(y_test, y_pred, average='weighted')
    accuracy = accuracy_score(y_test, y_pred)

    print("Model Evaluation:")
    print(f"  F1-Score: {f1:.4f}")
    print(f"  Accuracy: {accuracy:.4f}")

    # Save the model, vectorizer, and feature columns
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/mental_impact_model.joblib')
    joblib.dump(tfidf_vectorizer, 'models/tfidf_vectorizer.joblib')
    model_columns = numerical_cols + tfidf_columns
    joblib.dump(model_columns, 'models/model_columns.joblib')
    # print("Model columns saved:", model_columns)

    return model, {'f1': f1, 'accuracy': accuracy}, model_columns