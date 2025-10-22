# main.py
import pandas as pd
from data_preprocessing import clean_data
from model_training import train_model
from predict import predict_impact
from  feature_engineering import extract_features


def main1(path):

    # --- Configuration ---

    DATASET_PATH_1 = path
    LABEL_COLUMN_NAME = 'Sentiment'
    TEXT_COLUMN_NAME_DF1 = 'Text'
    # --- Step 1: Load Data ---
    try:
        df1 = pd.read_csv(DATASET_PATH_1)

        if TEXT_COLUMN_NAME_DF1 in df1.columns:
            df1 = df1.rename(columns={TEXT_COLUMN_NAME_DF1: 'text', LABEL_COLUMN_NAME: 'label'})
        else:
            print(f"Warning: Text column '{TEXT_COLUMN_NAME_DF1}' not found in {DATASET_PATH_1}")
            return

        combined_df = df1[['text', 'label']].copy()
        print("Data loaded successfully.")
    except FileNotFoundError as e:
        print(f"Error loading data: {e}")
        return

    # --- Step 2: Normalize Labels and Remove Rare Classes ---
    print("Normalizing labels and filtering rare classes...")
    combined_df['label'] = combined_df['label'].str.strip().str.lower()
    label_counts = combined_df['label'].value_counts()
    valid_labels = label_counts[label_counts >= 2].index
    filtered_df = combined_df[combined_df['label'].isin(valid_labels)]

    if filtered_df.empty:
        print("Error: No valid data remains after filtering rare classes.")
        return
    # print(f"Label distribution after filtering:\n{filtered_df['label'].value_counts()}")

    # --- Step 3: Preprocess Data ---
    if 'text' in filtered_df.columns:
        cleaned_df = clean_data(filtered_df.copy(), text_column='text')
        print("Data preprocessing complete.")
    else:
        print("Error: 'text' column not found in filtered DataFrame for preprocessing.")
        return

    # --- Step 4: Model Training ---
    if 'cleaned_text' in cleaned_df.columns and 'label' in cleaned_df.columns:
        # print("Starting feature engineering and model training...")
        # featured_df = extract_features(cleaned_df.copy())
        # trained_model, metrics, model_columns = train_model(featured_df.copy(), label_column='label')
        # print("Model training complete.")
        # print("Evaluation Metrics:", metrics)

        # # --- Step 5: Prediction (Example) ---

        prediction = predict_impact(combined_df.head(500))
        # print(f"\nPrediction for: '{new_text_example}'")
        # print(f"Predicted Mental Impact Category: {prediction}")
        # print(f"Probability of Potential Negative Impact: {probability}" if probability is not None else "")
        return prediction
    else:
        print("Error: 'cleaned_text' or 'label' column not found after preprocessing.")

# if __name__ == "__main__":
#     main()
