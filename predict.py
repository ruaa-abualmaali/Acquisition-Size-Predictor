# -*- coding: utf-8 -*-
"""
M&A Deal Size Classification Prediction Script
This script loads four CSV files from a directory, merges them, preprocesses using saved components,
and generates predictions with pre-trained models, including accuracy calculation.
"""

import sys
import os
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import nltk
from nltk.tokenize import word_tokenize

# Download NLTK data (required for Word2Vec)
nltk.download('punkt', quiet=True)

def load_and_merge_data(data_dir):
    """Load and merge the four datasets"""
    try:
        acq = pd.read_csv(f"{data_dir}/Acquisitions.csv")
        acquiring = pd.read_csv(f"{data_dir}/Acquiring Tech Companies.csv")
        acquired = pd.read_csv(f"{data_dir}/Acquired Tech Companies.csv")
        founders = pd.read_csv(f"{data_dir}/Founders and Board Members.csv")
    except FileNotFoundError as e:
        print(f"Error: CSV file not found in {data_dir}. {str(e)}")
        sys.exit(1)
    
    # Normalize names (strip + lowercase)
    for df, col in [(acq, 'Acquiring Company'), (acq, 'Acquired Company'),
                    (acquiring, 'Acquiring Company'), (acquired, 'Company')]:
        df[col] = df[col].astype(str).str.strip().str.lower()
    
    # Merge datasets
    merged = acq.merge(acquiring, how='left', on='Acquiring Company', suffixes=('', '_acquiring'))
    merged = merged.merge(acquired, how='left', left_on='Acquired Company', right_on='Company', suffixes=('', '_acquired'))
    merged = merged.drop(columns=['Company', 'Company_acquired', 'Company_acquirer'], errors='ignore')
    
    # Bring important columns to the front
    important_cols = ['Acquiring Company', 'Acquired Company', 'Year of acquisition announcement', 'Status', 'Terms']
    remaining_cols = [col for col in merged.columns if col not in important_cols]
    merged = merged[important_cols + remaining_cols]
    
    # Merge founders (only for acquiring companies)
    founders.columns = founders.columns.str.strip()
    founder_links = []
    for _, row in founders.iterrows():
        if pd.notna(row['Companies']):
            for company in str(row['Companies']).split(','):
                founder_links.append({'Founder Name': row['Name'], 'Founder_Company': company.strip().lower()})
    
    founder_df = pd.DataFrame(founder_links)
    founder_agg = founder_df.groupby('Founder_Company')['Founder Name'].apply(lambda x: ', '.join(x)).reset_index()
    merged = pd.merge(merged, founder_agg, how='left', left_on='Acquiring Company', right_on='Founder_Company').drop(columns='Founder_Company')
    
    return merged

def preprocess_data(df, preprocessing_components, feature_names):
    """Preprocess the merged dataset using saved components without retraining"""
    # Store true labels if available
    true_labels = df['Deal size class'].copy() if 'Deal size class' in df.columns else None
    
    # Load saved components
    le_acquiring = preprocessing_components['le_acquiring']
    le_acquired = preprocessing_components['le_acquired']
    le_status = preprocessing_components['le_status']
    label_encoders = preprocessing_components['label_encoders']
    vectorizer_market = preprocessing_components['vectorizer_market']
    pca_market = preprocessing_components['pca_market']
    vectorizer_taglines = preprocessing_components['vectorizer_taglines']
    pca_taglines = preprocessing_components['pca_taglines']
    vectorizer_desc = preprocessing_components['vectorizer_desc']
    w2v_model_taglines = preprocessing_components['w2v_model_taglines']
    w2v_model_desc = preprocessing_components['w2v_model_desc']
    mlb = preprocessing_components['mlb']
    min_funding = preprocessing_components['min_funding']
    max_funding = preprocessing_components['max_funding']
    medians = preprocessing_components['medians']

    # Label encode Acquiring and Acquired Companies
    df['Acquiring Company'] = df['Acquiring Company'].map(
        lambda x: le_acquiring.transform([x])[0] if x in le_acquiring.classes_ else -1
    )
    df['Acquired Company'] = df['Acquired Company'].map(
        lambda x: le_acquired.transform([x])[0] if x in le_acquired.classes_ else -1
    )
    
    # TF-IDF + PCA for Market Categories
    df['Combined_Market_Categories'] = df['Market Categories'].fillna('') + ' ' + df['Market Categories_acquired'].fillna('')
    tfidf_matrix = vectorizer_market.transform(df['Combined_Market_Categories'])
    tfidf_pca = pca_market.transform(tfidf_matrix.toarray())
    df['Market_PCA_Embeddings'] = [','.join(map(str, vec)) for vec in tfidf_pca]
    
    # Normalize Total Funding
    df['Total Funding ($)'] = pd.to_numeric(df['Total Funding ($)'], errors='coerce')
    df['Total Funding (Normalized)'] = (df['Total Funding ($)'] - min_funding) / (max_funding - min_funding)
    df['Total Funding (Normalized)'] = df['Total Funding (Normalized)'].fillna(0)
    
    # Calculate company ages
    df['Year Founded'] = pd.to_numeric(df['Year Founded'], errors='coerce')
    df['Year Founded_acquired'] = pd.to_numeric(df['Year Founded_acquired'], errors='coerce')
    df['Company Age'] = df['Year of acquisition announcement'] - df['Year Founded']
    df['Acquired Company Age'] = df['Year of acquisition announcement'] - df['Year Founded_acquired']
    
    # Aggregate total acquisitions per acquiring company
    acquisition_counts = df.groupby('Acquiring Company')['Acquired Company'].count().reset_index()
    acquisition_counts = acquisition_counts.rename(columns={'Acquired Company': 'Number of Acquisitions'})
    df = pd.merge(df, acquisition_counts, on='Acquiring Company', how='left')
    
    # TF-IDF + PCA for Taglines
    df['Combined_Taglines'] = df['Tagline'].fillna('') + ' ' + df['Tagline_acquired'].fillna('')
    tfidf_matrix_taglines = vectorizer_taglines.transform(df['Combined_Taglines'])
    tfidf_pca_taglines = pca_taglines.transform(tfidf_matrix_taglines.toarray())
    tfidf_pca_df = pd.DataFrame(tfidf_pca_taglines, columns=[f'TFIDF_PCA_{i}' for i in range(tfidf_pca_taglines.shape[1])])
    df = pd.concat([df.reset_index(drop=True), tfidf_pca_df.reset_index(drop=True)], axis=1)
    
    # Word2Vec for Taglines
    df['Tokenized_Taglines'] = df['Combined_Taglines'].apply(lambda x: word_tokenize(x.lower()))
    def sentence_embedding(sentence, model):
        vectors = [model.wv[word] for word in sentence if word in model.wv]
        return np.mean(vectors, axis=0) if vectors else np.zeros(model.vector_size)
    df['Tagline_Embeddings'] = df['Tokenized_Taglines'].apply(lambda x: ','.join(map(str, sentence_embedding(x, w2v_model_taglines))))
    
    # TF-IDF for Descriptions
    df['Combined_Descriptions'] = df['Description'].fillna('') + ' ' + df['Description_acquired'].fillna('')
    tfidf_matrix_desc = vectorizer_desc.transform(df['Combined_Descriptions'])
    df['TFIDF_Embeddings'] = [','.join(map(str, vec)) for vec in tfidf_matrix_desc.toarray()]
    
    # Word2Vec for Descriptions
    df['Tokenized_Descriptions'] = df['Combined_Descriptions'].apply(lambda x: word_tokenize(x.lower()))
    df['Word2Vec_Embeddings'] = df['Tokenized_Descriptions'].apply(lambda x: ','.join(map(str, sentence_embedding(x, w2v_model_desc))))
    
    # Label encode Status
    df['Status'] = df['Status'].map(
        lambda x: le_status.transform([x])[0] if x in le_status.classes_ else -1
    )
    
    # One-hot encode Terms
    df['Terms'] = df['Terms'].fillna('Unknown')
    terms_encoded = pd.get_dummies(df['Terms'], prefix='Terms')
    training_terms_cols = [col for col in feature_names if col.startswith('Terms_')]
    for col in training_terms_cols:
        if col not in terms_encoded.columns:
            terms_encoded[col] = 0
    terms_encoded = terms_encoded[training_terms_cols]  # Ensure correct order
    df = pd.concat([df, terms_encoded], axis=1)
    df.drop('Terms', axis=1, inplace=True)
    
    # MultiLabelBinarizer for Market Categories
    df['Combined_Market_Categories'] = df['Market Categories'].fillna('') + ',' + df['Market Categories_acquired'].fillna('')
    df['Market_Categories_List'] = df['Combined_Market_Categories'].apply(lambda x: [cat.strip() for cat in x.split(',') if cat.strip()])
    market_matrix = mlb.transform(df['Market_Categories_List'])
    df['Market_Categories_Encoded'] = [','.join(map(str, row)) for row in market_matrix]
    
    # Drop unnecessary columns
    cols_to_drop = [
        'API_acquired', 'Founders_Acquiring', 'Twitter_acquired', 'Homepage_acquired', 'Image_acquired',
        'CrunchBase Profile_acquired', 'API', 'Homepage', 'Twitter', 'CrunchBase Profile', 'Image',
        'Acquisition Profile', 'News Link', 'Address (HQ)', 'Address (HQ)_acquired', 'Acquisitions ID',
        'Acquisitions ID_acquiring', 'Acquisitions ID_acquired', 'News', 'Tagline', 'Tagline_acquired',
        'Founders', 'Board Members', 'Description', 'Description_acquired', 'Deal size class'
    ]
    df = df.drop(columns=cols_to_drop, errors='ignore')
    
    # Drop intermediate columns
    cols_to_drop = [
        'Combined_Market_Categories', 'Market_Categories_List', 'Combined_Taglines', 'Tokenized_Taglines',
        'Combined_Descriptions', 'Tokenized_Descriptions', 'Market Categories', 'Market Categories_acquired',
        'Year of acquisition announcement'
    ]
    df = df.drop(columns=cols_to_drop, errors='ignore')
    
    # Label encode remaining categorical columns
    columns_to_encode = ['City (HQ)', 'State / Region (HQ)', 'Country (HQ)', 'Acquired by',
                         'City (HQ)_acquired', 'State / Region (HQ)_acquired', 'Country (HQ)_acquired']
    for column in columns_to_encode:
        if column in df.columns:
            le = label_encoders.get(column, LabelEncoder())
            df[column] = df[column].map(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1
            )
    
    # Clean numeric columns
    cols_with_commas = ['Number of Employees', 'Number of Employees (year of last update)', 'Total Funding ($)']
    for col in cols_with_commas:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(',', '', regex=True).astype(float)
    
    # Fill missing values in numeric columns
    num_cols = ['Year Founded', 'Year Founded_acquired', 'Number of Employees', 'Number of Employees (year of last update)',
                'Total Funding ($)', 'Company Age', 'Acquired Company Age']
    for col in num_cols:
        if col in df.columns:
            df[col] = df[col].fillna(medians.get(col, 0))
    
    df['IPO'] = df['IPO'].fillna('Unknown')
    df['Number of Acquisitions_x'] = df['Number of Acquisitions_x'].fillna(0)
    
    if 'Acquired Companies' in df.columns:
        df['Number of Acquired Companies'] = df['Acquired Companies'].fillna('').apply(
            lambda x: len([company.strip() for company in x.split(',') if company.strip()])
        )
        df = df.drop(columns=['Acquired Companies'], errors='ignore')
    
    # Align with training feature names
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0
    df = df.reindex(columns=feature_names, fill_value=0)
    
    # Convert all features to numeric
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            except:
                df[col] = LabelEncoder().fit_transform(df[col].astype(str))
        elif df[col].dtype == 'bool':
            df[col] = df[col].astype(int)
    
    # Process true labels if available
    if true_labels is not None:
        le_deal = label_encoders.get('Deal size class', LabelEncoder())
        true_labels = true_labels.map(
            lambda x: le_deal.transform([str(x)])[0] if str(x) in le_deal.classes_ else -1
        )
        true_labels = true_labels.replace(-1, np.nan).dropna()
        df = df.loc[true_labels.index]
    
    return df, true_labels

def make_predictions(X_test, models, scaler):
    """Generate predictions using all models"""
    X_test_scaled = scaler.transform(X_test)
    
    predictions = {}
    for model_name, model in models.items():
        if model_name in ['random_forest', 'decision_tree']:
            preds = model.predict(X_test)
        else:
            preds = model.predict(X_test_scaled)
        predictions[model_name] = preds
    
    return predictions

def save_predictions(predictions, output_file, accuracies=None):
    """Save predictions to a CSV file and print accuracies if available"""
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    predictions_df = pd.DataFrame(predictions)
    predictions_df.to_csv(output_file, index=False)
    print(f"Predictions saved to {output_file}")
    if accuracies is not None:
        print("\nAccuracy for each model:")
        for model_name, accuracy in accuracies.items():
            print(f"{model_name}: {accuracy:.4f}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python predict.py <data_dir> <output_file>")
        print("Example: python predict.py data output/predictions.csv")
        sys.exit(1)

    data_dir = sys.argv[1]
    output_file = sys.argv[2]

    # Load and merge the data
    merged_data = load_and_merge_data(data_dir)

    # Check for required saved files
    required_files = ['models/preprocessing_components.pkl', 'models/scaler.pkl', 'models/all_models.pkl', 'models/feature_names.pkl']
    for file_path in required_files:
        if not os.path.exists(file_path):
            print(f"Error: Required file {file_path} not found. Please run pricepred.py first.")
            sys.exit(1)

    # Load saved components
    try:
        with open('models/preprocessing_components.pkl', 'rb') as f:
            preprocessing_components = pickle.load(f)
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('models/all_models.pkl', 'rb') as f:
            models = pickle.load(f)
        with open('models/feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
    except Exception as e:
        print(f"Error loading saved components: {str(e)}")
        sys.exit(1)

    # Preprocess the merged data
    X_test, true_labels = preprocess_data(merged_data, preprocessing_components, feature_names)

    # Make predictions
    predictions = make_predictions(X_test, models, scaler)

    # Calculate accuracies if true labels are available
    accuracies = {}
    if true_labels is not None and not true_labels.empty:
        for model_name, preds in predictions.items():
            valid_indices = true_labels.index
            accuracies[model_name] = accuracy_score(true_labels.loc[valid_indices], preds[valid_indices])

    # Save predictions and print accuracies
    save_predictions(predictions, output_file, accuracies)