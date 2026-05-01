# -*- coding: utf-8 -*-
"""
M&A Deal Size Classification Model Training Script
"""

import pandas as pd
import numpy as np
import pickle
import time
from sklearn.preprocessing import LabelEncoder, StandardScaler, MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import nltk
from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec

# Download NLTK data
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

def load_and_preprocess_data():
    """Load and preprocess all datasets"""
    acq = pd.read_csv("data/Acquisitions.csv")
    acquiring = pd.read_csv("data/Acquiring Tech Companies.csv")
    acquired = pd.read_csv("data/Acquired Tech Companies.csv")
    founders = pd.read_csv("data/Founders and Board Members.csv")
    
    # Normalize names (strip + lowercase)
    for df, col in [(acq, 'Acquiring Company'), (acq, 'Acquired Company'),
                    (acquiring, 'Acquiring Company'), (acquired, 'Company')]:
        df[col] = df[col].astype(str).str.strip().str.lower()
    
    # Merge datasets
    merged = acq.merge(acquiring, how='left', on='Acquiring Company', suffixes=('', '_acquiring'))
    merged = merged.merge(acquired, how='left', left_on='Acquired Company', right_on='Company', suffixes=('', '_acquired'))
    merged = merged.drop(columns=['Company', 'Company_acquired', 'Company_acquirer'], errors='ignore')
    
    # Bring important columns to the front
    important_cols = ['Acquiring Company', 'Acquired Company', 'Deal size class', 'Year of acquisition announcement', 'Status', 'Terms']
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

def feature_engineering(df):
    """Perform feature engineering on the merged dataset"""
    # Label encode Acquiring and Acquired Companies
    le_acquiring = LabelEncoder()
    le_acquired = LabelEncoder()
    df['Acquiring Company'] = le_acquiring.fit_transform(df['Acquiring Company'])
    df['Acquired Company'] = le_acquired.fit_transform(df['Acquired Company'])
    
    # TF-IDF + PCA for Market Categories
    df['Combined_Market_Categories'] = df['Market Categories'].fillna('') + ' ' + df['Market Categories_acquired'].fillna('')
    vectorizer_market = TfidfVectorizer(max_features=200, stop_words='english')
    tfidf_matrix = vectorizer_market.fit_transform(df['Combined_Market_Categories'])
    pca_market = PCA(n_components=30)
    tfidf_pca = pca_market.fit_transform(tfidf_matrix.toarray())
    df['Market_PCA_Embeddings'] = [','.join(map(str, vec)) for vec in tfidf_pca]
    
    # Normalize Total Funding
    df['Total Funding ($)'] = pd.to_numeric(df['Total Funding ($)'], errors='coerce')
    min_funding = df['Total Funding ($)'].min()
    max_funding = df['Total Funding ($)'].max()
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
    vectorizer_taglines = TfidfVectorizer(max_features=300, stop_words='english')
    tfidf_matrix_taglines = vectorizer_taglines.fit_transform(df['Combined_Taglines'])
    pca_taglines = PCA(n_components=50)
    tfidf_pca_taglines = pca_taglines.fit_transform(tfidf_matrix_taglines.toarray())
    tfidf_pca_df = pd.DataFrame(tfidf_pca_taglines, columns=[f'TFIDF_PCA_{i}' for i in range(tfidf_pca_taglines.shape[1])])
    df = pd.concat([df.reset_index(drop=True), tfidf_pca_df.reset_index(drop=True)], axis=1)
    
    # Word2Vec for Taglines
    df['Tokenized_Taglines'] = df['Combined_Taglines'].apply(lambda x: word_tokenize(x.lower()))
    w2v_model_taglines = Word2Vec(sentences=df['Tokenized_Taglines'], vector_size=100, window=5, min_count=1, workers=4)
    def sentence_embedding(sentence, model):
        vectors = [model.wv[word] for word in sentence if word in model.wv]
        return np.mean(vectors, axis=0) if vectors else np.zeros(model.vector_size)
    df['Tagline_Embeddings'] = df['Tokenized_Taglines'].apply(lambda x: ','.join(map(str, sentence_embedding(x, w2v_model_taglines))))
    
    # TF-IDF for Descriptions
    df['Combined_Descriptions'] = df['Description'].fillna('') + ' ' + df['Description_acquired'].fillna('')
    vectorizer_desc = TfidfVectorizer(max_features=100, stop_words='english')
    tfidf_matrix_desc = vectorizer_desc.fit_transform(df['Combined_Descriptions'])
    df['TFIDF_Embeddings'] = [','.join(map(str, vec)) for vec in tfidf_matrix_desc.toarray()]
    
    # Word2Vec for Descriptions
    df['Tokenized_Descriptions'] = df['Combined_Descriptions'].apply(lambda x: word_tokenize(x.lower()))
    w2v_model_desc = Word2Vec(sentences=df['Tokenized_Descriptions'], vector_size=100, window=5, min_count=1, workers=4)
    df['Word2Vec_Embeddings'] = df['Tokenized_Descriptions'].apply(lambda x: ','.join(map(str, sentence_embedding(x, w2v_model_desc))))
    
    # Label encode Status
    le_status = LabelEncoder()
    df['Status'] = le_status.fit_transform(df['Status'])
    
    # One-hot encode Terms
    df['Terms'] = df['Terms'].fillna('Unknown')
    terms_encoded = pd.get_dummies(df['Terms'], prefix='Terms')
    df = pd.concat([df, terms_encoded], axis=1)
    df.drop('Terms', axis=1, inplace=True)
    
    # MultiLabelBinarizer for Market Categories
    df['Combined_Market_Categories'] = df['Market Categories'].fillna('') + ',' + df['Market Categories_acquired'].fillna('')
    df['Market_Categories_List'] = df['Combined_Market_Categories'].apply(lambda x: [cat.strip() for cat in x.split(',') if cat.strip()])
    mlb = MultiLabelBinarizer()
    market_matrix = mlb.fit_transform(df['Market_Categories_List'])
    df['Market_Categories_Encoded'] = [','.join(map(str, row)) for row in market_matrix]
    
    # Drop unnecessary columns
    cols_to_drop = [
        'API_acquired', 'Founders_Acquiring', 'Twitter_acquired', 'Homepage_acquired', 'Image_acquired',
        'CrunchBase Profile_acquired', 'API', 'Homepage', 'Twitter', 'CrunchBase Profile', 'Image',
        'Acquisition Profile', 'News Link', 'Address (HQ)', 'Address (HQ)_acquired', 'Acquisitions ID',
        'Acquisitions ID_acquiring', 'Acquisitions ID_acquired', 'News', 'Tagline', 'Tagline_acquired',
        'Founders', 'Board Members', 'Description', 'Description_acquired'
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
    columns_to_encode = ['City (HQ)', 'State / Region (HQ)', 'Country (HQ)', 'Deal size class', 'Acquired by',
                         'City (HQ)_acquired', 'State / Region (HQ)_acquired', 'Country (HQ)_acquired']
    encoders = {}
    for column in columns_to_encode:
        if column in df.columns:
            le = LabelEncoder()
            df[column] = le.fit_transform(df[column].astype(str))
            encoders[column] = le
    
    # Clean numeric columns
    cols_with_commas = ['Number of Employees', 'Number of Employees (year of last update)', 'Total Funding ($)']
    for col in cols_with_commas:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(',', '', regex=True).astype(float)
    
    # Compute and save means and medians for numeric columns
    num_cols = ['Year Founded', 'Year Founded_acquired', 'Number of Employees', 'Number of Employees (year of last update)',
                'Total Funding ($)', 'Company Age', 'Acquired Company Age']
    means = {}
    medians = {}
    for col in num_cols:
        if col in df.columns:
            means[col] = df[col].mean()
            medians[col] = df[col].median()
            df[col] = df[col].fillna(medians[col])
    
    df['IPO'] = df['IPO'].fillna('Unknown')
    df['Number of Acquisitions_x'] = df['Number of Acquisitions_x'].fillna(0)
    
    if 'Acquired Companies' in df.columns:
        df['Number of Acquired Companies'] = df['Acquired Companies'].fillna('').apply(
            lambda x: len([company.strip() for company in x.split(',') if company.strip()])
        )
        df = df.drop(columns=['Acquired Companies'], errors='ignore')
    
    # Save preprocessing components
    preprocessing_components = {
        'le_acquiring': le_acquiring,
        'le_acquired': le_acquired,
        'le_status': le_status,
        'label_encoders': encoders,
        'vectorizer_market': vectorizer_market,
        'pca_market': pca_market,
        'vectorizer_taglines': vectorizer_taglines,
        'pca_taglines': pca_taglines,
        'vectorizer_desc': vectorizer_desc,
        'w2v_model_taglines': w2v_model_taglines,
        'w2v_model_desc': w2v_model_desc,
        'mlb': mlb,
        'min_funding': min_funding,
        'max_funding': max_funding,
        'means': means,
        'medians': medians
    }
    with open('models/preprocessing_components.pkl', 'wb') as f:
        pickle.dump(preprocessing_components, f)
    
    return df

def train_and_save_models(df):
    """Train all models and save them with their scalers"""
    if 'Deal size class' not in df.columns:
        raise ValueError("Target column 'Deal size class' not found in data")
    y = df['Deal size class']
    X = df.drop(columns=['Deal size class'])
    
    # Convert all features to numeric
    for col in X.columns:
        if X[col].dtype == 'object':
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        elif X[col].dtype == 'bool':
            X[col] = X[col].astype(int)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    # Dictionary to store all models
    models = {}
    
    # 1. SVM with RBF Kernel
    print("\nSVM with RBF Kernel:")
    for C_val in [0.187, 0.501009, 0.01]:
        svm_model = SVC(C=C_val, kernel='rbf', gamma=0.01007001, probability=True)
        start_train = time.time()
        svm_model.fit(X_train_scaled, y_train)
        end_train = time.time()
        training_time = end_train - start_train
        
        y_train_pred = svm_model.predict(X_train_scaled)
        start_test = time.time()
        y_test_pred = svm_model.predict(X_test_scaled)
        end_test = time.time()
        testing_time = end_test - start_test
        
        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        print(f"C={C_val} -> Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f}")
        print(f"Training Time: {training_time:.2f} seconds")
        print(f"Testing Time: {testing_time:.2f} seconds")
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_test_pred))
        print("\nClass Distribution:")
        print(y.value_counts())
        print("\n-----------------------------")
        models[f'svm_rbf_C_{C_val}'] = svm_model
    
    # 2. SVM with Sigmoid Kernel
    print("\nSVM with Sigmoid Kernel:")
    for C_val in [0.87, 0.801067, 0.01]:
        svm_model = SVC(C=C_val, kernel='sigmoid', gamma='scale', probability=True)
        start_train = time.time()
        svm_model.fit(X_train_scaled, y_train)
        end_train = time.time()
        training_time = end_train - start_train
        
        y_train_pred = svm_model.predict(X_train_scaled)
        start_test = time.time()
        y_test_pred = svm_model.predict(X_test_scaled)
        end_test = time.time()
        testing_time = end_test - start_test
        
        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        print(f"C={C_val} -> Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f}")
        print(f"Training Time: {training_time:.2f} seconds")
        print(f"Testing Time: {testing_time:.2f} seconds")
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_test_pred))
        print("\nClass Distribution:")
        print(y.value_counts())
        print("\n-----------------------------")
        models[f'svm_sigmoid_C_{C_val}'] = svm_model
    
    # 3. Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=200, max_depth=15, min_samples_split=5, min_samples_leaf=1,
        class_weight='balanced', random_state=42
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_accuracy = accuracy_score(y_test, rf_pred)
    print(f"Random Forest Accuracy: {rf_accuracy:.4f}")
    models['random_forest'] = rf_model
    
    # 4. Logistic Regression
    logreg_model = LogisticRegression(
        C=1, penalty='l2', solver='liblinear', max_iter=1000, class_weight='balanced', random_state=42
    )
    logreg_model.fit(X_train_scaled, y_train)
    logreg_pred = logreg_model.predict(X_test_scaled)
    logreg_accuracy = accuracy_score(y_test, logreg_pred)
    print(f"Logistic Regression Accuracy: {logreg_accuracy:.4f}")
    models['logistic_regression'] = logreg_model
    
    # 5. Decision Tree
    dt_model = DecisionTreeClassifier(
        max_depth=5, min_samples_split=5, criterion='entropy', class_weight='balanced', random_state=42
    )
    dt_model.fit(X_train, y_train)
    dt_pred = dt_model.predict(X_test)
    dt_accuracy = accuracy_score(y_test, dt_pred)
    print(f"Decision Tree Accuracy: {dt_accuracy:.4f}")
    models['decision_tree'] = dt_model
    
    # 6. KNN
    knn_model = KNeighborsClassifier(n_neighbors=10)
    knn_model.fit(X_train_scaled, y_train)
    knn_pred = knn_model.predict(X_test_scaled)
    knn_accuracy = accuracy_score(y_test, knn_pred)
    print(f"KNN Accuracy: {knn_accuracy:.4f}")
    models['knn'] = knn_model
    
    # 7. Voting Classifier (using best SVM from RBF kernel)
    voting_model = VotingClassifier(
        estimators=[
            ('svm', models['svm_rbf_C_0.501009']),
            ('rf', rf_model),
            ('knn', knn_model)
        ],
        voting='soft'
    )
    voting_model.fit(X_train_scaled, y_train)
    voting_pred = voting_model.predict(X_test_scaled)
    voting_accuracy = accuracy_score(y_test, voting_pred)
    print(f"Voting Classifier Accuracy: {voting_accuracy:.4f}")
    models['voting'] = voting_model
    
    # Save all models
    with open('models/all_models.pkl', 'wb') as f:
        pickle.dump(models, f)
    
    # Save feature names
    with open('models/feature_names.pkl', 'wb') as f:
        pickle.dump(list(X.columns), f)

if __name__ == "__main__":
    merged_data = load_and_preprocess_data()
    processed_data = feature_engineering(merged_data)
    train_and_save_models(processed_data)