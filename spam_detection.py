"""
SMS Spam Detection using Naive Bayes Classifier
"""

import pandas as pd
import numpy as np
import re
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, classification_report, confusion_matrix)
import matplotlib.pyplot as plt
import seaborn as sns

def clean_text(text):
    """Clean and preprocess SMS messages."""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'\d{10,}', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_and_preprocess_data(filepath):
    """Load and preprocess the SMS spam dataset."""
    df = pd.read_csv(filepath, encoding='latin-1')
    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']
    
    df['cleaned_message'] = df['message'].apply(clean_text)
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    
    return df['cleaned_message'], df['label']

def create_pipeline():
    """Create a pipeline with TF-IDF vectorizer and Naive Bayes classifier."""
    return Pipeline([
        ('vectorizer', TfidfVectorizer(
            max_features=3000,
            min_df=2,
            max_df=0.8,
            stop_words='english',
            ngram_range=(1, 2)
        )),
        ('classifier', MultinomialNB(alpha=1.0))
    ])

def evaluate_model(y_test, y_pred):
    """Evaluate model performance."""
    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred)
    }

def plot_confusion_matrix(y_test, y_pred, save_path='confusion_matrix.png'):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn', 
                xticklabels=['Ham', 'Spam'],
                yticklabels=['Ham', 'Spam'],
                cbar_kws={'label': 'Count'},
                annot_kws={'size': 16, 'weight': 'bold'})
    plt.title('Confusion Matrix - Naive Bayes Spam Detector', 
              fontsize=14, fontweight='bold', pad=20)
    plt.ylabel('Actual Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """Main function to train and evaluate the spam detector."""
    print("SMS Spam Detection - Training Started")
    print("=" * 50)
    
    # Load data
    print("\n[1/6] Loading dataset...")
    X, y = load_and_preprocess_data('spam.csv')
    print(f"✓ Loaded {len(X)} messages")
    
    # Split data
    print("\n[2/6] Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"✓ Training: {len(X_train)}, Testing: {len(X_test)}")
    
    # Create and train pipeline
    print("\n[3/6] Training model...")
    pipeline = create_pipeline()
    pipeline.fit(X_train, y_train)
    print("✓ Training completed")
    
    # Make predictions
    print("\n[4/6] Evaluating model...")
    y_pred = pipeline.predict(X_test)
    metrics = evaluate_model(y_test, y_pred)
    
    print(f"\nResults:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-Score:  {metrics['f1_score']:.4f}")
    
    # Plot confusion matrix
    print("\n[5/6] Generating visualizations...")
    plot_confusion_matrix(y_test, y_pred)
    print("✓ Saved confusion_matrix.png")
    
    # Save model
    print("\n[6/6] Saving model...")
    with open('spam_detector_pipeline.pkl', 'wb') as f:
        pickle.dump(pipeline, f)
    print("✓ Saved spam_detector_pipeline.pkl")
    
    print("\n" + "=" * 50)
    print("Training completed successfully!")
    
    return pipeline

def predict_message(pipeline, message):
    """Predict if a message is spam or ham."""
    cleaned = clean_text(message)
    prediction = pipeline.predict([cleaned])[0]
    probability = pipeline.predict_proba([cleaned])[0]
    
    label = "SPAM" if prediction == 1 else "HAM"
    confidence = probability[prediction] * 100
    
    return label, confidence

if __name__ == "__main__":
    # Train the model
    pipeline = main()
    
    # Demo predictions
    print("\n" + "=" * 50)
    print("Demo: Testing with sample messages")
    print("=" * 50)
    
    test_messages = [
        "Congratulations! You've won a $1000 gift card. Click here now!",
        "Hey, are we still meeting for lunch tomorrow?",
        "FREE entry to win cash prizes! Text WIN to 85233 now!",
        "Can you pick up some milk on your way home?"
    ]
    
    for msg in test_messages:
        label, confidence = predict_message(pipeline, msg)
        print(f"\n[{label}] {confidence:.1f}% - {msg[:60]}...")
