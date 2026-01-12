import nltk
import re
import pandas as pd
import numpy as np
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import pickle
import logging
from config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SentimentAnalyzer:
    """Analyzes sentiment of tweets using NLTK and Scikit-learn"""
    
    def __init__(self):
        """Initialize the sentiment analyzer"""
        self.vectorizer = None
        self.model = None
        self.model_type = 'naive_bayes'
        self._download_nltk_data()
        
    def _download_nltk_data(self):
        """Download required NLTK data"""
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
            
        try:
            nltk.data.find('taggers/averaged_perceptron_tagger')
        except LookupError:
            nltk.download('averaged_perceptron_tagger')
            
        try:
            nltk.data.find('corpora/vader_lexicon')
        except LookupError:
            nltk.download('vader_lexicon')
    
    def preprocess_text(self, text):
        """
        Clean and preprocess text data
        
        Args:
            text (str): Input text
            
        Returns:
            str: Cleaned text
        """
        if pd.isna(text):
            return ""
            
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove user mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove special characters, numbers, and extra whitespace
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Convert to lowercase
        text = text.lower()
        
        return text
    
    def get_textblob_sentiment(self, text):
        """
        Get sentiment using TextBlob
        
        Args:
            text (str): Input text
            
        Returns:
            tuple: (sentiment_label, sentiment_score)
        """
        try:
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            
            if polarity > Config.SENTIMENT_THRESHOLD:
                label = 'positive'
            elif polarity < -Config.SENTIMENT_THRESHOLD:
                label = 'negative'
            else:
                label = 'neutral'
                
            return label, polarity
        except:
            return 'neutral', 0.0
    
    def get_vader_sentiment(self, text):
        """
        Get sentiment using VADER (NLTK)
        
        Args:
            text (str): Input text
            
        Returns:
            tuple: (sentiment_label, sentiment_score)
        """
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        
        try:
            sia = SentimentIntensityAnalyzer()
            scores = sia.polarity_scores(text)
            compound = scores['compound']
            
            if compound > Config.SENTIMENT_THRESHOLD:
                label = 'positive'
            elif compound < -Config.SENTIMENT_THRESHOLD:
                label = 'negative'
            else:
                label = 'neutral'
                
            return label, compound
        except:
            return 'neutral', 0.0
    
    def prepare_training_data(self, df, text_column='text', label_column=None):
        """
        Prepare data for training
        
        Args:
            df (pd.DataFrame): Input dataframe
            text_column (str): Name of text column
            label_column (str): Name of label column (if available)
            
        Returns:
            tuple: (X, y) features and labels
        """
        # Preprocess text
        df['cleaned_text'] = df[text_column].apply(self.preprocess_text)
        
        # Remove empty texts
        df = df[df['cleaned_text'].str.len() > 0]
        
        X = df['cleaned_text']
        
        if label_column and label_column in df.columns:
            y = df[label_column]
        else:
            # Use TextBlob to generate labels for unsupervised learning
            y = []
            for text in X:
                label, _ = self.get_textblob_sentiment(text)
                y.append(label)
            y = pd.Series(y)
        
        return X, y
    
    def train_model(self, X, y, model_type='naive_bayes', test_size=0.2):
        """
        Train sentiment classification model
        
        Args:
            X (pd.Series): Training text data
            y (pd.Series): Training labels
            model_type (str): Type of model to train
            test_size (float): Proportion of data for testing
            
        Returns:
            dict: Training results
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Vectorize text
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words='english',
            min_df=2,
            max_df=0.8
        )
        
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        # Choose model
        if model_type == 'naive_bayes':
            self.model = MultinomialNB()
        elif model_type == 'logistic_regression':
            self.model = LogisticRegression(random_state=42, max_iter=1000)
        elif model_type == 'svm':
            self.model = SVC(random_state=42, probability=True)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Train model
        self.model.fit(X_train_vec, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_vec)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        
        self.model_type = model_type
        
        results = {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'model_type': model_type
        }
        
        logger.info(f"Model trained successfully. Accuracy: {accuracy:.3f}")
        return results
    
    def predict_sentiment(self, texts, method='ensemble'):
        """
        Predict sentiment for given texts
        
        Args:
            texts (list or str): Input text(s)
            method (str): Method to use ('textblob', 'vader', 'model', 'ensemble')
            
        Returns:
            list: List of sentiment predictions
        """
        if isinstance(texts, str):
            texts = [texts]
        
        results = []
        
        for text in texts:
            cleaned_text = self.preprocess_text(text)
            
            if method == 'textblob':
                label, score = self.get_textblob_sentiment(cleaned_text)
                results.append({'label': label, 'score': score, 'method': 'textblob'})
                
            elif method == 'vader':
                label, score = self.get_vader_sentiment(cleaned_text)
                results.append({'label': label, 'score': score, 'method': 'vader'})
                
            elif method == 'model' and self.model is not None:
                vec = self.vectorizer.transform([cleaned_text])
                pred = self.model.predict(vec)[0]
                proba = self.model.predict_proba(vec)[0]
                score = max(proba) - 1/len(proba)  # Normalize to [-1, 1]
                results.append({'label': pred, 'score': score, 'method': 'model'})
                
            elif method == 'ensemble':
                # Combine all methods
                tb_label, tb_score = self.get_textblob_sentiment(cleaned_text)
                vader_label, vader_score = self.get_vader_sentiment(cleaned_text)
                
                # Average scores
                avg_score = (tb_score + vader_score) / 2
                
                if avg_score > Config.SENTIMENT_THRESHOLD:
                    final_label = 'positive'
                elif avg_score < -Config.SENTIMENT_THRESHOLD:
                    final_label = 'negative'
                else:
                    final_label = 'neutral'
                
                results.append({
                    'label': final_label,
                    'score': avg_score,
                    'method': 'ensemble',
                    'textblob': {'label': tb_label, 'score': tb_score},
                    'vader': {'label': vader_label, 'score': vader_score}
                })
                
            else:
                results.append({'label': 'neutral', 'score': 0.0, 'method': 'default'})
        
        return results[0] if len(results) == 1 else results
    
    def save_model(self, filepath):
        """Save trained model and vectorizer"""
        if self.model is None:
            raise ValueError("No model to save")
            
        model_data = {
            'model': self.model,
            'vectorizer': self.vectorizer,
            'model_type': self.model_type
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load trained model and vectorizer"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.vectorizer = model_data['vectorizer']
        self.model_type = model_data['model_type']
        
        logger.info(f"Model loaded from {filepath}")
