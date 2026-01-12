#!/usr/bin/env python3
"""
Example usage of the Twitter Sentiment Analysis application

This file demonstrates how to use the Twitter Sentiment Analysis
components individually or together.
"""

import os
import sys
import pandas as pd

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from twitter_collector import TwitterCollector
from sentiment_analyzer import SentimentAnalyzer
from sentiment_summary import SentimentSummary

def example_basic_sentiment_analysis():
    """Example: Basic sentiment analysis of a single text"""
    print("=== Basic Sentiment Analysis Example ===")
    
    analyzer = SentimentAnalyzer()
    
    texts = [
        "I love Python programming! It's amazing!",
        "This weather is terrible and depressing.",
        "The meeting was scheduled for 3 PM.",
        "Wow! This new feature is absolutely fantastic! 🎉",
        "I'm not sure how I feel about this update."
    ]
    
    for text in texts:
        result = analyzer.predict_sentiment(text, method='ensemble')
        print(f"Text: {text}")
        print(f"Sentiment: {result['label']} (Score: {result['score']:.3f})")
        print("-" * 50)

def example_tweet_collection():
    """Example: Collect tweets for a specific query"""
    print("\n=== Tweet Collection Example ===")
    
    try:
        collector = TwitterCollector()
        
        # Search for tweets about Python
        query = "python programming"
        tweets_df = collector.search_tweets(query, max_tweets=10)
        
        if not tweets_df.empty:
            print(f"Collected {len(tweets_df)} tweets for query: {query}")
            print("\nSample tweets:")
            for idx, row in tweets_df.head(3).iterrows():
                print(f"Tweet {idx + 1}: {row['text'][:100]}...")
                print(f"Likes: {row['like_count']}, Retweets: {row['retweet_count']}")
                print("-" * 30)
        else:
            print("No tweets found.")
            
    except Exception as e:
        print(f"Error collecting tweets: {e}")
        print("Note: This requires valid Twitter API credentials in config.py")

def example_full_analysis():
    """Example: Complete sentiment analysis workflow"""
    print("\n=== Full Analysis Example ===")
    
    # Sample tweet data (simulating collected tweets)
    sample_tweets = [
        "Python is the best programming language ever! So powerful and easy to learn.",
        "I hate debugging Python code. The errors are so confusing!",
        "Just finished a Python project. It was okay.",
        "Machine learning with Python is absolutely incredible! 🚀",
        "Python's syntax is clean, but the performance can be slow sometimes.",
        "Love the Python community! So helpful and supportive.",
        "This Python library is terrible. Poor documentation and buggy.",
        "Setting up Python environment was straightforward.",
        "Python vs JavaScript: Both have their pros and cons.",
        "Excited about the new Python features! Can't wait to try them!"
    ]
    
    # Create DataFrame
    df = pd.DataFrame({
        'text': sample_tweets,
        'like_count': [10, 5, 3, 25, 8, 15, 2, 4, 12, 20],
        'retweet_count': [2, 1, 0, 8, 1, 4, 0, 1, 3, 6],
        'reply_count': [1, 2, 0, 3, 1, 2, 1, 0, 1, 2],
        'query': 'python programming'
    })
    
    # Analyze sentiment
    analyzer = SentimentAnalyzer()
    sentiment_results = []
    
    for text in df['text']:
        result = analyzer.predict_sentiment(text, method='ensemble')
        sentiment_results.append(result)
    
    # Add results to DataFrame
    df['sentiment'] = [r['label'] for r in sentiment_results]
    df['sentiment_score'] = [r['score'] for r in sentiment_results]
    
    print("Sentiment Analysis Results:")
    for idx, row in df.iterrows():
        print(f"Tweet: {row['text'][:50]}...")
        print(f"Sentiment: {row['sentiment']} (Score: {row['sentiment_score']:.3f})")
        print("-" * 50)
    
    # Generate summary
    summarizer = SentimentSummary()
    summary = summarizer.generate_sentiment_summary(df, 'python programming')
    
    print(f"\nSummary:")
    print(f"Total tweets: {summary['total_tweets_analyzed']}")
    print(f"Positive: {summary['sentiment_distribution']['positive']['percentage']:.1f}%")
    print(f"Negative: {summary['sentiment_distribution']['negative']['percentage']:.1f}%")
    print(f"Neutral: {summary['sentiment_distribution']['neutral']['percentage']:.1f}%")
    print(f"Dominant sentiment: {summary['dominant_sentiment_label']}")

def example_different_methods():
    """Example: Compare different sentiment analysis methods"""
    print("\n=== Comparing Different Methods ===")
    
    analyzer = SentimentAnalyzer()
    text = "I really love this new Python library! It's amazing and so helpful!"
    
    methods = ['textblob', 'vader', 'ensemble']
    
    print(f"Analyzing: '{text}'")
    print("-" * 50)
    
    for method in methods:
        result = analyzer.predict_sentiment(text, method=method)
        print(f"Method: {method.capitalize()}")
        print(f"Sentiment: {result['label']}")
        print(f"Score: {result['score']:.3f}")
        
        if method == 'ensemble' and 'textblob' in result:
            print(f"  TextBlob: {result['textblob']['label']} ({result['textblob']['score']:.3f})")
            print(f"  VADER: {result['vader']['label']} ({result['vader']['score']:.3f})")
        
        print("-" * 30)

def example_training_custom_model():
    """Example: Train a custom sentiment analysis model"""
    print("\n=== Training Custom Model Example ===")
    
    # Sample labeled data
    training_data = pd.DataFrame({
        'text': [
            "I love this product! It's amazing!",
            "This is terrible. I hate it.",
            "It's okay, nothing special.",
            "Absolutely fantastic! Best purchase ever!",
            "Poor quality, very disappointed.",
            "Average product, meets expectations.",
            "Outstanding quality and service!",
            "Worst experience ever. Avoid!",
            "Good value for money.",
            "Not worth the price."
        ],
        'label': [
            'positive', 'negative', 'neutral', 'positive', 'negative',
            'neutral', 'positive', 'negative', 'positive', 'negative'
        ]
    })
    
    analyzer = SentimentAnalyzer()
    
    # Prepare data and train model
    X, y = analyzer.prepare_training_data(training_data, text_column='text', label_column='label')
    results = analyzer.train_model(X, y, model_type='naive_bayes')
    
    print(f"Model trained successfully!")
    print(f"Accuracy: {results['accuracy']:.3f}")
    print(f"Model type: {results['model_type']}")
    
    # Test the trained model
    test_text = "This is a great product!"
    prediction = analyzer.predict_sentiment(test_text, method='model')
    print(f"\nTest prediction for '{test_text}':")
    print(f"Sentiment: {prediction['label']} (Score: {prediction['score']:.3f})")

def main():
    """Run all examples"""
    print("🐍 Twitter Sentiment Analysis - Usage Examples")
    print("=" * 60)
    
    # Run examples
    example_basic_sentiment_analysis()
    example_tweet_collection()
    example_full_analysis()
    example_different_methods()
    example_training_custom_model()
    
    print("\n" + "=" * 60)
    print("✅ All examples completed!")
    print("\nTo run the main application:")
    print("python main.py --query 'python programming' --tweets 100")
    print("python main.py --trending --tweets 500")

if __name__ == "__main__":
    main()
