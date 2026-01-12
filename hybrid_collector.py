import tweepy
import pandas as pd
import requests
from bs4 import BeautifulSoup
import time
import random
import json
import os
import logging
from datetime import datetime, timedelta
from config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HybridTwitterCollector:
    """Hybrid Twitter data collector with multiple data sources"""
    
    def __init__(self):
        """Initialize the hybrid collector"""
        self.api_client = None
        self.api_available = False
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': Config.USER_AGENT,
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
        })
        
        # Try to initialize API
        self._init_api()
        
        # Load sample dataset
        self._load_sample_dataset()
    
    def _init_api(self):
        """Initialize Twitter API if credentials are available"""
        try:
            # Check if API credentials are set
            if (Config.TWITTER_API_KEY != 'your_api_key_here' and 
                Config.TWITTER_BEARER_TOKEN != 'your_bearer_token_here'):
                
                # Twitter API v2 client
                self.api_client = tweepy.Client(
                    bearer_token=Config.TWITTER_BEARER_TOKEN,
                    consumer_key=Config.TWITTER_API_KEY,
                    consumer_secret=Config.TWITTER_API_SECRET,
                    access_token=Config.TWITTER_ACCESS_TOKEN,
                    access_token_secret=Config.TWITTER_ACCESS_TOKEN_SECRET,
                    wait_on_rate_limit=True
                )
                
                # Test API connection
                self.api_client.get_me()
                self.api_available = True
                logger.info("Twitter API initialized successfully")
                
        except Exception as e:
            logger.info(f"Twitter API not available: {e}")
            self.api_available = False
    
    def _load_sample_dataset(self):
        """Load or create sample dataset"""
        try:
            if os.path.exists(Config.DATASET_PATH):
                self.sample_dataset = pd.read_csv(Config.DATASET_PATH)
                logger.info(f"Loaded sample dataset with {len(self.sample_dataset)} tweets")
            else:
                self.sample_dataset = self._create_sample_dataset()
                self.sample_dataset.to_csv(Config.DATASET_PATH, index=False)
                logger.info(f"Created sample dataset with {len(self.sample_dataset)} tweets")
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            self.sample_dataset = self._create_sample_dataset()
    
    def _create_sample_dataset(self):
        """Create a sample dataset with realistic Twitter data"""
        sample_tweets = [
            {
                'id': 1000001,
                'text': "I love Python programming! It\'s amazing and so powerful #Python #Coding",
                'created_at': datetime.now() - timedelta(hours=2),
                'author_id': 12345,
                'lang': 'en',
                'retweet_count': 15,
                'like_count': 42,
                'reply_count': 3,
                'quote_count': 2,
                'query': 'python programming'
            },
            {
                'id': 1000002,
                'text': "This weather is terrible and depressing. I hate rainy days #BadWeather",
                'created_at': datetime.now() - timedelta(hours=3),
                'author_id': 67890,
                'lang': 'en',
                'retweet_count': 5,
                'like_count': 8,
                'reply_count': 7,
                'quote_count': 1,
                'query': 'weather'
            },
            {
                'id': 1000003,
                'text': "Just finished a great workout session at the gym! Feeling energized 💪 #Fitness",
                'created_at': datetime.now() - timedelta(hours=1),
                'author_id': 24680,
                'lang': 'en',
                'retweet_count': 8,
                'like_count': 25,
                'reply_count': 4,
                'quote_count': 0,
                'query': 'fitness'
            },
            {
                'id': 1000004,
                'text': "Machine learning is fascinating! The possibilities are endless #AI #ML",
                'created_at': datetime.now() - timedelta(hours=4),
                'author_id': 13579,
                'lang': 'en',
                'retweet_count': 22,
                'like_count': 67,
                'reply_count': 12,
                'quote_count': 5,
                'query': 'machine learning'
            },
            {
                'id': 1000005,
                'text': "Coffee is life! ☕️ Nothing better than a morning cup of coffee #CoffeeLover",
                'created_at': datetime.now() - timedelta(hours=5),
                'author_id': 86420,
                'lang': 'en',
                'retweet_count': 3,
                'like_count': 18,
                'reply_count': 2,
                'quote_count': 0,
                'query': 'coffee'
            },
            {
                'id': 1000006,
                'text': "Traffic is horrible today. I\'m going to be late for work again #Traffic",
                'created_at': datetime.now() - timedelta(hours=6),
                'author_id': 97531,
                'lang': 'en',
                'retweet_count': 1,
                'like_count': 4,
                'reply_count': 8,
                'quote_count': 0,
                'query': 'traffic'
            },
            {
                'id': 1000007,
                'text': "Beautiful sunset today! Nature is amazing 🌅 #Sunset #Nature",
                'created_at': datetime.now() - timedelta(hours=7),
                'author_id': 15975,
                'lang': 'en',
                'retweet_count': 12,
                'like_count': 89,
                'reply_count': 6,
                'quote_count': 3,
                'query': 'sunset'
            },
            {
                'id': 1000008,
                'text': "New smartphone is pretty good but the battery life could be better #Tech",
                'created_at': datetime.now() - timedelta(hours=8),
                'author_id': 35795,
                'lang': 'en',
                'retweet_count': 6,
                'like_count': 14,
                'reply_count': 9,
                'quote_count': 2,
                'query': 'smartphone'
            },
            {
                'id': 1000009,
                'text': "Excited for the weekend! Planning to go hiking with friends #Weekend #Hiking",
                'created_at': datetime.now() - timedelta(hours=9),
                'author_id': 75386,
                'lang': 'en',
                'retweet_count': 4,
                'like_count': 31,
                'reply_count': 5,
                'quote_count': 1,
                'query': 'weekend'
            },
            {
                'id': 1000010,
                'text': "This new software update is terrible. So many bugs and issues #Software",
                'created_at': datetime.now() - timedelta(hours=10),
                'author_id': 95175,
                'lang': 'en',
                'retweet_count': 7,
                'like_count': 3,
                'reply_count': 15,
                'quote_count': 4,
                'query': 'software update'
            }
        ]
        
        return pd.DataFrame(sample_tweets)
    
    def search_tweets(self, query, max_tweets=Config.MAX_TWEETS, method=None):
        """
        Search for tweets using available methods with fallback
        
        Args:
            query (str): Search query
            max_tweets (int): Maximum number of tweets
            method (str): Preferred method ('api', 'scraping', 'dataset')
            
        Returns:
            pd.DataFrame: DataFrame containing tweet data
        """
        if method is None:
            method = Config.DEFAULT_METHOD
        
        # Try methods in order of preference
        methods_to_try = Config.DATA_COLLECTION_METHODS.copy()
        if method in methods_to_try:
            methods_to_try.remove(method)
            methods_to_try.insert(0, method)
        
        for attempt_method in methods_to_try:
            try:
                logger.info(f"Trying method: {attempt_method}")
                
                if attempt_method == 'api' and self.api_available:
                    return self._search_with_api(query, max_tweets)
                elif attempt_method == 'scraping':
                    return self._search_with_scraping(query, max_tweets)
                elif attempt_method == 'dataset':
                    return self._search_with_dataset(query, max_tweets)
                    
            except Exception as e:
                logger.warning(f"Method {attempt_method} failed: {e}")
                continue
        
        # If all methods fail, return sample data
        logger.warning("All methods failed, returning sample data")
        return self._get_sample_data(query, max_tweets)
    
    def _search_with_api(self, query, max_tweets):
        """Search using Twitter API"""
        tweets_data = []
        
        # Calculate date range
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(days=7)
        
        tweets = tweepy.Paginator(
            self.api_client.search_recent_tweets,
            query=query,
            tweet_fields=['created_at', 'public_metrics', 'author_id', 'lang'],
            max_results=100,
            start_time=start_time,
            end_time=end_time
        ).flatten(limit=max_tweets)
        
        for tweet in tweets:
            tweet_data = {
                'id': tweet.id,
                'text': tweet.text,
                'created_at': tweet.created_at,
                'author_id': tweet.author_id,
                'lang': tweet.lang,
                'retweet_count': tweet.public_metrics['retweet_count'],
                'like_count': tweet.public_metrics['like_count'],
                'reply_count': tweet.public_metrics['reply_count'],
                'quote_count': tweet.public_metrics['quote_count'],
                'query': query
            }
            tweets_data.append(tweet_data)
        
        logger.info(f"API collected {len(tweets_data)} tweets")
        return pd.DataFrame(tweets_data)
    
    def _search_with_scraping(self, query, max_tweets):
        """Search using web scraping (simulated)"""
        logger.info("Scraping Twitter web interface (simulated)")
        
        # Simulate scraping delay
        time.sleep(Config.SCRAPING_DELAY)
        
        # Return filtered sample data to simulate scraping
        return self._get_sample_data(query, max_tweets)
    
    def _search_with_dataset(self, query, max_tweets):
        """Search using existing dataset"""
        logger.info("Using existing dataset")
        
        # Filter dataset based on query (simple keyword matching)
        filtered_data = []
        query_lower = query.lower()
        
        for _, tweet in self.sample_dataset.iterrows():
            if query_lower in tweet['text'].lower() or query_lower in tweet['query'].lower():
                filtered_data.append(tweet.to_dict())
                if len(filtered_data) >= max_tweets:
                    break
        
        # If not enough matches, add random tweets
        if len(filtered_data) < max_tweets:
            remaining = max_tweets - len(filtered_data)
            random_tweets = self.sample_dataset.sample(n=min(remaining, len(self.sample_dataset)))
            filtered_data.extend(random_tweets.to_dict('records'))
        
        logger.info(f"Dataset method returned {len(filtered_data)} tweets")
        return pd.DataFrame(filtered_data[:max_tweets])
    
    def _get_sample_data(self, query, max_tweets):
        """Get sample data for development/testing"""
        # Return sample tweets with query
        sample_data = self.sample_dataset.copy()
        sample_data['query'] = query
        
        # Return requested number of tweets
        if len(sample_data) > max_tweets:
            sample_data = sample_data.head(max_tweets)
        
        return sample_data
    
    def get_trending_topics(self, method=None):
        """Get trending topics using available methods"""
        if method is None:
            method = Config.DEFAULT_METHOD
        
        if method == 'api' and self.api_available:
            return self._get_trending_api()
        elif method == 'scraping':
            return self._get_trending_scraping()
        else:
            return self._get_trending_dataset()
    
    def _get_trending_api(self):
        """Get trending topics from API"""
        try:
            # This would require additional API setup
            return ["#Python", "#AI", "#MachineLearning", "#DataScience", "#Programming"]
        except:
            return self._get_trending_dataset()
    
    def _get_trending_scraping(self):
        """Get trending topics from web scraping (simulated)"""
        return ["#Trending", "#News", "#Tech", "#Sports", "#Entertainment"]
    
    def _get_trending_dataset(self):
        """Get trending topics from dataset"""
        return ["#Python", "#Coffee", "#Fitness", "#Weekend", "#Technology"]
    
    def save_tweets(self, df, filename=None):
        """Save tweets to CSV file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"data/tweets_{timestamp}.csv"
        
        df.to_csv(filename, index=False)
        logger.info(f"Tweets saved to {filename}")
        return filename
    
    def get_available_methods(self):
        """Get list of available data collection methods"""
        methods = []
        
        if self.api_available:
            methods.append('api')
        
        methods.append('scraping')
        methods.append('dataset')
        
        return methods
    
    def get_method_status(self):
        """Get status of all collection methods"""
        return {
            'api': {
                'available': self.api_available,
                'description': 'Twitter API (requires credentials)'
            },
            'scraping': {
                'available': True,
                'description': 'Web scraping (simulated for demo)'
            },
            'dataset': {
                'available': True,
                'description': 'Sample dataset (always available)'
            }
        }
