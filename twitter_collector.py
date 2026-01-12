import tweepy
import pandas as pd
import time
from datetime import datetime, timedelta
from config import Config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TwitterCollector:
    """Collects tweets from Twitter using Tweepy API"""
    
    def __init__(self):
        """Initialize Twitter API client"""
        self.client = None
        self.api = None
        self._authenticate()
    
    def _authenticate(self):
        """Authenticate with Twitter API"""
        try:
            # Twitter API v2 client
            self.client = tweepy.Client(
                bearer_token=Config.TWITTER_BEARER_TOKEN,
                consumer_key=Config.TWITTER_API_KEY,
                consumer_secret=Config.TWITTER_API_SECRET,
                access_token=Config.TWITTER_ACCESS_TOKEN,
                access_token_secret=Config.TWITTER_ACCESS_TOKEN_SECRET,
                wait_on_rate_limit=True
            )
            
            # Twitter API v1.1 for additional features
            auth = tweepy.OAuth1UserHandler(
                Config.TWITTER_API_KEY,
                Config.TWITTER_API_SECRET,
                Config.TWITTER_ACCESS_TOKEN,
                Config.TWITTER_ACCESS_TOKEN_SECRET
            )
            self.api = tweepy.API(auth, wait_on_rate_limit=True)
            
            logger.info("Successfully authenticated with Twitter API")
            
        except Exception as e:
            logger.error(f"Authentication failed: {e}")
            raise
    
    def search_tweets(self, query, max_tweets=Config.MAX_TWEETS, days_back=7):
        """
        Search for tweets based on query
        
        Args:
            query (str): Search query (keywords, hashtags, etc.)
            max_tweets (int): Maximum number of tweets to collect
            days_back (int): Number of days back to search
        
        Returns:
            pd.DataFrame: DataFrame containing tweet data
        """
        tweets_data = []
        
        # Calculate date range
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(days=days_back)
        
        try:
            # Use Twitter API v2 for recent search
            tweets = tweepy.Paginator(
                self.client.search_recent_tweets,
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
                
            logger.info(f"Collected {len(tweets_data)} tweets for query: {query}")
            
        except Exception as e:
            logger.error(f"Error collecting tweets: {e}")
            # Fallback to API v1.1 if v2 fails
            return self._search_tweets_v1(query, max_tweets)
        
        return pd.DataFrame(tweets_data)
    
    def _search_tweets_v1(self, query, max_tweets):
        """Fallback method using Twitter API v1.1"""
        tweets_data = []
        
        try:
            tweets = tweepy.Cursor(
                self.api.search_tweets,
                q=query,
                lang='en',
                result_type='recent',
                include_entities=True,
                tweet_mode='extended'
            ).items(max_tweets)
            
            for tweet in tweets:
                tweet_data = {
                    'id': tweet.id,
                    'text': tweet.full_text,
                    'created_at': tweet.created_at,
                    'author_id': tweet.user.id,
                    'lang': tweet.lang,
                    'retweet_count': tweet.retweet_count,
                    'like_count': tweet.favorite_count,
                    'reply_count': 0,  # Not available in v1.1
                    'quote_count': 0,  # Not available in v1.1
                    'query': query
                }
                tweets_data.append(tweet_data)
                
        except Exception as e:
            logger.error(f"Error with v1.1 API: {e}")
            
        return pd.DataFrame(tweets_data)
    
    def get_trending_topics(self, woeid=1):
        """
        Get trending topics for a location
        
        Args:
            woeid (int): Where On Earth ID (1 = Worldwide)
        
        Returns:
            list: List of trending topics
        """
        try:
            trends = self.api.get_place_trends(woeid)[0]['trends']
            return [trend['name'] for trend in trends[:10]]
        except Exception as e:
            logger.error(f"Error getting trending topics: {e}")
            return []
    
    def save_tweets(self, df, filename=None):
        """
        Save tweets to CSV file
        
        Args:
            df (pd.DataFrame): DataFrame containing tweets
            filename (str): Optional filename
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"data/tweets_{timestamp}.csv"
        
        df.to_csv(filename, index=False)
        logger.info(f"Tweets saved to {filename}")
        return filename
