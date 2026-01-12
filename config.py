import os

class Config:
    """Configuration settings for Twitter Sentiment Analysis"""
    
    # Twitter API credentials (optional - fallback methods available)
    TWITTER_API_KEY = os.getenv('TWITTER_API_KEY', 'your_api_key_here')
    TWITTER_API_SECRET = os.getenv('TWITTER_API_SECRET', 'your_api_secret_here')
    TWITTER_ACCESS_TOKEN = os.getenv('TWITTER_ACCESS_TOKEN', 'your_access_token_here')
    TWITTER_ACCESS_TOKEN_SECRET = os.getenv('TWITTER_ACCESS_TOKEN_SECRET', 'your_access_token_secret_here')
    TWITTER_BEARER_TOKEN = os.getenv('TWITTER_BEARER_TOKEN', 'your_bearer_token_here')
    
    # Data collection methods (priority order)
    DATA_COLLECTION_METHODS = ['api', 'scraping', 'dataset']
    DEFAULT_METHOD = 'scraping'  # Fallback when API unavailable
    
    # Web scraping settings
    SCRAPING_DELAY = 2  # Seconds between requests
    MAX_SCRAPE_ATTEMPTS = 3
    USER_AGENT = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    
    # Dataset settings
    DATASET_PATH = 'data/twitter_dataset.csv'
    SAMPLE_DATASET_SIZE = 1000
    
    # Sentiment analysis settings
    MAX_TWEETS = 1000  # Maximum number of tweets to analyze
    SENTIMENT_THRESHOLD = 0.1  # Threshold for neutral sentiment
    
    # Data storage
    DATA_DIR = 'data'
    RESULTS_DIR = 'results'
