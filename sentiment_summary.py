import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import re
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SentimentSummary:
    """Generates summaries and visualizations for sentiment analysis results"""
    
    def __init__(self):
        """Initialize the sentiment summary generator"""
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def analyze_sentiment_distribution(self, df, sentiment_column='sentiment'):
        """
        Analyze the distribution of sentiments
        
        Args:
            df (pd.DataFrame): DataFrame with sentiment results
            sentiment_column (str): Name of sentiment column
            
        Returns:
            dict: Sentiment distribution statistics
        """
        sentiment_counts = df[sentiment_column].value_counts()
        total_tweets = len(df)
        
        distribution = {
            'total_tweets': total_tweets,
            'positive': {
                'count': sentiment_counts.get('positive', 0),
                'percentage': (sentiment_counts.get('positive', 0) / total_tweets) * 100
            },
            'negative': {
                'count': sentiment_counts.get('negative', 0),
                'percentage': (sentiment_counts.get('negative', 0) / total_tweets) * 100
            },
            'neutral': {
                'count': sentiment_counts.get('neutral', 0),
                'percentage': (sentiment_counts.get('neutral', 0) / total_tweets) * 100
            }
        }
        
        return distribution
    
    def generate_sentiment_summary(self, df, query):
        """
        Generate a comprehensive sentiment summary
        
        Args:
            df (pd.DataFrame): DataFrame with tweets and sentiment results
            query (str): Search query
            
        Returns:
            dict: Comprehensive sentiment summary
        """
        distribution = self.analyze_sentiment_distribution(df)
        
        # Calculate average sentiment score
        if 'sentiment_score' in df.columns:
            avg_score = df['sentiment_score'].mean()
            max_score = df['sentiment_score'].max()
            min_score = df['sentiment_score'].min()
        else:
            avg_score = max_score = min_score = 0
        
        # Engagement metrics by sentiment
        engagement_by_sentiment = {}
        for sentiment in ['positive', 'negative', 'neutral']:
            sentiment_df = df[df['sentiment'] == sentiment]
            if not sentiment_df.empty:
                engagement_by_sentiment[sentiment] = {
                    'avg_likes': sentiment_df['like_count'].mean(),
                    'avg_retweets': sentiment_df['retweet_count'].mean(),
                    'avg_replies': sentiment_df['reply_count'].mean(),
                    'total_engagement': sentiment_df[['like_count', 'retweet_count', 'reply_count']].sum().sum()
                }
        
        summary = {
            'query': query,
            'analysis_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_tweets_analyzed': distribution['total_tweets'],
            'sentiment_distribution': distribution,
            'sentiment_scores': {
                'average_score': avg_score,
                'max_score': max_score,
                'min_score': min_score
            },
            'engagement_by_sentiment': engagement_by_sentiment,
            'dominant_sentiment': max(distribution['positive']['percentage'], 
                                    distribution['negative']['percentage'], 
                                    distribution['neutral']['percentage'])
        }
        
        # Determine dominant sentiment
        if distribution['positive']['percentage'] > distribution['negative']['percentage'] and \
           distribution['positive']['percentage'] > distribution['neutral']['percentage']:
            summary['dominant_sentiment_label'] = 'positive'
        elif distribution['negative']['percentage'] > distribution['neutral']['percentage']:
            summary['dominant_sentiment_label'] = 'negative'
        else:
            summary['dominant_sentiment_label'] = 'neutral'
        
        return summary
    
    def create_sentiment_pie_chart(self, distribution, save_path=None):
        """
        Create a pie chart showing sentiment distribution
        
        Args:
            distribution (dict): Sentiment distribution data
            save_path (str): Path to save the chart
            
        Returns:
            plt: matplotlib plot object
        """
        labels = ['Positive', 'Negative', 'Neutral']
        sizes = [
            distribution['positive']['percentage'],
            distribution['negative']['percentage'],
            distribution['neutral']['percentage']
        ]
        colors = ['#2ecc71', '#e74c3c', '#95a5a6']
        
        fig, ax = plt.subplots(figsize=(10, 8))
        wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                                         startangle=90, textprops={'fontsize': 12})
        
        ax.set_title('Sentiment Distribution', fontsize=16, fontweight='bold', pad=20)
        
        # Add total tweets in the center
        centre_circle = plt.Circle((0,0), 0.70, fc='white')
        fig.gca().add_artist(centre_circle)
        
        total_text = f"Total Tweets\n{distribution['total_tweets']}"
        plt.text(0, 0, total_text, ha='center', va='center', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Pie chart saved to {save_path}")
        
        return plt
    
    def create_sentiment_bar_chart(self, df, save_path=None):
        """
        Create a bar chart showing sentiment counts
        
        Args:
            df (pd.DataFrame): DataFrame with sentiment data
            save_path (str): Path to save the chart
            
        Returns:
            plt: matplotlib plot object
        """
        sentiment_counts = df['sentiment'].value_counts()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = {'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'}
        
        bars = ax.bar(sentiment_counts.index, sentiment_counts.values, 
                     color=[colors.get(sentiment, '#3498db') for sentiment in sentiment_counts.index])
        
        ax.set_title('Sentiment Count Distribution', fontsize=16, fontweight='bold')
        ax.set_xlabel('Sentiment', fontsize=12)
        ax.set_ylabel('Number of Tweets', fontsize=12)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}', ha='center', va='bottom', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Bar chart saved to {save_path}")
        
        return plt
    
    def create_word_cloud(self, df, sentiment_filter=None, save_path=None):
        """
        Create word cloud for tweets
        
        Args:
            df (pd.DataFrame): DataFrame with tweet text
            sentiment_filter (str): Filter by sentiment ('positive', 'negative', 'neutral')
            save_path (str): Path to save the word cloud
            
        Returns:
            WordCloud: WordCloud object
        """
        if sentiment_filter:
            filtered_df = df[df['sentiment'] == sentiment_filter]
            title = f"Word Cloud - {sentiment_filter.capitalize()} Sentiment"
        else:
            filtered_df = df
            title = "Word Cloud - All Tweets"
        
        # Combine all text
        text = ' '.join(filtered_df['text'].astype(str))
        
        # Remove URLs and mentions
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Create word cloud
        wordcloud = WordCloud(width=800, height=400, background_color='white',
                            max_words=100, colormap='viridis').generate(text)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Word cloud saved to {save_path}")
        
        return wordcloud
    
    def get_top_words(self, df, sentiment_filter=None, top_n=20):
        """
        Get top words by frequency
        
        Args:
            df (pd.DataFrame): DataFrame with tweet text
            sentiment_filter (str): Filter by sentiment
            top_n (int): Number of top words to return
            
        Returns:
            list: List of (word, count) tuples
        """
        if sentiment_filter:
            filtered_df = df[df['sentiment'] == sentiment_filter]
        else:
            filtered_df = df
        
        # Combine and clean text
        all_text = ' '.join(filtered_df['text'].astype(str))
        all_text = re.sub(r'http\S+|www\S+|https\S+', '', all_text, flags=re.MULTILINE)
        all_text = re.sub(r'@\w+|#\w+', '', all_text)
        all_text = re.sub(r'[^a-zA-Z\s]', '', all_text).lower()
        
        words = all_text.split()
        word_counts = Counter(words)
        
        # Remove common stop words
        stop_words = {'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 
                     'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 
                     'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 
                     'must', 'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 
                     'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his', 
                     'its', 'our', 'their', 'a', 'an'}
        
        for stop_word in stop_words:
            if stop_word in word_counts:
                del word_counts[stop_word]
        
        return word_counts.most_common(top_n)
    
    def generate_report(self, df, query, output_dir='results'):
        """
        Generate a complete sentiment analysis report
        
        Args:
            df (pd.DataFrame): DataFrame with sentiment results
            query (str): Search query
            output_dir (str): Directory to save results
            
        Returns:
            dict: Complete report
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Generate summary
        summary = self.generate_sentiment_summary(df, query)
        
        # Create visualizations
        pie_chart_path = f"{output_dir}/sentiment_pie_{timestamp}.png"
        bar_chart_path = f"{output_dir}/sentiment_bar_{timestamp}.png"
        wordcloud_path = f"{output_dir}/wordcloud_{timestamp}.png"
        
        self.create_sentiment_pie_chart(summary['sentiment_distribution'], pie_chart_path)
        self.create_sentiment_bar_chart(df, bar_chart_path)
        self.create_word_cloud(df, save_path=wordcloud_path)
        
        # Get top words
        top_words = self.get_top_words(df)
        top_positive_words = self.get_top_words(df, 'positive')
        top_negative_words = self.get_top_words(df, 'negative')
        
        # Save results
        results_df = df.copy()
        results_path = f"{output_dir}/sentiment_results_{timestamp}.csv"
        results_df.to_csv(results_path, index=False)
        
        # Create report
        report = {
            'summary': summary,
            'top_words_all': top_words,
            'top_words_positive': top_positive_words,
            'top_words_negative': top_negative_words,
            'visualizations': {
                'pie_chart': pie_chart_path,
                'bar_chart': bar_chart_path,
                'wordcloud': wordcloud_path
            },
            'results_file': results_path,
            'timestamp': timestamp
        }
        
        logger.info(f"Complete report generated for query: {query}")
        return report
