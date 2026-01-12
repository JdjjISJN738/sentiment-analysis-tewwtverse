#!/usr/bin/env python3
"""
Twitter Sentiment Analysis - Main Application

This application analyzes Twitter sentiment for keywords and hashtags,
classifying tweets into positive/negative/neutral categories and
providing comprehensive summaries of public opinion.

Usage:
    python main.py --query "python programming" --tweets 500
    python main.py --query "#AI" --method ensemble --visualize
    python main.py --trending --tweets 1000
"""

import argparse
import sys
import os
import json
from datetime import datetime
import pandas as pd

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hybrid_collector import HybridTwitterCollector
from sentiment_analyzer import SentimentAnalyzer
from sentiment_summary import SentimentSummary
from config import Config

class TwitterSentimentApp:
    """Main application for Twitter sentiment analysis"""
    
    def __init__(self):
        """Initialize the application"""
        self.collector = HybridTwitterCollector()
        self.analyzer = SentimentAnalyzer()
        self.summarizer = SentimentSummary()
        
    def analyze_query(self, query, max_tweets=Config.MAX_TWEETS, 
                     sentiment_method='ensemble', data_method=None, save_results=True):
        """
        Analyze sentiment for a specific query
        
        Args:
            query (str): Search query
            max_tweets (int): Maximum number of tweets to analyze
            sentiment_method (str): Sentiment analysis method
            data_method (str): Data collection method ('api', 'scraping', 'dataset')
            save_results (bool): Whether to save results
            
        Returns:
            dict: Analysis results
        """
        print(f"🔍 Collecting tweets for query: '{query}'")
        print(f"📊 Maximum tweets to collect: {max_tweets}")
        
        # Collect tweets
        tweets_df = self.collector.search_tweets(query, max_tweets, data_method)
        
        if tweets_df.empty:
            print("❌ No tweets found for the query.")
            return None
        
        print(f"✅ Collected {len(tweets_df)} tweets")
        
        # Analyze sentiment
        print(f"🧠 Analyzing sentiment using method: {sentiment_method}")
        
        sentiment_results = []
        for idx, row in tweets_df.iterrows():
            result = self.analyzer.predict_sentiment(row['text'], method=sentiment_method)
            sentiment_results.append(result)
            
            # Progress indicator
            if (idx + 1) % 100 == 0:
                print(f"   Processed {idx + 1}/{len(tweets_df)} tweets...")
        
        # Add sentiment results to dataframe
        tweets_df['sentiment'] = [r['label'] for r in sentiment_results]
        tweets_df['sentiment_score'] = [r['score'] for r in sentiment_results]
        tweets_df['sentiment_method'] = [r['method'] for r in sentiment_results]
        
        print("✅ Sentiment analysis completed")
        
        # Generate summary
        print("📈 Generating summary and visualizations...")
        report = self.summarizer.generate_report(tweets_df, query)
        
        # Save results
        if save_results:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_file = f"results/sentiment_report_{query.replace(' ', '_')}_{timestamp}.json"
            
            with open(report_file, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            
            print(f"💾 Report saved to: {report_file}")
        
        # Print summary
        self.print_summary(report)
        
        return report
    
    def analyze_trending(self, max_tweets=Config.MAX_TWEETS):
        """
        Analyze sentiment for trending topics
        
        Args:
            max_tweets (int): Maximum tweets per trending topic
            
        Returns:
            list: List of analysis results for each trending topic
        """
        print("🔥 Getting trending topics...")
        
        trending_topics = self.collector.get_trending_topics()
        
        if not trending_topics:
            print("❌ Could not retrieve trending topics.")
            return []
        
        print(f"📊 Found {len(trending_topics)} trending topics")
        
        results = []
        for i, topic in enumerate(trending_topics[:5], 1):  # Analyze top 5
            print(f"\n--- Analyzing topic {i}/5: {topic} ---")
            
            try:
                report = self.analyze_query(
                    topic, 
                    max_tweets=max_tweets//5,  # Divide tweets among topics
                    save_results=False
                )
                
                if report:
                    results.append({
                        'topic': topic,
                        'summary': report['summary']
                    })
                    
            except Exception as e:
                print(f"❌ Error analyzing {topic}: {e}")
                continue
        
        # Save trending analysis
        if results:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            trending_file = f"results/trending_analysis_{timestamp}.json"
            
            with open(trending_file, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            
            print(f"\n💾 Trending analysis saved to: {trending_file}")
        
        return results
    
    def print_summary(self, report):
        """Print a formatted summary of the analysis"""
        summary = report['summary']
        
        print("\n" + "="*60)
        print("📊 TWITTER SENTIMENT ANALYSIS SUMMARY")
        print("="*60)
        
        print(f"🔍 Query: {summary['query']}")
        print(f"📅 Analysis Date: {summary['analysis_date']}")
        print(f"📈 Total Tweets Analyzed: {summary['total_tweets_analyzed']}")
        
        print(f"\n🎯 Sentiment Distribution:")
        dist = summary['sentiment_distribution']
        print(f"   Positive: {dist['positive']['count']} ({dist['positive']['percentage']:.1f}%)")
        print(f"   Negative: {dist['negative']['count']} ({dist['negative']['percentage']:.1f}%)")
        print(f"   Neutral:  {dist['neutral']['count']} ({dist['neutral']['percentage']:.1f}%)")
        
        print(f"\n🏆 Dominant Sentiment: {summary['dominant_sentiment_label'].upper()}")
        
        if summary['sentiment_scores']['average_score'] != 0:
            scores = summary['sentiment_scores']
            print(f"\n📊 Sentiment Scores:")
            print(f"   Average Score: {scores['average_score']:.3f}")
            print(f"   Max Score: {scores['max_score']:.3f}")
            print(f"   Min Score: {scores['min_score']:.3f}")
        
        print(f"\n📈 Top 5 Words:")
        for word, count in report['top_words_all'][:5]:
            print(f"   {word}: {count}")
        
        print(f"\n💾 Results saved to: {report['results_file']}")
        print(f"\n📊 Visualizations:")
        for viz_type, path in report['visualizations'].items():
            print(f"   {viz_type.replace('_', ' ').title()}: {path}")
        
        print("="*60)

def main():
    """Main function to run the application"""
    parser = argparse.ArgumentParser(
        description="Twitter Sentiment Analysis - Analyze public opinion on Twitter",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --query "python programming" --tweets 500
  python main.py --query "#AI" --method ensemble --visualize
  python main.py --trending --tweets 1000
  python main.py --query "climate change" --method textblob --no-save
        """
    )
    
    parser.add_argument(
        '--query', '-q',
        type=str,
        help='Search query (keywords, hashtags, etc.)'
    )
    
    parser.add_argument(
        '--tweets', '-t',
        type=int,
        default=Config.MAX_TWEETS,
        help=f'Maximum number of tweets to collect (default: {Config.MAX_TWEETS})'
    )
    
    parser.add_argument(
        '--method', '-m',
        type=str,
        choices=['textblob', 'vader', 'ensemble'],
        default='ensemble',
        help='Sentiment analysis method (default: ensemble)'
    )
    
    parser.add_argument(
        '--data-method', '-d',
        type=str,
        choices=['api', 'scraping', 'dataset'],
        help='Data collection method (default: auto-detect)'
    )
    
    parser.add_argument(
        '--trending',
        action='store_true',
        help='Analyze trending topics instead of a specific query'
    )
    
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='Do not save results to files'
    )
    
    parser.add_argument(
        '--version', '-v',
        action='version',
        version='Twitter Sentiment Analysis v1.0'
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.query and not args.trending:
        parser.error("Either --query or --trending must be specified")
    
    if args.query and args.trending:
        parser.error("Cannot specify both --query and --trending")
    
    # Create app and run analysis
    try:
        app = TwitterSentimentApp()
        
        # Show available methods
        if not args.trending:
            print("🔧 Available data collection methods:")
            status = app.collector.get_method_status()
            for method, info in status.items():
                status_icon = "✅" if info['available'] else "❌"
                print(f"   {status_icon} {method}: {info['description']}")
            print()
        
        if args.trending:
            print("🚀 Starting trending topics analysis...")
            results = app.analyze_trending(args.tweets)
            
            if results:
                print(f"\n✅ Analysis completed for {len(results)} trending topics")
            else:
                print("\n❌ No trending topics were analyzed")
                
        else:
            print("🚀 Starting sentiment analysis...")
            report = app.analyze_query(
                args.query,
                args.tweets,
                args.method,
                getattr(args, 'data_method', None),
                not args.no_save
            )
            
            if report:
                print("\n✅ Analysis completed successfully!")
            else:
                print("\n❌ Analysis failed")
                
    except KeyboardInterrupt:
        print("\n\n⚠️  Analysis interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
