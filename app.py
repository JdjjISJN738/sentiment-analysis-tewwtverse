#!/usr/bin/env python3
"""
Real-time Twitter Sentiment Analysis Web Application

This Flask application provides a web interface for real-time sentiment analysis
with live updates, interactive visualizations, and professional UI.
"""

import os
import sys
import json
import threading
import time
import numpy as np
import pandas as pd
from datetime import datetime
from flask import Flask, render_template, request, jsonify, session
from flask_socketio import SocketIO, emit

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hybrid_collector import HybridTwitterCollector
from sentiment_analyzer import SentimentAnalyzer
from sentiment_summary import SentimentSummary
from config import Config

app = Flask(__name__)
app.config['SECRET_KEY'] = 'sentiment_analysis_secret_key_2024'
socketio = SocketIO(app, cors_allowed_origins="*")

# Global variables for real-time analysis
current_analysis = None
analysis_thread = None
analysis_progress = {'processed': 0, 'total': 0, 'status': 'idle'}

def convert_numpy_types(obj):
    """Convert NumPy types to native Python types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif pd.isna(obj):
        return None
    return obj

class RealTimeSentimentApp:
    """Real-time sentiment analysis application"""
    
    def __init__(self):
        self.collector = HybridTwitterCollector()
        self.analyzer = SentimentAnalyzer()
        self.summarizer = SentimentSummary()
        self.is_running = False
        
    def analyze_with_progress(self, query, max_tweets=100, sentiment_method='ensemble', data_method=None):
        """Analyze sentiment with real-time progress updates"""
        global analysis_progress
        
        try:
            # Initialize progress
            analysis_progress['status'] = 'collecting'
            analysis_progress['processed'] = 0
            analysis_progress['total'] = max_tweets
            
            # Emit initial status
            socketio.emit('analysis_status', {
                'status': 'collecting',
                'message': f'Collecting tweets for: {query}',
                'progress': 0
            })
            
            # Collect tweets
            tweets_df = self.collector.search_tweets(query, max_tweets, data_method)
            
            if tweets_df.empty:
                socketio.emit('analysis_error', {'message': 'No tweets found for the query'})
                return None
            
            analysis_progress['total'] = len(tweets_df)
            analysis_progress['status'] = 'analyzing'
            
            socketio.emit('analysis_status', {
                'status': 'analyzing',
                'message': f'Analyzing {len(tweets_df)} tweets...',
                'progress': 0
            })
            
            # Analyze sentiment with progress updates
            sentiment_results = []
            for idx, row in tweets_df.iterrows():
                result = self.analyzer.predict_sentiment(row['text'], method=sentiment_method)
                sentiment_results.append(result)
                
                # Update progress
                analysis_progress['processed'] = idx + 1
                progress_percent = ((idx + 1) / len(tweets_df)) * 100
                
                socketio.emit('analysis_progress', {
                    'processed': idx + 1,
                    'total': len(tweets_df),
                    'progress': progress_percent,
                    'current_tweet': row['text'][:100] + '...' if len(row['text']) > 100 else row['text'],
                    'sentiment': result['label'],
                    'score': result['score']
                })
                
                # Small delay for real-time effect
                time.sleep(0.1)
            
            # Add sentiment results to dataframe
            tweets_df['sentiment'] = [r['label'] for r in sentiment_results]
            tweets_df['sentiment_score'] = [r['score'] for r in sentiment_results]
            tweets_df['sentiment_method'] = [r['method'] for r in sentiment_results]
            
            # Generate summary
            analysis_progress['status'] = 'summarizing'
            socketio.emit('analysis_status', {
                'status': 'summarizing',
                'message': 'Generating summary and visualizations...',
                'progress': 95
            })
            
            report = self.summarizer.generate_report(tweets_df, query)
            
            # Final update
            analysis_progress['status'] = 'completed'
            
            # Convert data to JSON-serializable format
            tweets_data = convert_numpy_types(tweets_df.to_dict('records'))
            report_data = convert_numpy_types(report)
            
            socketio.emit('analysis_complete', {
                'report': report_data,
                'tweets_data': tweets_data,
                'summary': {
                    'total_tweets': len(tweets_df),
                    'positive': len([r for r in sentiment_results if r['label'] == 'positive']),
                    'negative': len([r for r in sentiment_results if r['label'] == 'negative']),
                    'neutral': len([r for r in sentiment_results if r['label'] == 'neutral'])
                }
            })
            
            return report
            
        except Exception as e:
            analysis_progress['status'] = 'error'
            socketio.emit('analysis_error', {'message': str(e)})
            return None

# Initialize the real-time app
rt_app = RealTimeSentimentApp()

@app.route('/')
def index():
    """Main page with real-time sentiment analysis interface"""
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def start_analysis():
    """Start sentiment analysis"""
    data = request.json
    query = data.get('query', '')
    max_tweets = int(data.get('tweets', 100))
    method = data.get('method', 'ensemble')
    data_method = data.get('data_method', None)
    
    if not query:
        return jsonify({'error': 'Query is required'}), 400
    
    # Start analysis in background thread
    def run_analysis():
        rt_app.analyze_with_progress(query, max_tweets, method, data_method)
    
    thread = threading.Thread(target=run_analysis)
    thread.daemon = True
    thread.start()
    
    return jsonify({'status': 'started', 'message': 'Analysis started'})

@app.route('/api/status')
def get_status():
    """Get current analysis status"""
    return jsonify(analysis_progress)

@app.route('/api/methods')
def get_methods():
    """Get available data collection methods"""
    status = rt_app.collector.get_method_status()
    return jsonify(status)

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    emit('connected', {'message': 'Connected to sentiment analysis server'})

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print('Client disconnected')

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    if not os.path.exists('templates'):
        os.makedirs('templates')
    
    # Create static directory if it doesn't exist
    if not os.path.exists('static'):
        os.makedirs('static')
        os.makedirs('static/css')
        os.makedirs('static/js')
    
    print("🚀 Starting Real-time Twitter Sentiment Analysis Web Application")
    print("📊 Open your browser and go to: http://localhost:5000")
    
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)
