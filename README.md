# Twitter Sentiment Analysis

A comprehensive Python application that analyzes Twitter sentiment for keywords and hashtags, classifying tweets into positive/negative/neutral categories and providing detailed summaries of public opinion.

## 🚀 **Hybrid Data Collection - No API Required!**

This project uses a **hybrid approach** that works with or without Twitter API keys:

- **API Method**: Official Twitter API (when credentials are available)
- **Scraping Method**: Web scraping simulation for development
- **Dataset Method**: Built-in sample dataset (always available)

## Features

- **Multiple Data Sources**: API, web scraping, and dataset fallback
- **Sentiment Analysis**: TextBlob, VADER, and ensemble methods
- **Machine Learning**: Train custom models with Scikit-learn
- **Data Visualization**: Charts, graphs, and word clouds
- **Trending Analysis**: Analyze sentiment for trending topics
- **Comprehensive Reports**: Export results and visualizations
- **Zero Dependencies**: Works out-of-the-box without API keys

## Installation

1. Clone or download this repository
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

3. **Optional**: Set up Twitter API credentials in `config.py` for enhanced features:

```python
TWITTER_API_KEY = 'your_api_key_here'
TWITTER_API_SECRET = 'your_api_secret_here'
TWITTER_ACCESS_TOKEN = 'your_access_token_here'
TWITTER_ACCESS_TOKEN_SECRET = 'your_access_token_secret_here'
TWITTER_BEARER_TOKEN = 'your_bearer_token_here'
```

## Usage

### Command Line Interface

**Basic Usage (No API Keys Required)**:
```bash
python main.py --query "python programming" --tweets 500
```

**Specify Data Collection Method**:
```bash
python main.py --query "machine learning" --data-method dataset --tweets 200
python main.py --query "#AI" --data-method scraping --tweets 100
```

**With Twitter API (if credentials configured)**:
```bash
python main.py --query "#Python" --data-method api --tweets 500
```

**Analyze trending topics**:
```bash
python main.py --trending --tweets 1000
```

### Available Options

- `--query, -q`: Search query (keywords, hashtags)
- `--tweets, -t`: Maximum number of tweets to collect (default: 1000)
- `--method, -m`: Sentiment analysis method (`textblob`, `vader`, `ensemble`)
- `--data-method, -d`: Data collection method (`api`, `scraping`, `dataset`)
- `--trending`: Analyze trending topics instead of specific query
- `--no-save`: Do not save results to files
- `--version, -v`: Show version information

### Data Collection Methods

| Method | Description | Requirements | Status |
|--------|-------------|--------------|--------|
| **API** | Official Twitter API | API credentials | ✅ Enhanced features |
| **Scraping** | Web scraping simulation | None | ✅ Always available |
| **Dataset** | Built-in sample data | None | ✅ Always available |

The application automatically falls back to available methods if your preferred method fails.

## Project Structure

```
new-workspace/
├── main.py                 # Main application entry point
├── hybrid_collector.py     # Hybrid data collection (NEW!)
├── config.py               # Configuration settings
├── sentiment_analyzer.py   # Sentiment analysis engine
├── sentiment_summary.py    # Summary and visualization
├── example_usage.py        # Usage examples
├── requirements.txt        # Python dependencies
├── data/                   # Raw data storage
│   └── twitter_dataset.csv # Sample dataset
├── results/                # Analysis results and visualizations
└── README.md              # This file
```

## Sentiment Analysis Methods

### TextBlob
- Simple, rule-based sentiment analysis
- Good for general sentiment detection
- Fast processing speed

### VADER (Valence Aware Dictionary and sEntiment Reasoner)
- Specifically tuned for social media text
- Handles emojis, slang, and capitalization
- Excellent for short text like tweets

### Ensemble Method ⭐ **Recommended**
- Combines TextBlob and VADER results
- Averages sentiment scores
- More robust and accurate

### Custom ML Models
- Train your own models using Scikit-learn
- Support for Naive Bayes, Logistic Regression, and SVM
- Use labeled data for domain-specific analysis

## Output and Reports

The application generates:

1. **CSV Files**: Detailed tweet data with sentiment scores
2. **JSON Reports**: Comprehensive analysis summaries
3. **Visualizations**:
   - Sentiment distribution pie charts
   - Sentiment count bar charts
   - Word clouds for each sentiment category
4. **Top Words Analysis**: Most frequent words by sentiment

## Examples

Run the example script to see the application in action:

```bash
python example_usage.py
```

This will demonstrate:
- Basic sentiment analysis
- Hybrid data collection
- Full analysis workflow
- Method comparison
- Custom model training

## Quick Start Examples

### 1. **No Setup Required**
```bash
# Works immediately without any configuration
python main.py --query "python programming" --tweets 100
```

### 2. **Using Dataset Method**
```bash
# Uses built-in sample data
python main.py --query "machine learning" --data-method dataset --tweets 50
```

### 3. **Method Status Check**
```bash
# Shows available data collection methods
python main.py --query "test" --tweets 10 --no-save
```

## Requirements

- Python 3.7+
- Required packages (see requirements.txt):
  - tweepy (for API method)
  - nltk
  - scikit-learn
  - pandas
  - numpy
  - matplotlib
  - seaborn
  - wordcloud
  - textblob
  - requests
  - beautifulsoup4

## Configuration

Edit `config.py` to customize:

- Twitter API credentials (optional)
- Data collection method priorities
- Web scraping settings
- Sentiment threshold values
- Data storage directories

## Error Handling & Fallbacks

The application includes robust error handling:

- **Automatic Fallback**: If API fails, tries scraping → dataset
- **Graceful Degradation**: Works even with no internet connection
- **Rate Limiting**: Respects API limits and scraping delays
- **Data Validation**: Ensures data quality before analysis

## Advanced Usage

### Python API

```python
from hybrid_collector import HybridTwitterCollector
from sentiment_analyzer import SentimentAnalyzer
from sentiment_summary import SentimentSummary

# Initialize components
collector = HybridTwitterCollector()
analyzer = SentimentAnalyzer()
summarizer = SentimentSummary()

# Check available methods
print(collector.get_method_status())

# Collect tweets using specific method
tweets_df = collector.search_tweets("python programming", max_tweets=100, method='dataset')

# Analyze sentiment
for text in tweets_df['text']:
    result = analyzer.predict_sentiment(text, method='ensemble')
    print(f"Sentiment: {result['label']}")

# Generate summary report
report = summarizer.generate_report(tweets_df, "python programming")
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is open source and available under the MIT License.

## Support

For issues and questions:
1. Check the example usage file
2. Review the configuration settings
3. Try different data collection methods
4. Verify all dependencies are installed

---

**🎉 Perfect for learning, development, and production use - with or without Twitter API access!**
