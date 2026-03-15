# Streamer Pulse

YouTube sentiment, toxicity & hype analyzer with Streamlit dashboard.

## Features

- **Sentiment Analysis** - Analyzes comments using TextBlob + VADER
- **Toxicity Detection** - Uses OpenAI Moderation API (free tier)
- **Hype Meter** - Calculates engagement based on emotes and likes
- **Solo vs Collaboration** - Compares metrics between solo videos and collaborations
- **Interactive Dashboard** - Built with Streamlit

## Installation

```bash
# Clone the repository
git clone https://github.com/EmanTiu-data/streamer-pulse.git
cd streamer-pulse

# Install dependencies
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root:

```env
YOUTUBE_API_KEY=your_youtube_api_key
OPENAI_API_KEY=your_openai_api_key
```

### Getting API Keys

**YouTube Data API v3:**
1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project
3. Enable "YouTube Data API v3"
4. Go to Credentials > Create Credentials > API Key

**OpenAI API (optional - for toxicity):**
1. Go to [OpenAI Platform](https://platform.openai.com/)
2. Create an account
3. Go to API Keys > Create new secret key

Note: The OpenAI Moderation API is **free** to use.

## Usage

### Run the Dashboard

```bash
streamlit run dashboard.py
```

Then open http://localhost:8501 in your browser.

### Run the CLI

```bash
python streamer_pulse.py --channel VEGETTA777 --max-videos 10 --max-comments 100
```

## Dashboard Features

- **Summary Metrics** - Videos analyzed, total comments, sentiment score, hype average, toxicity percentage
- **Solo vs Collaboration** - Compare metrics between solo videos and collaborations
- **Sentiment Charts** - Bar charts showing sentiment distribution per video
- **Hype Charts** - Visualize engagement levels
- **Raw Data** - Export all data for further analysis

## Project Structure

```
streamer-pulse/
├── dashboard.py          # Streamlit dashboard
├── streamer_pulse.py    # CLI script
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variables template
└── .gitignore
```

## Tech Stack

- **Python 3.11+**
- **Streamlit** - Dashboard UI
- **google-api-python-client** - YouTube API
- **TextBlob + VADER** - Sentiment analysis
- **OpenAI Moderation API** - Toxicity detection
- **Matplotlib** - Charts

## License

MIT License

## Author

[EmanTiu-data](https://github.com/EmanTiu-data)
