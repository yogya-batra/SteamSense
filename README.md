# SteamSense

A small NLP project I built after wondering what thousands of Steam reviews are actually saying.

SteamSense analyzes Steam game reviews using sentiment analysis and topic modeling, then turns the results into an interactive dashboard where you can explore trends, search reviews, and compare games.

## Preview

![SteamSense Dashboard](screenshots/dashboard.png)

## What It Does

- Sentiment Analysis using VADER
- Topic Modeling using LDA
- Interactive Streamlit Dashboard
- Game-wise Review Exploration
- Review Search & Filtering
- Plotly Visualizations

## Built With

- Python
- Streamlit
- Pandas
- Plotly
- NLTK
- Scikit-learn

## Dataset

- 50,000 Steam reviews
- 4,329 unique games
- Processed and enriched with sentiment scores and topic assignments

## Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/SteamSense.git
cd SteamSense

pip install -r requirements.txt
streamlit run app.py