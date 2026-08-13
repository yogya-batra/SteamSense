import os
import pandas as pd
import plotly.express as px

def ensure_output_dir(output_dir: str) -> None:
    """Ensure the output directory for charts exists."""
    os.makedirs(output_dir, exist_ok=True)

def dataset_overview(df: pd.DataFrame) -> None:
    """Calculate and print the dataset overview."""
    print("--- 1. Dataset Overview ---")
    print(f"Total number of reviews: {len(df)}")
    print(f"Number of unique games: {df['app_name'].nunique()}")
    print(f"Number of unique app IDs: {df['app_id'].nunique()}")
    memory_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    print(f"Dataset memory usage: {memory_mb:.2f} MB\n")

def missing_values_analysis(df: pd.DataFrame) -> None:
    """Display missing values and percentages for every column."""
    print("--- 2. Missing Values ---")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({'Missing Values': missing, 'Percentage (%)': missing_pct})
    print(missing_df.to_string())
    print("\n")

def review_score_analysis(df: pd.DataFrame, output_dir: str) -> None:
    """Analyze review score distribution and save pie/bar charts."""
    print("--- 3. Review Score Analysis ---")
    score_counts = df['review_score'].value_counts().reset_index()
    score_counts.columns = ['Review Score', 'Count']
    score_counts['Review Score'] = score_counts['Review Score'].astype(str)
    
    fig_pie = px.pie(score_counts, names='Review Score', values='Count', 
                     title='Distribution of Review Scores (Pie Chart)')
    fig_pie.write_html(os.path.join(output_dir, 'review_score_pie.html'))
    
    fig_bar = px.bar(score_counts, x='Review Score', y='Count', 
                     title='Distribution of Review Scores (Bar Chart)', color='Review Score')
    fig_bar.write_html(os.path.join(output_dir, 'review_score_bar.html'))
    print("Saved review score charts.\n")

def game_analysis(df: pd.DataFrame, output_dir: str) -> None:
    """Analyze top games by review counts, positive, and negative reviews."""
    print("--- 4. Game Analysis ---")
    
    # Top 20 by total reviews
    top_20 = df['app_name'].value_counts().head(20).reset_index()
    top_20.columns = ['Game', 'Review Count']
    fig_top = px.bar(top_20, x='Game', y='Review Count', title='Top 20 Games by Review Count')
    fig_top.write_html(os.path.join(output_dir, 'top_20_games_total.html'))
    
    # Top 20 by positive reviews
    pos_df = df[df['review_score'] == 1]
    top_pos = pos_df['app_name'].value_counts().head(20).reset_index()
    top_pos.columns = ['Game', 'Positive Reviews']
    fig_pos = px.bar(top_pos, x='Game', y='Positive Reviews', title='Top 20 Games by Positive Reviews')
    fig_pos.write_html(os.path.join(output_dir, 'top_20_games_positive.html'))
    
    # Top 20 by negative reviews
    neg_df = df[df['review_score'] == -1]
    top_neg = neg_df['app_name'].value_counts().head(20).reset_index()
    top_neg.columns = ['Game', 'Negative Reviews']
    fig_neg = px.bar(top_neg, x='Game', y='Negative Reviews', title='Top 20 Games by Negative Reviews')
    fig_neg.write_html(os.path.join(output_dir, 'top_20_games_negative.html'))
    
    print("Saved game analysis charts.\n")

def review_length_analysis(df: pd.DataFrame, output_dir: str) -> pd.DataFrame:
    """Analyze review text length (characters and words), save histogram."""
    print("--- 5. Review Length Analysis ---")
    
    df_temp = df.copy()
    
    # Handle NaNs in review_text
    df_temp['review_text_str'] = df_temp['review_text'].fillna('')
    
    # Calculate statistics
    df_temp['character_count'] = df_temp['review_text_str'].apply(len)
    df_temp['word_count'] = df_temp['review_text_str'].apply(lambda x: len(x.split()))
    
    print(f"Average review length (chars): {df_temp['character_count'].mean():.2f}")
    print(f"Median review length (chars): {df_temp['character_count'].median():.2f}")
    print(f"Longest review (chars): {df_temp['character_count'].max()}")
    print(f"Shortest review (chars): {df_temp['character_count'].min()}")
    
    print(f"Average review length (words): {df_temp['word_count'].mean():.2f}")
    print(f"Median review length (words): {df_temp['word_count'].median():.2f}")
    print(f"Longest review (words): {df_temp['word_count'].max()}")
    print(f"Shortest review (words): {df_temp['word_count'].min()}")
    
    fig_hist = px.histogram(df_temp, x='word_count', nbins=100, 
                            title='Histogram of Review Lengths (Word Count)', 
                            range_x=[0, min(1000, df_temp['word_count'].max())])
    fig_hist.write_html(os.path.join(output_dir, 'review_length_histogram.html'))
    print("Saved review length histogram.\n")
    
    return df_temp

def helpful_votes_analysis(df: pd.DataFrame, output_dir: str) -> None:
    """Analyze helpful votes distribution and top 20 most helpful reviews."""
    print("--- 6. Helpful Votes ---")
    
    fig_votes = px.histogram(df, x='review_votes', nbins=100, 
                             title='Distribution of Helpful Votes', log_y=True)
    fig_votes.write_html(os.path.join(output_dir, 'helpful_votes_distribution.html'))
    
    top_20_votes = df.nlargest(20, 'review_votes')[['app_name', 'review_votes', 'review_score', 'review_text']]
    print("Top 20 most helpful reviews:")
    print(top_20_votes[['app_name', 'review_votes', 'review_score']].to_string())
    print("Saved helpful votes chart.\n")

def correlation_analysis(df_temp: pd.DataFrame, output_dir: str) -> None:
    """Calculate and visualize correlations."""
    print("--- 7. Correlation Analysis ---")
    corr_cols = ['character_count', 'word_count', 'review_score', 'review_votes']
    corr_matrix = df_temp[corr_cols].corr()
    print("Correlation Matrix:")
    print(corr_matrix.to_string())
    
    fig_corr = px.imshow(corr_matrix, text_auto=True, title='Correlation Heatmap Between Review Features',
                         aspect='auto')
    fig_corr.write_html(os.path.join(output_dir, 'correlation_heatmap.html'))
    print("Saved correlation heatmap.\n")

def main() -> None:
    """Main execution function for EDA."""
    data_path = 'data/processed/steam_reviews_sample.csv'
    output_dir = 'docs/eda'
    
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    ensure_output_dir(output_dir)
    
    dataset_overview(df)
    missing_values_analysis(df)
    review_score_analysis(df, output_dir)
    game_analysis(df, output_dir)
    
    df_temp = review_length_analysis(df, output_dir)
    
    helpful_votes_analysis(df, output_dir)
    correlation_analysis(df_temp, output_dir)
    
    print("EDA completed!")

if __name__ == '__main__':
    main()
