import pandas as pd
import os

def create_sample():
    print("Loading data...")
    # Load data
    df = pd.read_csv("data/raw/dataset.csv")
    
    print("Stripping whitespace from column names...")
    df.columns = df.columns.str.strip()
    
    print("Stratified sampling 50,000 reviews...")
    
    total_needed = 50000
    score_proportions = df['review_score'].value_counts(normalize=True)
    sample_sizes = (score_proportions * total_needed).round().astype(int)

    # Fix any rounding error so the sum is exactly 50000
    diff = total_needed - sample_sizes.sum()
    if diff != 0:
        largest_group = sample_sizes.idxmax()
        sample_sizes[largest_group] += diff

    sample_df = pd.concat([
        df[df['review_score'] == score].sample(n=size, random_state=42)
        for score, size in sample_sizes.items()
    ])
    
    # Shuffle the resulting dataframe
    sample_df = sample_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print("Saving sampled dataset...")
    os.makedirs("data/processed", exist_ok=True)
    sample_df.to_csv("data/processed/steam_reviews_sample.csv", index=False)
    
    print("Generating report...")
    total_reviews = len(sample_df)
    unique_games = sample_df['app_id'].nunique()
    
    score_counts = sample_df['review_score'].value_counts().sort_index()
    score_dist = sample_df['review_score'].value_counts(normalize=True).sort_index()
    
    # Calculate average review length
    avg_len = sample_df['review_text'].dropna().astype(str).str.len().mean()
    
    missing = sample_df.isnull().sum()
    
    report = f"# Steam Reviews Sample Dataset Report\n\n"
    report += f"- **Total reviews**: {total_reviews}\n"
    report += f"- **Number of unique games**: {unique_games}\n"
    report += f"- **Average review length**: {avg_len:.2f} characters\n\n"
    
    report += "## Distribution of review_score\n"
    for score in score_counts.index:
        report += f"- **{score}**: {score_dist[score]:.2%} ({score_counts[score]} reviews)\n"
        
    report += "\n## Missing values\n"
    for col in sample_df.columns:
        report += f"- **{col}**: {missing[col]}\n"
        
    os.makedirs("docs", exist_ok=True)
    with open("docs/sample_dataset_report.md", "w", encoding="utf-8") as f:
        f.write(report)
        
    print("Done! Check docs/sample_dataset_report.md")

if __name__ == '__main__':
    create_sample()
