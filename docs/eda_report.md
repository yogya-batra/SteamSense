# Exploratory Data Analysis (EDA) Report

## 1. Dataset Overview
- **Total Reviews**: 50,000
- **Unique Games**: 4,329 unique game names and 4,544 unique App IDs (indicating some missing or differently mapped game names).
- **Dataset Memory Usage**: ~23.43 MB.

## 2. Missing Data
- `app_name`: 1,407 missing values (2.81%).
- `review_text`: 50 missing values (0.10%).
- All other columns (`app_id`, `review_score`, `review_votes`) have 0 missing values.
- **Insight**: We can likely drop or impute the 50 missing reviews for NLP tasks. The missing `app_name` can be retrieved using the `app_id` if necessary.

## 3. Review Score Analysis
- The distribution of review scores shows the sentiment balance of the dataset. Most Steam reviews generally skew positive. Refer to the generated charts (`review_score_pie.html`, `review_score_bar.html`) for the exact visual distribution.

## 4. Game Analysis
- The generated charts show the top 20 games based on total reviews, positive reviews, and negative reviews.
- Analyzing these lists gives an idea of the most discussed and polarizing games in the dataset.

## 5. Review Length
- **Character Count**: Mean = 300.68, Median = 103, Max = 8,253.
- **Word Count**: Mean = 54.79, Median = 19, Max = 1,466.
- **Insight**: The mean is significantly higher than the median, indicating a heavily right-skewed distribution. While most reviews are short (under 20 words), a small number of users write extremely long reviews (up to ~1,400 words).

## 6. Helpful Votes
- **Insight**: The top 20 "most helpful" reviews in this sample all have exactly **1 helpful vote**. 
- This indicates that either the sample is heavily biased towards newer/less visible reviews, or the way the sample was generated resulted in a lack of highly upvoted reviews. This is a critical finding if we intend to train a model to predict helpfulness based on this sample dataset.

## 7. Correlation Analysis
- `character_count` and `word_count` are nearly perfectly correlated (0.996), which is expected.
- `review_score` and `review_votes` have a weak negative correlation (-0.12). In this specific sample, positive reviews might be slightly less likely to be marked as helpful, though the effect size is small (and may be skewed by the lack of high vote counts).
- `review_score` and review length have a very weak negative correlation (-0.07). This suggests that negative reviews might be slightly longer on average, as users explain their frustrations, but the correlation is minimal.
