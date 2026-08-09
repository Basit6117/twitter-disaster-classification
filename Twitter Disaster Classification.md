# Twitter Disaster Classification

An NLP classification project that predicts whether a tweet is referring to a **real disaster** or not. This project was developed as a practical end-to-end machine learning workflow, covering exploratory data analysis, baseline modeling, experimentation, feature engineering, error analysis, and final model evaluation.

## Project Overview

Social media contains a large amount of information during emergencies and disasters. However, not every tweet containing words such as *fire*, *bomb*, *disaster*, or *sinking* actually describes a real disaster.

The goal of this project is to build a binary NLP classifier that predicts:

- `1` → Tweet is about a real disaster
- `0` → Tweet is not about a real disaster

The competition uses **F1 Score** as the evaluation metric.

## Dataset

The dataset contains tweets along with additional information.

### Training Data

- **7,613 samples**
- 5 columns:
  - `id` — unique tweet identifier
  - `keyword` — keyword extracted from the tweet
  - `location` — location associated with the tweet
  - `text` — tweet content
  - `target` — target label

### Test Data

- **3,263 samples**
- Contains the same features except for `target`.

### Target Distribution

| Target | Meaning | Samples |
|---|---|---:|
| 0 | Non-disaster | 4,342 |
| 1 | Disaster | 3,271 |

## Project Workflow

The project was developed through several stages:

```text
Data
 ↓
Exploratory Data Analysis
 ↓
Baseline Model
 ↓
Feature Engineering
 ↓
Controlled Experiments
 ↓
Model Comparison
 ↓
Error Analysis
 ↓
Final Model
 ↓
Kaggle Submission
```

## Exploratory Data Analysis

Before modeling, I investigated:

- Dataset dimensions
- Missing values
- Class distribution
- Duplicate tweets
- Conflicting labels
- Tweet length
- Word counts
- Vocabulary size
- URLs, hashtags, and mentions
- Frequent words in disaster and non-disaster tweets

Some important observations included:

- `text` was the most informative feature because it contains the actual tweet.
- `keyword` provided additional useful information.
- `location` contained substantial missing data and was considered less directly useful for classification.
- Some duplicate tweets appeared with conflicting labels, indicating noise/inconsistency in the dataset.

## Baseline

The first model was intentionally kept simple to establish a reference point.

### Baseline Approach

- TF-IDF
- Logistic Regression
- Stratified train/validation split

### Validation Result

**F1 Score: 0.7644**

This baseline provided a reference point for evaluating later experiments.

## Feature Engineering

Several lightweight features were investigated:

- Character count
- Word count
- URL presence
- Hashtag presence
- Mention presence

These features were combined with TF-IDF representations to test whether structural information about tweets could improve classification.

## Experiments

Multiple controlled experiments were performed instead of changing many things simultaneously.

| Experiment | Validation F1 | Result |
|---|---:|---|
| TF-IDF + Logistic Regression | **0.7644** | Baseline |
| Bigrams | **0.7413** | Rejected |
| Engineered Features + Logistic Regression | **0.7603** | Rejected |
| Engineered Features + Linear SVM | **0.7773** | **Best** |

The experiments showed that adding more features does not automatically improve performance. Some changes actually reduced F1, which helped identify which approaches were useful for this dataset.

## Final Model

The selected model was:

**TF-IDF + Engineered Features + Linear SVM**

### Features

**Text features:**
- TF-IDF representation of tweet text

**Engineered features:**
- Character count
- Word count
- URL presence
- Hashtag presence
- Mention presence

### Model

```text
LinearSVC
```

The model was selected based on validation performance.

### Best Validation Result

**F1 Score: 0.7773**

## Error Analysis

Error analysis was performed on the validation predictions to understand model failures.

### False Positives

Some non-disaster tweets were incorrectly classified as disasters because they contained disaster-related words used metaphorically or in unrelated contexts.

Examples included words such as:

- fire
- drowning
- suicide
- oil spill
- nuclear reactor

This highlighted a limitation of traditional TF-IDF-based models: they rely heavily on lexical patterns and have limited understanding of context.

### False Negatives

Some real disaster tweets were incorrectly classified as non-disasters, particularly when the disaster context was indirect, ambiguous, or poorly represented by obvious keywords.

This analysis helped identify the limitations of traditional NLP approaches and provides motivation for exploring contextual transformer models in future projects.

## Final Kaggle Result

After selecting the final model, it was retrained using the complete training dataset and used to generate predictions for the unseen test set.

### Kaggle F1 Score

**0.79681**

```text
Local Validation F1 : 0.7773
Kaggle Test F1      : 0.79681
```

## Key Learnings

This project was built not only to optimize a Kaggle score but to understand the workflow of a real machine learning project.

Key lessons included:

- How to perform practical NLP EDA
- Why a baseline model is important
- How to design controlled experiments
- How TF-IDF represents text
- How engineered features can complement text representations
- How to compare models using an appropriate evaluation metric
- How to perform error analysis
- How to identify duplicate and conflicting labels
- How to avoid data leakage during preprocessing
- How to train a final model using all available labeled data
- How to prepare and submit predictions to Kaggle
- Why experiment documentation is important in machine learning projects

## Project Structure

```text
twitter-disaster-classification/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_experiments.ipynb
│   └── 04_final_model.ipynb
│
├── submission.csv
├── README.md
└── requirements.txt
```

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Matplotlib
- Jupyter Notebook
- Kaggle

## Future Improvements

The next step would be to investigate contextual NLP approaches such as transformer-based models.

Potential future approaches include:

- BERT
- RoBERTa
- DistilBERT
- Transformer fine-tuning
- Contextual embeddings

These approaches could potentially address some of the limitations observed during error analysis, particularly ambiguous and context-dependent tweets.

## Conclusion

This project provided an end-to-end experience of building an NLP classification system, from understanding raw data to deploying a final prediction workflow through a Kaggle submission.

The final Linear SVM model achieved a **0.79681 F1 score** on the Kaggle test set.