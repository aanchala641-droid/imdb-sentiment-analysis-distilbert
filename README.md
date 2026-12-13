# IMDB Sentiment Analysis with DistilBERT

Classifies movie reviews as **positive** or **negative**.

## Approach
1. Baseline: TF-IDF + Logistic Regression
2. Fine-tuned DistilBERT for 2 epochs on a T4 GPU

## Dataset
IMDB movie reviews: 5,000 for training, 2,000 for testing.

## Results
| Model | Accuracy | F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 85.9% | 0.862 |
| DistilBERT | 89.7% | 0.897 |

**DistilBERT confusion matrix**

| | Predicted Negative | Predicted Positive |
|---|---|---|
| **Actual Negative** | 888 | 112 |
| **Actual Positive** | 95 | 905 |

## Tools
Python, Hugging Face Transformers, scikit-learn, Google Colab

## How to Run
Open the notebook in Google Colab, select a T4 GPU and run all cells.
