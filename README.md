# 🎫 TicketRouter: Automatic Customer Support Ticket Routing

TicketRouter reads a customer support message and sends it to the department that should handle it (Refunds, Shipping, Payments and so on). It is the CS446 Machine Learning course project.

**🌐 Project site:** https://i-amcoder.github.io/TicketRouter/ (presentation, folder structure and code explanation)

## Problem
Support teams receive thousands of messages a day, and a person has to read each one before forwarding it to the right team. Doing this by hand is slow and error-prone. When a ticket goes to the wrong team, the customer waits longer.

## Solution
This is a multi-class **text classification** problem: **TF-IDF** features are fed to a supervised classifier. Four course algorithms are compared, plus a softmax regression implemented from scratch with gradient descent:

| Model | Test accuracy | Macro F1 | 5-fold CV F1 |
|---|---|---|---|
| **Logistic Regression** (best) | **99.28%** | **0.9915** | 0.9924 |
| Multinomial Naive Bayes | 98.54% | 0.9829 | 0.9828 |
| Softmax regression, gradient descent (from scratch) | 97.76% | 0.9734 | n/a |
| Decision Tree | 97.60% | 0.9711 | 0.9769 |
| KNN (k=5, cosine) | 97.44% | 0.9703 | 0.9723 |

The second-level **intent** model (27 classes) reaches **98.06%** accuracy.
On **15 hand-written messages** that are not in the dataset it gets **12/15** right (see `reports/handwritten_test.txt`).

## Key features
- Predicts the department, a confidence score and the specific intent for a single message
- Flags low-confidence tickets (< 60%) for manual review
- Shows the top-3 departments and the keywords that drove the prediction
- Routes a whole CSV of tickets at once and lets you download the result
- Model report page with all evaluation charts

## Dataset
[Bitext Customer Support Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) (CDLA-Sharing-1.0)
- 26,872 messages, 11 departments, 27 intents
- After cleaning and **de-duplication** (removing 8,041 near-duplicates so the same sentence can't appear in both train and test): **18,783 rows**, split 80/20 with stratification

## Project structure
```
data/                     raw CSV
src/preprocess.py         text cleaning (lowercase, placeholders, stop-words, stemming)
src/softmax_gd.py         softmax regression + gradient descent from scratch
src/train.py              EDA, training, CV, tuning, evaluation, figures, saved models
src/predict.py            CLI prediction + hand-written test set
app/streamlit_app.py      web app
models/                   saved pipelines (.joblib)
reports/                  metrics.json, model_comparison.csv, figures/
presentation/             slide sources + build.py
docs/                     project website (GitHub Pages): home, structure, code walkthrough, presentation/
```

## Setup and run
```bash
conda env create -f environment.yml
conda activate ticketrouter

# download the dataset
curl -L -o data/bitext_customer_support.csv "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/main/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"

python src/train.py                         # train + evaluate (≈1–2 min)
python src/predict.py "where is my parcel?" # quick prediction
streamlit run app/streamlit_app.py          # web app
```

## Limitations and future work
- The dataset is template-based, so wording far from its phrasing (e.g. "charged twice") is harder. That is why the 12/15 result on hand-written messages is lower than the 99% test score. Next steps: collect real tickets and add Roman Urdu messages.
- Each message gets a single label. Messages that raise several issues at once are out of scope.

## Links
- Medium article: _coming soon_
- DEV.to article: _coming soon_
- YouTube demo: _coming soon_
