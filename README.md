# 🎫 TicketRouter: Automatic Customer Support Ticket Routing

TicketRouter reads a customer support message and sends it to the department that should handle it (Refunds, Shipping, Payments and so on). It is the CS446 Machine Learning course project.

**🌐 Project site:** https://i-amcoder.github.io/TicketRouter/ (presentation, folder structure and code explanation)

## Problem
Support teams receive thousands of messages a day, and a person has to read each one before forwarding it to the right team. Doing this by hand is slow and error-prone. When a ticket goes to the wrong team, the customer waits longer.

## Solution
This is a multi-class **text classification** problem: messages are cleaned, turned into **TF-IDF** features, and fed to a supervised classifier. Four course algorithms are compared:

| Model | Test accuracy | Macro F1 | 5-fold CV F1 |
|---|---|---|---|
| **Logistic Regression** (best) | **99.26%** | **0.9912** | 0.9896 |
| Decision Tree | 98.55% | 0.9811 | 0.9740 |
| Multinomial Naive Bayes | 98.46% | 0.9816 | 0.9786 |
| KNN (k=5, cosine) | 97.89% | 0.9768 | 0.9727 |

On **15 hand-written messages** that are not in the dataset it gets **13/15** right (see `reports/handwritten_test.txt`). Both mistakes had low confidence, so the app would send them to a person.

## Key features
- Predicts the department and a confidence score for any message
- Flags low-confidence tickets (< 60%) for a person to check
- Model report with scores and evaluation charts

## Dataset
[Bitext Customer Support Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) (CDLA-Sharing-1.0): 26,872 messages, one 19 MB CSV.

| Column | What it holds | Used? |
|---|---|---|
| `instruction` | The customer's message, e.g. "question about cancelling order {{Order Number}}" | **Input (X)** |
| `category` | Department that should handle it (11 values: ACCOUNT, CANCEL, CONTACT, DELIVERY, FEEDBACK, INVOICE, ORDER, PAYMENT, REFUND, SHIPPING, SUBSCRIPTION) | **Label (y)** |
| `intent` | The exact request inside the department (27 values, e.g. `cancel_order`) | No |
| `response` | A sample chatbot reply | No |
| `flags` | Letters describing the wording style (e.g. Q = colloquial, Z = typos) | No |

After cleaning and **de-duplication** (8,657 rows became identical and were removed, so the same sentence can't appear in both train and test): **18,215 rows**, split 80/20 with stratification (14,572 train / 3,643 test).

## Project structure
```
data/                     raw CSV
src/preprocess.py         text cleaning (lowercase, placeholders, punctuation, stop-words)
src/train.py              explore, clean, split, train 4 models, cross-validate, evaluate, save
src/predict.py            CLI prediction + hand-written test set
app/streamlit_app.py      web app
models/                   saved model (ticket_model.joblib)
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

python src/train.py                         # train + evaluate (≈1 min)
python src/predict.py "where is my parcel?" # quick prediction
streamlit run app/streamlit_app.py          # web app
```

## Limitations and future work
- The dataset is template-based, so wording far from its phrasing (e.g. "charged twice") is harder. That is why the 13/15 result on hand-written messages is lower than the 99% test score. Next steps: collect real tickets and add Roman Urdu messages.
- Each message gets a single label. Messages that raise several issues at once are out of scope.

## Links
- Medium article: _coming soon_
- DEV.to article: _coming soon_
- YouTube demo: _coming soon_
