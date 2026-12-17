# Project Proposal: TicketRouter, an Automatic Customer Support Ticket Classifier

**Course:** CS446 Machine Learning (Mian Basam Ahmad)
**Student:** ____________________  **Roll No:** ____________________
**Date:** 17 December 2026

---

## 1. Project Title

**TicketRouter: Automatically Routing Customer Support Tickets to the Right Department with Machine Learning**

## 2. Problem Statement

Online businesses such as e-commerce stores, banks, telecom operators and delivery services get thousands of customer messages every day: "Where is my order?", "I was charged twice", "How do I cancel my subscription?", "I want a refund". Usually a human agent reads each message first and forwards it to the right team (Shipping, Payments, Refunds, Accounts and so on). This manual triage is **slow**, **expensive**, and **error-prone**, because a ticket sent to the wrong team gets passed around and the customer waits longer.

The problem: **given the text of a customer's message, automatically predict which department (category) should handle it**, so the ticket reaches the right team straight away.

## 3. Proposed Solution

We will treat this as a **multi-class text classification** problem and solve it with supervised learning:

1. **Data cleaning and preprocessing.** Lowercase the text, remove punctuation and stop-words, apply stemming or lemmatisation, and remove the dataset's placeholder tokens (e.g. `{{Order Number}}`).
2. **Feature extraction.** Convert each message into numbers with Bag-of-Words and TF-IDF (unigrams and bigrams).
3. **Model training and comparison.** Train and compare the algorithms covered in the course:
   - **Multinomial Naive Bayes**, the baseline and a standard choice for text classification
   - **Logistic Regression** (multi-class / softmax), trained with gradient descent to minimise cross-entropy loss
   - **K-Nearest Neighbours (KNN)** with cosine distance on TF-IDF vectors
   - **Decision Tree**
4. **Evaluation.** Use a stratified 80/20 train/test split and 5-fold cross-validation. Report Accuracy, macro Precision, Recall and F1-score, and a multi-class **Confusion Matrix** to show which departments get confused with each other.
5. **Two-level routing (extension).** First predict the **department** (e.g. REFUND), then the specific **intent** inside it (e.g. `get_refund` vs `track_refund`).
6. **Deployment.** Save the best model and serve it in a simple web app.

## 4. Dataset

**Bitext Customer Support Dataset** (public on Hugging Face and GitHub, licence CDLA-Sharing-1.0)

- **About 26,800 labelled customer messages**, well above the 1,500-row minimum.
- Each row has the customer's message (`instruction`), its **category** (about 10–11 departments: ACCOUNT, ORDER, REFUND, INVOICE, PAYMENT, SHIPPING, DELIVERY, CANCEL, FEEDBACK, CONTACT, SUBSCRIPTION) and a finer-grained **intent** (27 intents such as `cancel_order`, `change_shipping_address`, `check_invoice`, `complaint`).
- About 1,000 examples per intent, so the classes are fairly **balanced**.
- It includes realistic variation such as typos, informal language and different phrasings of the same request, which makes the task more like real tickets.

## 5. Expected Features

- Type or paste a customer message and get the **predicted department** with a **confidence score**.
- **Top-3 suggestions.** When the model is unsure (low confidence), it suggests the three most likely departments, or flags the ticket for manual review.
- **Explainability.** It shows the **keywords** that pushed the message towards its predicted department.
- **Batch routing.** Upload a CSV of tickets and download it with a predicted department column added, plus a chart of the ticket volume per department.
- **Model comparison page.** Confusion matrices and an accuracy/F1 chart for all four algorithms.

## 6. Tools and Technologies

| Purpose | Tool |
|---|---|
| Language | Python 3 |
| Data handling | pandas, NumPy |
| Text preprocessing | NLTK (stop-words, stemming/lemmatisation), regular expressions |
| Machine learning | scikit-learn (TfidfVectorizer, MultinomialNB, LogisticRegression, KNeighborsClassifier, DecisionTreeClassifier, GridSearchCV) |
| Visualisation | Matplotlib, Seaborn |
| Development | Jupyter Notebook, VS Code |
| Web app | Streamlit |
| Model saving | joblib |
| Version control and publishing | Git and GitHub, Medium, DEV.to, YouTube |

## 7. Expected Outcome

- A working classifier that routes tickets to the correct department with **≥ 90% accuracy** and a high macro F1-score on unseen messages.
- A comparison of Naive Bayes, Logistic Regression, KNN and Decision Tree on the same data, explaining which works best for short text and why.
- A deployed Streamlit app that shows automatic ticket routing in real time.
- The challenge deliverables: a public **GitHub repository** with a full README, a **Medium article**, a **DEV.to article** and a voice-narrated **YouTube demo**.

## 8. Timeline

| Week | Milestone |
|---|---|
| Week 12 | Proposal approval; dataset download, exploratory data analysis (class distribution, message lengths, common words) |
| Week 13 | Text preprocessing, TF-IDF features, baseline Naive Bayes model |
| Week 14 | Train and tune Logistic Regression, KNN and Decision Tree; evaluation and comparison |
| Week 15 | Build the Streamlit app (single and batch routing); testing |
| Week 16 | GitHub README, Medium and DEV.to articles, YouTube demo video; final submission |

## 9. Scope and Limitations

- The model handles **English** messages only.
- The dataset is partly synthetic, so we will also test the model on a small set of messages we write ourselves to check how it handles real-world wording.
- Each ticket is assigned to **one** department. Messages that mention several issues are outside the main scope.
