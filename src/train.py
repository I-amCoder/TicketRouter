"""Train TicketRouter.

Steps: load data -> explore -> clean -> remove duplicates -> split -> TF-IDF
       -> train 4 course models -> cross-validate -> evaluate -> save the best one.

Run:  python src/train.py
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocess import clean_text  # noqa: E402

DATA = ROOT / "data" / "bitext_customer_support.csv"
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


# 1. Load the data: message text (X) and department (y)
df = pd.read_csv(DATA)[["instruction", "category"]]
print(f"Raw dataset: {len(df)} rows, {df.category.nunique()} departments")
stats = {"raw_rows": len(df), "categories": df.category.nunique()}

# 2. Explore: how many tickets per department, how long are messages
fig, ax = plt.subplots(figsize=(8, 4.5))
df.category.value_counts().plot.barh(ax=ax, color="#4C72B0")
ax.invert_yaxis(); ax.set_title("Tickets per department"); ax.set_xlabel("count")
save(fig, "01_class_distribution.png")

fig, ax = plt.subplots(figsize=(7, 4))
df.instruction.str.split().str.len().plot.hist(bins=16, ax=ax, color="#55A868")
ax.set_title("Message length"); ax.set_xlabel("words per message")
save(fig, "02_message_length.png")

# 3. Clean the text, then remove messages that became identical
df["clean"] = df.instruction.apply(clean_text)
before = len(df)
df = df[df.clean != ""].drop_duplicates(subset="clean")
stats["clean_rows"] = len(df)
stats["duplicates_removed"] = before - len(df)
print(f"After cleaning: {len(df)} rows ({before - len(df)} duplicates removed)")

# 4. Split: 80% train, 20% test, same department mix in both
X_train, X_test, y_train, y_test = train_test_split(
    df.clean, df.category, test_size=0.2, stratify=df.category, random_state=42)
stats["train_rows"], stats["test_rows"] = len(X_train), len(X_test)

# 5. Four course models, each behind the same TF-IDF step
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(C=10, max_iter=1000),  # C=10: light regularisation
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5, metric="cosine"),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
}

results, pipes = [], {}
for name, model in models.items():
    pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)), ("model", model)])
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1_macro").mean()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    results.append({"model": name, "accuracy": accuracy_score(y_test, pred),
                    "f1": f1_score(y_test, pred, average="macro"), "cv_f1": cv_f1})
    pipes[name] = pipe
    print(f"{name:20} accuracy={results[-1]['accuracy']:.4f}  f1={results[-1]['f1']:.4f}  cv_f1={cv_f1:.4f}")

res = pd.DataFrame(results)
res.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
stats["results"] = results
stats["tfidf_features"] = len(pipes["Naive Bayes"].named_steps["tfidf"].vocabulary_)

fig, ax = plt.subplots(figsize=(8, 4.5))
res.set_index("model")[["accuracy", "f1"]].plot.bar(ax=ax, rot=0, color=["#4C72B0", "#DD8452"])
ax.set_ylim(0.8, 1.0); ax.set_title("Test-set score by model"); ax.set_ylabel("score")
save(fig, "03_model_comparison.png")

# 6. Best model: confusion matrix, then save it for the app
best_name = res.loc[res.f1.idxmax(), "model"]
best = pipes[best_name]
labels = sorted(df.category.unique())
cm = confusion_matrix(y_test, best.predict(X_test), labels=labels)
fig, ax = plt.subplots(figsize=(9, 7.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title(f"Confusion matrix: {best_name}")
save(fig, "04_confusion_matrix.png")

stats["best_model"] = best_name
stats["confusion_matrix"] = {"labels": labels, "matrix": cm.tolist()}
joblib.dump(best, ROOT / "models" / "ticket_model.joblib")
with open(ROOT / "reports" / "metrics.json", "w") as f:
    json.dump(stats, f, indent=2, default=float)
print(f"\nBest model: {best_name}. Saved to models/ticket_model.joblib")
