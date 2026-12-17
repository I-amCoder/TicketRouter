"""Phase 2: EDA -> preprocessing -> TF-IDF -> train & compare 4 course models -> evaluate -> save.

Run:  python src/train.py
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocess import clean_text          # noqa: E402
from softmax_gd import SoftmaxRegressionGD  # noqa: E402

DATA = ROOT / "data" / "bitext_customer_support.csv"
FIG = ROOT / "reports" / "figures"
MODELS = ROOT / "models"
FIG.mkdir(parents=True, exist_ok=True); MODELS.mkdir(exist_ok=True)
SEED = 42
sns.set_theme(style="whitegrid")


def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / name, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- 1. Load + EDA
df = pd.read_csv(DATA)[["instruction", "category", "intent"]]
print(f"Raw dataset: {df.shape}")
stats = {"raw_rows": len(df), "categories": df.category.nunique(), "intents": df.intent.nunique()}

fig, ax = plt.subplots(figsize=(8, 4.5))
df.category.value_counts().plot.barh(ax=ax, color="#4C72B0"); ax.invert_yaxis()
ax.set_title("Tickets per department (raw data)"); ax.set_xlabel("count")
save(fig, "01_class_distribution.png")

fig, ax = plt.subplots(figsize=(7, 4))
df.instruction.str.split().str.len().plot.hist(bins=16, ax=ax, color="#55A868")
ax.set_title("Message length (words)"); ax.set_xlabel("words per message")
save(fig, "02_message_length.png")

# ---------------------------------------------------------------- 2. Clean + de-duplicate
df["clean"] = df.instruction.map(clean_text)
df = df[df.clean.str.len() > 0]
before = len(df)
df = df.drop_duplicates(subset="clean").reset_index(drop=True)   # avoid train/test leakage
stats.update(clean_rows=len(df), duplicates_removed=before - len(df))
print(f"After cleaning + de-dup: {len(df)} rows ({before - len(df)} duplicates removed)")

# top words per department
vec_tmp = TfidfVectorizer().fit(df.clean)
vocab = np.array(vec_tmp.get_feature_names_out())
Xtmp = vec_tmp.transform(df.clean)
top_words = {}
for cat in sorted(df.category.unique()):
    m = np.asarray(Xtmp[(df.category == cat).values].mean(axis=0)).ravel()
    top_words[cat] = vocab[m.argsort()[::-1][:6]].tolist()
stats["top_words"] = top_words

# ---------------------------------------------------------------- 3. Split
X_train, X_test, y_train, y_test, i_train, i_test = train_test_split(
    df.clean, df.category, df.intent, test_size=0.2, stratify=df.category, random_state=SEED)
stats.update(train_rows=len(X_train), test_rows=len(X_test))

tfidf = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)

models = {
    "Naive Bayes": MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(C=10, max_iter=2000),
    "KNN (k=5, cosine)": KNeighborsClassifier(n_neighbors=5, metric="cosine"),
    "Decision Tree": DecisionTreeClassifier(random_state=SEED),
}

# ---------------------------------------------------------------- 4. Train + compare
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
results, preds, fitted = [], {}, {}
for name, clf in models.items():
    pipe = Pipeline([("tfidf", tfidf()), ("clf", clf)])
    t0 = time.time()
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
    pipe.fit(X_train, y_train)
    train_time = time.time() - t0
    p = pipe.predict(X_test)
    preds[name], fitted[name] = p, pipe
    results.append({
        "model": name,
        "cv_f1_mean": cv_scores.mean(), "cv_f1_std": cv_scores.std(),
        "accuracy": accuracy_score(y_test, p),
        "precision": precision_score(y_test, p, average="macro"),
        "recall": recall_score(y_test, p, average="macro"),
        "f1": f1_score(y_test, p, average="macro"),
        "train_time_s": train_time,
    })
    print(f"{name:22} acc={results[-1]['accuracy']:.4f}  f1={results[-1]['f1']:.4f}  cv_f1={cv_scores.mean():.4f}")

# ---------------------------------------------------------------- 5. From-scratch gradient descent
vec = tfidf().fit(X_train)
Xtr, Xte = vec.transform(X_train), vec.transform(X_test)
gd = SoftmaxRegressionGD(lr=5.0, epochs=400, l2=1e-5).fit(Xtr, y_train.values)
p = gd.predict(Xte)
preds["Softmax GD (scratch)"] = p
results.append({"model": "Softmax GD (scratch)", "cv_f1_mean": None, "cv_f1_std": None,
                "accuracy": accuracy_score(y_test, p),
                "precision": precision_score(y_test, p, average="macro"),
                "recall": recall_score(y_test, p, average="macro"),
                "f1": f1_score(y_test, p, average="macro"), "train_time_s": None})
print(f"{'Softmax GD (scratch)':22} acc={results[-1]['accuracy']:.4f}  f1={results[-1]['f1']:.4f}")
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(gd.loss_history, color="#C44E52")
ax.set_title("Gradient descent: cross-entropy loss per epoch"); ax.set_xlabel("epoch"); ax.set_ylabel("loss")
save(fig, "05_gd_loss_curve.png")
stats["gd_loss_start"], stats["gd_loss_end"] = gd.loss_history[0], gd.loss_history[-1]

# ---------------------------------------------------------------- 6. Hyper-parameter tuning (KNN k, NB alpha, LR C)
grid = GridSearchCV(Pipeline([("tfidf", tfidf()), ("clf", KNeighborsClassifier(metric="cosine"))]),
                    {"clf__n_neighbors": [1, 3, 5, 9, 15, 25]}, cv=cv, scoring="f1_macro", n_jobs=-1)
grid.fit(X_train, y_train)
k_curve = {int(k): float(s) for k, s in zip(grid.cv_results_["param_clf__n_neighbors"], grid.cv_results_["mean_test_score"])}
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.plot(list(k_curve), list(k_curve.values()), marker="o"); ax.set_xlabel("k (neighbours)"); ax.set_ylabel("CV macro-F1")
ax.set_title("KNN: choosing k"); save(fig, "06_knn_k_curve.png")

lr_grid = GridSearchCV(Pipeline([("tfidf", tfidf()), ("clf", LogisticRegression(max_iter=2000))]),
                       {"clf__C": [0.1, 1, 10, 50]}, cv=cv, scoring="f1_macro", n_jobs=-1).fit(X_train, y_train)
nb_grid = GridSearchCV(Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB())]),
                       {"clf__alpha": [0.01, 0.1, 0.5, 1.0]}, cv=cv, scoring="f1_macro", n_jobs=-1).fit(X_train, y_train)
stats["tuning"] = {
    "knn_k_curve": k_curve, "knn_best_k": grid.best_params_["clf__n_neighbors"],
    "lr_best_C": lr_grid.best_params_["clf__C"], "lr_best_cv_f1": lr_grid.best_score_,
    "nb_best_alpha": nb_grid.best_params_["clf__alpha"], "nb_best_cv_f1": nb_grid.best_score_,
}

# decision tree depth: over/under-fitting
depths, tr_acc, te_acc = [5, 10, 20, 40, 80, None], [], []
for d in depths:
    pipe = Pipeline([("tfidf", tfidf()), ("clf", DecisionTreeClassifier(max_depth=d, random_state=SEED))]).fit(X_train, y_train)
    tr_acc.append(pipe.score(X_train, y_train)); te_acc.append(pipe.score(X_test, y_test))
fig, ax = plt.subplots(figsize=(6, 3.8))
lbl = [str(d) if d else "none" for d in depths]
ax.plot(lbl, tr_acc, marker="o", label="train"); ax.plot(lbl, te_acc, marker="o", label="test")
ax.set_xlabel("max_depth"); ax.set_ylabel("accuracy"); ax.set_title("Decision Tree: depth vs over-fitting"); ax.legend()
save(fig, "07_tree_depth.png")
stats["tree_depth"] = {"depths": lbl, "train": tr_acc, "test": te_acc}

# ---------------------------------------------------------------- 7. Charts for the comparison
res = pd.DataFrame(results)
res.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 4.5))
res.set_index("model")[["accuracy", "f1"]].plot.bar(ax=ax, rot=15, color=["#4C72B0", "#DD8452"])
ax.set_ylim(0.5, 1.0); ax.set_title("Test-set performance by model"); ax.set_ylabel("score")
save(fig, "03_model_comparison.png")

best_name = res.loc[res.f1.idxmax(), "model"]
best = lr_grid.best_estimator_ if best_name == "Logistic Regression" else fitted.get(best_name, fitted["Logistic Regression"])
best_pred = best.predict(X_test)
labels = sorted(df.category.unique())
cm = confusion_matrix(y_test, best_pred, labels=labels)
fig, ax = plt.subplots(figsize=(9, 7.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title(f"Confusion matrix: {best_name}")
save(fig, "04_confusion_matrix.png")

report = classification_report(y_test, best_pred, output_dict=True)
stats["best_model"] = best_name
stats["best_report"] = {k: v for k, v in report.items() if k in labels}

# ---------------------------------------------------------------- 8. Intent model (level 2 routing)
intent_model = Pipeline([("tfidf", tfidf()), ("clf", LogisticRegression(C=10, max_iter=3000))]).fit(X_train, i_train)
ip = intent_model.predict(X_test)
stats["intent_accuracy"] = accuracy_score(i_test, ip)
stats["intent_f1"] = f1_score(i_test, ip, average="macro")
print(f"Intent model (27 classes): acc={stats['intent_accuracy']:.4f}")

# ---------------------------------------------------------------- 9. Save
joblib.dump(best, MODELS / "category_model.joblib")
joblib.dump(intent_model, MODELS / "intent_model.joblib")
stats["results"] = results
with open(ROOT / "reports" / "metrics.json", "w") as f:
    json.dump(stats, f, indent=2, default=float)
print(f"\nBest model: {best_name}. Saved to models/, figures to reports/figures/")
