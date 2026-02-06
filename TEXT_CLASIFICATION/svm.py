# ============================================
# Text Classification using SVM
# ============================================

import numpy as np
import pandas as pd

from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# ============================================
# 1. Load Dataset
# ============================================

print("Loading dataset...")
print("Loading dataset...")

data = fetch_20newsgroups(
    subset='all',
    remove=('headers', 'footers', 'quotes')
)
print("Loading dataset...")

X = data.data
y = data.target

print(f"Total samples: {len(X)}")
print(f"Total classes: {len(set(y))}")

# ============================================
# 2. Train-Test Split
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train size:", len(X_train))
print("Test size:", len(X_test))

# ============================================
# 3. Feature Extraction
# ============================================

print("\nExtracting features...")

# ---- Bag of Words ----
bow_vectorizer = CountVectorizer(
    stop_words='english',
    max_features=5000
)

X_train_bow = bow_vectorizer.fit_transform(X_train)
X_test_bow = bow_vectorizer.transform(X_test)

# ---- TF-IDF ----
tfidf_vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)

X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

print("Feature extraction completed.")

# ============================================
# 4. Linear SVM
# ============================================

print("\nTraining Linear SVM...")

linear_svm = LinearSVC(C=1.0)
linear_svm.fit(X_train_tfidf, y_train)

linear_pred = linear_svm.predict(X_test_tfidf)

print("\nLinear SVM Performance:")
print("Accuracy:", accuracy_score(y_test, linear_pred))
print("Precision:", precision_score(y_test, linear_pred, average='macro'))
print("Recall:", recall_score(y_test, linear_pred, average='macro'))
print("F1 Score:", f1_score(y_test, linear_pred, average='macro'))

# ============================================
# 5. Non-Linear SVM with Grid Search
# ============================================

print("\nPerforming Grid Search for SVM (RBF + Linear)...")

param_grid = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto']
}

svm = SVC()

grid_search = GridSearchCV(
    svm,
    param_grid,
    cv=5,
    scoring='f1_macro',
    n_jobs=-1
)

grid_search.fit(X_train_tfidf, y_train)

best_svm = grid_search.best_estimator_

print("Best Parameters:", grid_search.best_params_)

# ============================================
# 6. Best SVM Evaluation
# ============================================

svm_pred = best_svm.predict(X_test_tfidf)

print("\nBest SVM Performance:")
print("Accuracy:", accuracy_score(y_test, svm_pred))
print("Precision:", precision_score(y_test, svm_pred, average='macro'))
print("Recall:", recall_score(y_test, svm_pred, average='macro'))
print("F1 Score:", f1_score(y_test, svm_pred, average='macro'))

print("\nClassification Report:\n")
print(classification_report(y_test, svm_pred))

# ============================================
# 7. Random Forest Comparison
# ============================================

print("\nTraining Random Forest...")

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train_tfidf, y_train)

rf_pred = rf.predict(X_test_tfidf)

print("\nRandom Forest Performance:")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print("Precision:", precision_score(y_test, rf_pred, average='macro'))
print("Recall:", recall_score(y_test, rf_pred, average='macro'))
print("F1 Score:", f1_score(y_test, rf_pred, average='macro'))

# ============================================
# 8. Final Comparison Summary
# ============================================

print("\n================ FINAL COMPARISON ================")
print(f"Linear SVM Accuracy      : {accuracy_score(y_test, linear_pred):.4f}")
print(f"Best SVM Accuracy        : {accuracy_score(y_test, svm_pred):.4f}")
print(f"Random Forest Accuracy   : {accuracy_score(y_test, rf_pred):.4f}")
print("==================================================")

print("\nExecution completed successfully.")
