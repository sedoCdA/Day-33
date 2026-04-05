# Week 6 - D33 | SVM, KNN & Full Week Algorithm Comparison
---

## 1. Support Vector Machines

### 1.1 Core Idea - Maximum Margin Classifier

SVM finds the **hyperplane** that separates classes with the **largest possible margin**. The margin is the perpendicular distance between the decision boundary and the nearest training points of each class (called **support vectors**).

```
Class A   |   Class B
  o   o   |   x   x
    o  [margin] x
  o   o   |   x   x
        ^
    decision
    boundary
```

The objective function is a constrained quadratic optimization problem:

```
Minimize:   (1/2)||w||²
Subject to: yᵢ(w·xᵢ + b) ≥ 1  for all i
```

### 1.2 Hard Margin vs Soft Margin

| Concept | Hard Margin | Soft Margin |
|---|---|---|
| Requirement | Perfect linear separability | Allows misclassifications |
| Real-world use | Rare | Standard |
| Control parameter | None | C |
| Objective | Minimize `||w||²` | Minimize `||w||² + C·Σξᵢ` |

**Slack variables ξᵢ** measure how far a misclassified point is on the wrong side. C controls the penalty for these violations.

### 1.3 The C Parameter

```
C = 0.001          C = 1            C = 1000
Wide margin     Balanced          Narrow margin
More SVs        trade-off         Fewer SVs
High bias       optimal zone      High variance
Underfitting    ← → ←            Overfitting
```

- **Small C:** Wide margin, tolerates misclassifications, high bias, low variance
- **Large C:** Narrow margin, punishes misclassifications heavily, low bias, high variance

### 1.4 The Kernel Trick

When data is not linearly separable in the original space, SVM maps it into a higher-dimensional space where a linear separator exists. The **kernel trick** computes dot products in this high-dimensional space **without explicitly computing the transformation**.

**Analogy:** Imagine mixing chocolate chips into cookie dough (2D: chips scattered among plain dough). You cannot draw a straight line to separate them. But if you **roll the dough into a cylinder** (3D), a flat horizontal cut (hyperplane) separates chips on the outside from plain dough on the inside. The kernel is the mathematical equivalent of rolling.

#### Common Kernels

| Kernel | Formula | When to Use |
|---|---|---|
| Linear | `K(x,z) = xᵀz` | High-dimensional, text data |
| Polynomial | `K(x,z) = (γxᵀz + r)^d` | Image features, moderate dim |
| RBF (Gaussian) | `K(x,z) = exp(-γ‖x−z‖²)` | Default choice, non-linear |
| Sigmoid | `K(x,z) = tanh(γxᵀz + r)` | Rarely preferred over RBF |

### 1.5 The Gamma Parameter (RBF Kernel)

```
γ → 0                              γ → ∞
Smooth boundary                 Spiky boundary
Wide influence                  Point influence
Underfitting                    Overfitting
```

- **Small γ:** Each support vector has wide influence. Smooth, generalizable boundary.
- **Large γ:** Each support vector influences only an infinitely small neighborhood. Model memorizes training points.

### 1.6 Scaling is Mandatory

SVM computes Euclidean distances. Without scaling, large-magnitude features dominate entirely.

```python
# Wrong
svm = SVC(kernel='rbf').fit(X_train, y_train)

# Correct
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)
svm = SVC(kernel='rbf').fit(X_train_s, y_train)
```

### 1.7 GridSearchCV for C and Gamma

```python
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

param_grid = {
    'C':     [0.1, 1, 10, 100],
    'gamma': [1e-3, 1e-2, 0.1, 1]
}

grid = GridSearchCV(SVC(kernel='rbf'), param_grid, cv=5, n_jobs=-1)
grid.fit(X_train_scaled, y_train)

print(grid.best_params_)
print(grid.best_score_)
```

> Always tune C and gamma jointly. They interact: a high C with a very small gamma may still generalize well.

---

## 2. K-Nearest Neighbors

### 2.1 Algorithm

KNN is a **non-parametric, lazy learner**. No training occurs — the model stores the entire training set. At prediction time:

1. Compute distance from query point to every training point
2. Identify the K nearest neighbors
3. Assign the majority class among those K neighbors

```
Query: ?
Training set: o (class 0), x (class 1)

K=1:  ? → nearest is x  → predict class 1
K=3:  ? → 2 x, 1 o     → predict class 1
K=5:  ? → 2 x, 3 o     → predict class 0
```

### 2.2 Distance Metrics

| Metric | Formula | Best For |
|---|---|---|
| Euclidean (L2) | `√Σ(xᵢ−yᵢ)²` | Continuous, scaled features |
| Manhattan (L1) | `Σ|xᵢ−yᵢ|` | Robust to outliers |
| Minkowski | `(Σ|xᵢ−yᵢ|^p)^(1/p)` | Generalizes L1 and L2 |
| Cosine | `1 − (x·y)/(‖x‖‖y‖)` | Text / high-dimensional |
| Hamming | Count mismatches | Categorical features |

### 2.3 Choosing Optimal K

```python
from sklearn.model_selection import cross_val_score
import numpy as np

cv_scores = {
    k: cross_val_score(KNeighborsClassifier(n_neighbors=k),
                       X_train, y_train, cv=5).mean()
    for k in range(1, 21)
}
best_k = max(cv_scores, key=cv_scores.get)
```

**Rules of thumb:**
- Start with `K = √n` where n is the training set size
- Use odd K for binary classification to avoid ties
- Small K → low bias, high variance (overfitting)
- Large K → high bias, low variance (underfitting)

### 2.4 Curse of Dimensionality

As dimensions grow, all points become approximately equidistant from the query point. The concept of "nearest neighbor" loses meaning.

```
2D:  distance to nearest ≈ 0.1   (dense neighborhood)
10D: distance to nearest ≈ 0.81  (sparse)
50D: distance to nearest ≈ 0.98  (all points equally far)
```

**Mitigation:** Apply PCA or feature selection before KNN in high-dimensional settings.

### 2.5 KNN from Scratch (NumPy Only)

```python
import numpy as np

def knn_from_scratch(X_train, y_train, X_test, k):
    if k < 1 or k > len(X_train):
        raise ValueError(f"k must be between 1 and {len(X_train)}")

    predictions = np.empty(len(X_test), dtype=y_train.dtype)
    for i, test_point in enumerate(X_test):
        diff      = X_train - test_point
        distances = np.sqrt((diff ** 2).sum(axis=1))
        k_idx     = np.argpartition(distances, k)[:k]
        labels, counts = np.unique(y_train[k_idx], return_counts=True)
        predictions[i] = labels[np.argmax(counts)]
    return predictions
```

> Uses `np.argpartition` for O(n) partial sort — faster than full sort for large datasets.

### 2.6 FAISS — Approximate Nearest Neighbors at Scale

FAISS (Facebook AI Similarity Search) enables KNN on billions of vectors through **Approximate Nearest Neighbor (ANN)** search.

| Aspect | sklearn KNN | FAISS |
|---|---|---|
| Approach | Exact brute-force | Approximate (IVF/HNSW) |
| Speed | O(nd) per query | Sub-linear |
| Memory | All in RAM | Index compression |
| Accuracy | 100% | ~95–99% (tunable) |
| Scale | Millions | Billions |

```python
import faiss
import numpy as np

X_train_f = X_train.astype(np.float32)
index = faiss.IndexFlatL2(X_train_f.shape[1])
index.add(X_train_f)
distances, indices = index.search(X_test_f, k=5)
```

**Production use:** Instagram (image similarity), Spotify (song recommendations), Pinterest (visual search), RAG retrieval systems.

---

## 3. Week 6 Algorithm Cheat Sheet

| Algorithm | When to Use | Key Params | Pros | Cons |
|---|---|---|---|---|
| **Logistic Regression** | Linear, interpretable, probabilities needed | C, solver, penalty | Fast, interpretable, probabilistic | Linear boundary only |
| **Decision Tree** | Interpretable rules, mixed types | max_depth, criterion | No scaling, interpretable | High variance, overfits |
| **Random Forest** | Tabular baseline, feature importance | n_estimators, max_features | Low variance, parallel | Slower inference |
| **Gradient Boosting** | Best accuracy on tabular | n_estimators, learning_rate, max_depth | State-of-art tabular accuracy | Slow training, many params |
| **SVM (RBF)** | High-dim, non-linear, medium n | C, gamma | Effective high-D, memory efficient | Needs scaling, slow on large n |
| **KNN** | Simple baseline, non-parametric | n_neighbors, metric | No training, naturally multiclass | Slow inference, curse of dim |
| **Naive Bayes** | Text, very large data, fast | var_smoothing / alpha | Extremely fast, small data | Independence assumption |
| **MLP** | Complex non-linear patterns | hidden_layer_sizes, lr | Universal approximator | Needs tuning and scaling |

### Benchmark Function

```python
def benchmark_all_algorithms(X, y, cv_folds=5):
    models = {
        "Logistic Regression": LogisticRegression(C=1.0, max_iter=1000),
        "Decision Tree":       DecisionTreeClassifier(max_depth=10),
        "Random Forest":       RandomForestClassifier(n_estimators=100),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100),
        "SVM (RBF)":           SVC(kernel='rbf', C=10, gamma=0.01),
        "KNN":                 KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes":         GaussianNB(),
        "MLP":                 MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500)
    }
    cv      = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    scaler  = StandardScaler()
    X_s     = scaler.fit_transform(X)
    records = []
    for name, model in models.items():
        t0     = time.perf_counter()
        scores = cross_val_score(model, X_s, y, cv=cv, scoring='accuracy', n_jobs=-1)
        elapsed = time.perf_counter() - t0
        records.append({"Algorithm": name, "CV Mean": scores.mean(),
                        "CV Std": scores.std(), "Time (s)": elapsed})
    return pd.DataFrame(records).sort_values("CV Mean", ascending=False)
```

---

## 4. Text Classification with SVM

### 4.1 Why LinearSVC for Text

Text features (TF-IDF) are extremely high-dimensional and sparse. Linear models work best because:
- Each dimension corresponds to a word/n-gram — individually meaningful
- Non-linear kernels find no additional structure in word-count spaces
- LinearSVC trains in O(n·d) vs SVC(RBF) O(n²)

```
TF-IDF vector ∈ R^50000 (50,000 vocabulary terms)
LinearSVC:   trains in seconds
SVC(kernel='rbf'): impractical
```

### 4.2 TF-IDF + LinearSVC Pipeline

```python
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        ngram_range=(1, 2),    # unigrams + bigrams
        max_features=50000,
        sublinear_tf=True,     # log(1+tf) — dampens high counts
        min_df=2               # ignore rare terms
    )),
    ('clf', LinearSVC(C=1.0, max_iter=2000))
])

pipeline.fit(train_data.data, train_data.target)
y_pred = pipeline.predict(test_data.data)
```

### 4.3 TF-IDF Explained

**TF (Term Frequency):** How often a word appears in a document.

**IDF (Inverse Document Frequency):** log(N / df) — downweights words that appear in many documents ("the", "is").

**TF-IDF:** TF × IDF — high weight for words frequent in the document but rare corpus-wide.

`sublinear_tf=True` uses `1 + log(tf)` instead of `tf` to prevent very frequent words from dominating.

---

## 5. Interview Questions & Answers

### Q1 (AM) — SVM vs Logistic Regression

Both find linear decision boundaries (linear kernel). The difference is **what they optimize**:

**Logistic Regression** minimizes cross-entropy loss summed over **all** training points. Every point influences the boundary proportionally to its probability of misclassification.

**SVM** maximizes the geometric margin. Only the **support vectors** (closest points to the boundary) determine the hyperplane. Points far from the boundary have zero influence.

```
LR objective: minimize Σ log(1 + exp(-yᵢwᵀxᵢ)) + λ||w||²
SVM objective: minimize ½||w||² subject to yᵢ(wᵀxᵢ+b) ≥ 1
```

**Prefer SVM when:** data is not linearly separable (use kernel), high-dimensional, moderate sample size, no probability needed.

**Prefer LR when:** need calibrated probabilities, very large dataset, model interpretability required, features are sparse.

---

### Q2 (AM) — KNN from Scratch

```python
def knn_from_scratch(X_train, y_train, X_test, k):
    if not isinstance(X_train, np.ndarray):
        X_train = np.array(X_train)
    if not isinstance(X_test, np.ndarray):
        X_test = np.array(X_test)
    if k < 1 or k > len(X_train):
        raise ValueError(f"k must be between 1 and {len(X_train)}, got {k}")

    predictions = np.empty(len(X_test), dtype=y_train.dtype)
    for i, test_point in enumerate(X_test):
        diff      = X_train - test_point
        distances = np.sqrt((diff ** 2).sum(axis=1))
        k_nearest = np.argpartition(distances, k)[:k]
        labels, counts = np.unique(y_train[k_nearest], return_counts=True)
        predictions[i] = labels[np.argmax(counts)]
    return predictions
```

---

### Q3 (AM) — Debug: SVM Accuracy = 0.50

```python
svm = SVC(kernel='rbf', C=1.0)
svm.fit(X_train, y_train)   # salary (50K–200K), age (20–60)
# Output: 0.50  (random)
```

**Root Cause:** Missing `StandardScaler`. Salary dominates distances 4000x over age. The RBF kernel only sees salary variation — the decision boundary is meaningless.

**Fix:**
```python
from sklearn.preprocessing import StandardScaler
scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)
svm.fit(X_train_s, y_train)
svm.score(X_test_s, y_test)  # now correct
```

---

### Q1 (PM) — High-Dimensional Data: 100 Features, 50 Samples

| Algorithm | Verdict | Reason |
|---|---|---|
| SVM (Linear + L2) | **Works** | Margin maximization → built-in regularization |
| Logistic Regression (L1) | **Works** | Sparsity-inducing regularization selects features |
| Naive Bayes | **Works** | Independence assumption reduces parameter count |
| KNN | **Fails** | Curse of dimensionality; all distances equal |
| Decision Tree | **Fails** | Memorizes 50 samples trivially |
| Gradient Boosting / MLP | **Fails** | Too many parameters; catastrophic overfitting |

---

### Q2 (PM) — model_selection_report

```python
def model_selection_report(X, y, models_dict):
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of samples")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    cv          = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_scores = {}
    records     = []

    for name, model in models_dict.items():
        scores = cross_val_score(model, X_train_s, y_train, cv=cv)
        model.fit(X_train_s, y_train)
        fold_scores[name] = scores
        records.append({
            "Model":    name,
            "CV Mean":  scores.mean(),
            "CV Std":   scores.std(),
            "Test Acc": model.score(X_test_s, y_test)
        })

    df   = pd.DataFrame(records).sort_values("CV Mean", ascending=False)
    best = df.iloc[0]["Model"]
    sec  = df.iloc[1]["Model"]

    t_stat, p_val = stats.ttest_rel(fold_scores[best], fold_scores[sec])
    df["Stat Best"] = (df["Model"] == best) & (p_val < 0.05)
    return df
```

**Paired t-test** is used because both models are evaluated on the same CV folds — measurements are correlated. An independent t-test would be incorrect here.

---

### Q3 (PM) — SVM(RBF) train=1.0, test=0.52

**Diagnosis:** Extreme overfitting. Model memorized all 50% training samples, generalized to none.

**Cause:** C or gamma (or both) too large. With high gamma, the RBF kernel creates a tiny bubble around each training point. The model outputs perfect scores only exactly at training points.

**Fix 1 — Reduce gamma:**
```python
GridSearchCV(SVC(kernel='rbf'), {'C': [1,10], 'gamma': [1e-4,1e-3,0.01]}, cv=5)
```

**Fix 2 — Reduce C:**
Lower C relaxes the margin constraint. Trade some training accuracy for generalization.

**Fix 3 — Use pipeline with CV (prevents data leakage):**
```python
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(kernel='rbf'))
])
GridSearchCV(pipe, {'svm__C': [0.1,1,10], 'svm__gamma': [1e-4,1e-3,0.01]}, cv=5)
```

---

## 6. Algorithm Selection Guide

```
START
  │
  ├── Dataset type = TEXT?
  │     └── Yes → LinearSVC or Logistic Regression (L2)
  │
  ├── n_samples < 500?
  │     ├── n_features > n_samples?
  │     │     └── SVM (Linear) or LR (L1)    [p >> n]
  │     └── else
  │           └── SVM (RBF) with GridSearchCV
  │
  ├── n_samples 500–10,000?
  │     ├── Data is linearly separable?
  │     │     └── Logistic Regression
  │     ├── Need probabilities?
  │     │     └── Logistic Regression
  │     └── Non-linear?
  │           ├── SVM (RBF)
  │           └── Random Forest
  │
  └── n_samples > 10,000?
        ├── Best accuracy → Gradient Boosting (XGBoost/LightGBM)
        ├── Fast baseline → Random Forest
        └── Streaming/online → SGDClassifier
```

### Edge Cases

| Situation | Naive Approach | Correct Approach |
|---|---|---|
| Imbalanced classes | Maximize accuracy | Use F1-macro / AUC; `class_weight='balanced'` |
| Time-series data | Random 5-fold CV | `TimeSeriesSplit` — no future data leakage |
| Mixed feature types | StandardScaler all | `ColumnTransformer` or tree-based models |
| Outlier-heavy data | Standard approach | `RobustScaler`; tree models less sensitive |
| Multi-label task | Standard classifier | `MultiOutputClassifier` or `ClassifierChain` |
| Online/streaming | Batch retrain | `SGDClassifier.partial_fit()` |
| Very sparse features | Dense conversion | Keep sparse; use `MaxAbsScaler` |
