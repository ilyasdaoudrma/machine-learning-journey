<div align="center">

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0B1215,100:023E8A&height=110&section=header&text=02%20%C2%B7%20KNN%20Classification&fontSize=38&fontColor=E7E9EB&animation=fadeIn" width="100%" alt="02 · KNN Classification"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ilyasdaoudrma/machine-learning-journey/blob/main/02-knn-classification/knn_classification.ipynb)
<img src="https://img.shields.io/badge/best%20k-17-00B4D8?style=flat-square"/>
<img src="https://img.shields.io/badge/CV%20F1-0.646-457B9D?style=flat-square"/>
<img src="https://img.shields.io/badge/test%20accuracy-0.40-DA1E37?style=flat-square"/>
<img src="https://img.shields.io/badge/scikit--learn-KNeighborsClassifier-F7931E?style=flat-square&logo=scikitlearn&logoColor=E7E9EB"/>

**EHEIM lab** · Classifying cells as cancerous or not with K-Nearest Neighbors.
<br/>
<sub>📓 The notebook is commented line by line in English.</sub>

</div>

---

## ⚡ TL;DR

| | |
|---|---|
| **Question** | Can 11 measurements of a cell tell whether it is cancerous (`y = 1`) or not (`y = 0`)? |
| **Data** | 100 cells · 11 numeric features `x1`…`x11` · 57 cancerous / 43 non-cancerous |
| **Model** | `KNeighborsClassifier`, features standardized, *k* chosen by 5-fold cross-validation on F1 |
| **Best k** | **17** (mean CV F1 = 0.646) |
| **Test set** | accuracy **0.40** · F1 (class 1) **0.50** |
| **Lesson** | The pipeline is correct, but the data barely separates the classes. Finding out *why* is the real result of this lab. |

<div align="center">
  <img src="assets/knn_decision_regions.gif" width="62%" alt="KNN decision regions in the x1/x2 plane as k grows from 1 to 19"/>
  <br/>
  <sub><i>The real 11-feature model, drawn in the x1/x2 plane while k grows from 1 to 19. Red regions are predicted cancerous, blue non-cancerous. Dots are training cells, stars are test cells.</i></sub>
</div>

---

## 🧠 The idea in one minute

KNN does not "learn" equations. To classify a new point, it:

1. measures the **distance** from that point to every training point;
2. keeps the **k closest** ones (the neighbors);
3. answers with the **majority class** among them.

Two consequences shape the whole lab:

- **Scaling is mandatory.** Distances mix all features, so a feature in the hundreds (`x8` goes up to ≈ 960) would drown a feature between 1 and 10. `StandardScaler` puts every feature at mean 0, standard deviation 1.
- **k controls the trade-off.** Small k follows every single point (noisy, overfits). Large k smooths the borders (more stable, can underfit). The GIF above shows exactly that.

---

## 🧪 Steps, questions and answers

**Dataset:** [`Data_cellules_positive.xlsx`](data/Data_cellules_positive.xlsx), 100 rows · `x1`…`x11` → `y`

<details>
<summary><b>1. Load and explore the data</b></summary>

```python
df = pd.read_excel(DATA_URL + "Data_cellules_positive.xlsx")
df.info()        # 100 rows, 11 float features, 1 int target, no missing values
df.describe()    # very different scales: x1 ≈ 1–10, x8 up to ≈ 964
df.value_counts()  # every row appears once → no duplicates
```

`DATA_URL` points to the [`data/`](data/) folder of this repo, so the notebook runs in Colab without any upload.
</details>

<details>
<summary><b>2. Separate X and y, check the class balance</b></summary>

```python
features = df[["x1", "x2", ..., "x11"]]
target = df["y"]
target.value_counts()   # 1 → 57, 0 → 43
```

<img src="assets/01_class_balance.png" width="420" alt="Class balance"/>

Slightly imbalanced: always answering "cancerous" would already be right **57%** of the time. That is the baseline any model must beat.
</details>

<details>
<summary><b>3. Stratified train/test split</b></summary>

```python
x_train, x_test, y_train, y_test = train_test_split(
    features, target, stratify=target, test_size=0.2, random_state=42
)
```

`stratify=target` keeps the same **percentage** of each class (≈ 57% / 43%) in the train and test sets, not the same count. With only 20 test cells, this avoids a test set that is accidentally all one class.
</details>

<details>
<summary><b>4. Standardize</b></summary>

```python
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)   # learn mean/std on TRAIN only
x_test_scaled = scaler.transform(x_test)         # reuse them on TEST
```

The scaler is fitted on the training set only. Fitting it on all the data would let test information leak into training.
</details>

<details open>
<summary><b>5. Choose k with cross-validation</b></summary>

```python
for k in range(3, 21, 2):                          # odd k → no tied votes with 2 classes
    score = cross_val_score(KNeighborsClassifier(n_neighbors=k),
                            x_train_scaled, y_train, cv=5, scoring="f1")
```

<img src="assets/02_f1_vs_k.png" width="620" alt="Mean F1-score for each k"/>

Each k is scored by a 5-fold cross-validation on the **training set**, so the test set stays untouched until the very end. The best value is **k = 17**, with a mean F1 of **0.646**.
</details>

<details open>
<summary><b>6. Evaluate on the test set</b></summary>

```python
knn_final = KNeighborsClassifier(n_neighbors=17).fit(x_train_scaled, y_train)
y_pred = knn_final.predict(x_test_scaled)
```

<img src="assets/03_confusion_matrix.png" width="400" alt="Confusion matrix on the test set"/>

| Class | Precision | Recall | F1 | Cells |
|---|:-:|:-:|:-:|:-:|
| 0 · non-cancerous | 0.29 | 0.22 | 0.25 | 9 |
| 1 · cancerous | 0.46 | 0.55 | 0.50 | 11 |
| **Accuracy** | | | **0.40** | 20 |

Only 8 of the 20 test cells are classified correctly, which is **worse than the 0.55 baseline**. The cross-validation F1 (0.646) was optimistic: with 80 training cells, the folds are tiny and the scores vary a lot.
</details>

<details>
<summary><b>7. Predict a new cell</b></summary>

```python
x_new = pd.DataFrame([[3.99, 2.55, 6.54, 1.44, 10.18, 16.32, 12.55, 60.12, 40.22, 55.40, 50.10]],
                     columns=features.columns)
y_new = knn_final.predict(scaler.transform(x_new))
print("Prediction:", "cancerous" if y_new[0] == 1 else "non-cancerous")   # → cancerous
```

- The new cell goes through the **same scaler** as the training data.
- `predict` returns an array like `[1]`, so `y_new[0]` is the class.
- Building `x_new` as a DataFrame with the training column names removes scikit-learn's *"X does not have valid feature names"* warning.

Given the test accuracy, this prediction should not be trusted.
</details>

---

## 🔍 Why does the model score so low?

Checking the columns against each other shows that **every feature is computed from `x1` and `x2`**:

| Feature | Formula |
|---|---|
| x3 | x1 + x2 |
| x4 | \|x1 − x2\| |
| x5 | x1 · x2 |
| x6, x7 | x1², x2² |
| x8, x9 | x1³, x2³ |
| x10, x11 | x1² · x2, x1 · x2² |

So the 11 columns carry the information of **only 2 numbers**. The other 9 add no new information, and they distort the distances KNN relies on.

<img src="assets/04_x1_x2_overlap.png" width="520" alt="x1 vs x2 colored by class"/>

In the x1/x2 plane the two classes are **mixed everywhere**: their averages are almost identical (x1 ≈ 5.4 for both, x2 ≈ 5.0 vs 5.5). A method based on "who are my neighbors" cannot work when neighbors are as likely to be of either class. The weak result comes from the **data**, not from a bug in the pipeline.

---

## 🎯 Key takeaways

1. **Scale before any distance-based model.** Without `StandardScaler`, `x8` alone would decide every neighbor.
2. **Use `stratify`** on small or imbalanced datasets, so train and test keep the same class proportions.
3. **Choose hyperparameters on the training set** (cross-validation), and keep the test set for the final grade only.
4. **Compare with a baseline.** 0.40 accuracy only looks bad once you know "always cancerous" gets 0.57.
5. **Look at where the features come from.** Here, 9 of the 11 columns are formulas of the other 2.

## ❓ Test yourself

<details>
<summary>1. Why only odd values of k?</summary>

With 2 classes, an odd number of neighbors can never produce a tied vote.
</details>

<details>
<summary>2. Why <code>fit_transform</code> on the train set but only <code>transform</code> on the test set?</summary>

The scaling must be learned from the training data only. Using the test set's mean and standard deviation would leak information about the test set into training.
</details>

<details>
<summary>3. What does <code>stratify=target</code> keep identical between train and test?</summary>

The percentage of each class, not the number of rows.
</details>

<details>
<summary>4. The CV F1 is 0.646 but the test F1 is 0.50. Why the gap?</summary>

The dataset is tiny: each CV fold has only 16 cells, and the test set 20. Scores on so few points vary a lot, and the k that won the CV is not guaranteed to win on new data.
</details>

<details>
<summary>5. Why can't KNN separate these classes, whatever k is?</summary>

All features come from x1 and x2, and in that plane the cancerous and non-cancerous cells are mixed together. A point's neighbors are about as likely to belong to either class.
</details>

---

## 📂 Files

| File | Content |
|---|---|
| [`knn_classification.ipynb`](knn_classification.ipynb) | Full notebook with every output, commented in English |
| [`data/Data_cellules_positive.xlsx`](data/Data_cellules_positive.xlsx) | 100 cells, 11 features + label · provided with the EHEIM course lab |
| [`assets/`](assets/) | Figures and the decision-regions animation |

<div align="center">

[⬅️ Back to all models](../README.md)

</div>
