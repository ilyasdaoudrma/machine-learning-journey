<div align="center">

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0B1215,100:023E8A&height=110&section=header&text=03%20%C2%B7%20Polynomial%20Regression&fontSize=38&fontColor=E7E9EB&animation=fadeIn" width="100%" alt="03 · Polynomial Regression"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ilyasdaoudrma/machine-learning-journey/blob/main/03-polynomial-regression/polynomial_regression.ipynb)
<img src="https://img.shields.io/badge/test%20R%C2%B2-0.980-2DC653?style=flat-square"/>
<img src="https://img.shields.io/badge/test%20RMSE-52%20g-00B4D8?style=flat-square"/>
<img src="https://img.shields.io/badge/best%20model-degree%202%20%2B%20Ridge-457B9D?style=flat-square"/>
<img src="https://img.shields.io/badge/scikit--learn-Pipeline%20%2B%20GridSearchCV-F7931E?style=flat-square&logo=scikitlearn&logoColor=E7E9EB"/>

**Lab 6 · EHEIM** · Predicting the weight of a fish from its measurements and its species.
<br/>
<sub>📓 The notebook is written in French.</sub>

</div>

---

## ⚡ TL;DR

| | |
|---|---|
| **Question** | Can we predict the weight of a fish from 5 measurements and its species? |
| **Data** | 158 fish (159 minus one with a weight of 0 g) · 7 species · 126 train / 32 test |
| **Best model** | Degree 2 + one-hot species + `Ridge(alpha=1)`, chosen by `GridSearchCV` |
| **Test set** | R² = **0.980** · RMSE = **52 g** |
| **Lesson** | Degree 4 without regularization is almost perfect on train (0.9999) and useless on test. Ridge fixes it. |

<div align="center">
  <img src="assets/degree_overfitting.gif" width="88%" alt="Polynomial curve on fish data as the degree grows from 1 to 12, with train and test R²"/>
  <br/>
  <sub><i>One feature (Length3), degree 1 to 12. The train score keeps rising while the test score collapses. Test points below 0.6 are drawn at the bottom edge; the real value is in the title.</i></sub>
</div>

---

## 🧪 Questions and answers

**Dataset:** [`Fish.csv`](data/Fish.csv) · `Species`, `Length1`, `Length2`, `Length3`, `Height`, `Width` → `Weight`

<details>
<summary><b>Part 1. Explore and prepare the data</b></summary>

- No missing values, but one fish weighs 0 g. That is impossible, so the row is removed.
- The weight follows a **curve**, not a straight line.
- `Length1`, `Length2` and `Length3` are correlated above 0.99: they carry almost the same information.

<img src="assets/01_scatter_measures.png" width="800" alt="Weight against each of the 5 measurements"/>
</details>

<details open>
<summary><b>Part 2. Polynomial regression on one feature</b></summary>

| Degree | R² train | R² test | RMSE test | Predicted weight at 10 cm |
|:-:|:-:|:-:|:-:|:-:|
| 1 | 0.848 | 0.862 | 136.0 g | -206.7 g |
| 2 | 0.876 | 0.870 | 132.1 g | -77.2 g |
| 3 | 0.882 | 0.883 | 125.4 g | **5.3 g** |

<img src="assets/02_three_degrees.png" width="620" alt="Degrees 1, 2 and 3 on the same plot"/>

Degree 3 makes sense: weight depends on volume, and volume is a length cubed. It is also the only one of the three that gives a possible weight for a 10 cm fish.
</details>

<details open>
<summary><b>Part 3. Pipelines and overfitting with 5 features</b></summary>

| Degree | Coefficients | R² train | R² test |
|:-:|:-:|:-:|:-:|
| 1 | 5 | 0.879 | 0.904 |
| 2 | 20 | 0.985 | 0.971 |
| 3 | 55 | 0.993 | 0.982 |
| 4 | 125 | 0.9999 | **-188.8** |
| 5 | 251 | 0.9999 | **-60.7** |

At degree 4 there are 125 coefficients (plus the intercept) for 126 training fish, so the model can nearly memorize them. The exact test scores at degrees 4 and 5 vary slightly between machines, because the problem is numerically unstable.
</details>

<details>
<summary><b>Part 4. Encode the species</b></summary>

The species has no natural order, so numbering it 0 to 6 would invent one. `OneHotEncoder` creates 7 columns instead.

| Degree | R² test without species | R² test with species |
|:-:|:-:|:-:|
| 1 | 0.904 | 0.950 |
| 2 | 0.971 | 0.980 |
</details>

<details open>
<summary><b>Part 5. Ridge and Lasso</b></summary>

| Degree 4 model | R² train | R² test | Largest coefficient |
|---|:-:|:-:|:-:|
| No regularization | 0.9999 | -73.8 | ≈ 2.4 billion |
| `Ridge(alpha=1)` | 0.987 | **0.979** | 48.6 |

<img src="assets/03_ridge_alpha.png" width="560" alt="R² against alpha"/>

When alpha is very large, the coefficients shrink to almost 0 and the model underfits. At degree 2, `Lasso(alpha=1)` sets **15 of the 27** coefficients to exactly 0 and still reaches a test R² of 0.979.
</details>

<details>
<summary><b>Part 6. Cross-validation and grid search</b></summary>

4 degrees × 5 alphas × 5 folds = **100 fits**. Best combination: degree 2, alpha 1, mean CV R² = **0.981**.

Without regularization, the mean CV R² is 0.887, 0.953 and 0.817 for degrees 1 to 3, and about -153 for degree 4.
</details>

<details open>
<summary><b>Part 7. Final results</b></summary>

| Model | R² train | R² test | RMSE test |
|---|:-:|:-:|:-:|
| Straight line, Length3 only | 0.848 | 0.862 | 136 g |
| Degree 4, no regularization | 0.9999 | -73.8 | 3168 g |
| **Degree 2 + species + Ridge** | **0.983** | **0.980** | **52 g** |

<img src="assets/04_predicted_vs_actual.png" width="460" alt="Predicted against actual weight, by species"/>

The largest errors are on heavy fish, around 1000 g and more. A new perch of 29 cm is predicted at 267 g, in line with similar perch in the data (218 to 300 g).

**Bonus:** the same search with Lasso gives almost the same CV score (0.980) with only 12 features out of 27.
</details>

---

## 🎯 Key takeaways

1. **Polynomial regression is still linear regression**, on extra columns such as x² and x³.
2. **Compare train and test scores.** A big gap means overfitting; two low scores mean underfitting.
3. **Regularization can save a model that is too complex**, but the features must be scaled first.
4. **Choose the model with cross-validation**, and keep the test set for the end.

## 📂 Files

| File | Content |
|---|---|
| [`polynomial_regression.ipynb`](polynomial_regression.ipynb) | Full notebook with every output, in French |
| [`data/Fish.csv`](data/Fish.csv) | 159 fish · Kaggle "Fish Market" by aungpyaeap (original page no longer online) · [CC0 version on Kaggle](https://www.kaggle.com/datasets/vipullrathod/fish-market) |
| [`assets/`](assets/) | Figures and the overfitting animation |

<div align="center">

[⬅️ Back to all models](../README.md)

</div>
