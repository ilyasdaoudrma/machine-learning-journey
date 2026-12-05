<div align="center">

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0B1215,100:023E8A&height=110&section=header&text=01%20%C2%B7%20Linear%20Regression&fontSize=38&fontColor=E7E9EB&animation=fadeIn" width="100%" alt="01 · Linear Regression"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ilyasdaoudrma/machine-learning-journey/blob/main/01-linear-regression/linear_regression.ipynb)
<img src="https://img.shields.io/badge/R%C2%B2%20simple-0.902-00B4D8?style=flat-square"/>
<img src="https://img.shields.io/badge/R%C2%B2%20multiple-0.988-2DC653?style=flat-square"/>
<img src="https://img.shields.io/badge/scikit--learn-LinearRegression-F7931E?style=flat-square&logo=scikitlearn&logoColor=E7E9EB"/>

**Lab 4 · EHEIM** · Simple and multiple linear regression on two real datasets.
<br/>
<sub>📓 The notebook is in French; this page explains every question and answer in English.</sub>

</div>

---

## ⚡ TL;DR

| | 🧪 Exercise 1: Simple regression | 🎓 Exercise 2: Multiple regression |
|---|---|---|
| **Question** | Can years of experience predict a salary? | Can study habits predict a student's performance? |
| **Data** | 30 employees, 1 feature | 10 000 students (9 873 after removing duplicates), 5 features |
| **Model** | `Salary = 24 380.20 + 9 423.82 × Years` | `Performance = −33.98 + 2.85·Hours + 1.02·Prev + 0.57·Extra + 0.47·Sleep + 0.19·Papers` |
| **R²** | **0.902** | **0.988** |
| **RMSE** | ≈ 7 059 (on salaries from 37k to 122k) | ≈ 2.08 points (on a 10 to 100 scale) |

<table>
<tr>
<td width="56%"><img src="assets/gradient_descent.gif" alt="Gradient descent fitting the salary line"/></td>
<td width="44%"><img src="assets/regression_plane_3d.gif" alt="Rotating 3D regression plane"/></td>
</tr>
<tr>
<td><sub>Gradient descent converging to the same line scikit-learn finds (β0 = 24 380, β1 = 9 424).</sub></td>
<td><sub>The multiple regression model seen as a plane: performance vs hours studied and previous scores (other features held at their mean).</sub></td>
</tr>
</table>

---

## 🧠 The idea in one minute

Linear regression draws the **straight line** (or, with several features, the flat **plane**) that best fits the data:

$$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_n x_n$$

- **β0** is the intercept: the prediction when every feature is 0.
- **βi** is the slope for feature *i*: how much the prediction changes when *xi* goes up by 1, all other features staying the same.
- "Best fit" means the line that makes the **squared errors** as small as possible (ordinary least squares).

Two numbers tell us how good the model is:

| Metric | Formula | Reads as |
|---|---|---|
| **MSE** | $\frac{1}{n}\sum (y - \hat{y})^2$ | Average squared error, in the target's unit **squared**. Lower is better. |
| **R²** | $1 - \frac{\sum (y - \hat{y})^2}{\sum (y - \bar{y})^2}$ | Share of the target's variation the model explains. 1 is perfect, 0 is no better than always guessing the mean. |

---

## 🧪 Exercise 1: Simple linear regression

**Dataset:** [`Salary_dataset.csv`](data/Salary_dataset.csv), 30 rows · `YearsExperience` → `Salary`

<details>
<summary><b>Q1. Load the dataset</b></summary>

```python
df = pd.read_csv(DATA_URL + "Salary_dataset.csv")
```

`pd.read_csv` reads the CSV file into a **DataFrame**, a table with named columns. `DATA_URL` points to the [`data/`](data/) folder of this repo, so the notebook works in Colab without any upload.
</details>

<details>
<summary><b>Q2. Show the first rows and an overview of the data</b></summary>

```python
df.head()       # first 5 rows
df.info()       # column types and non-null counts
df.describe()   # mean, std, min, max, quartiles
```

The file has an extra column, `Unnamed: 0`. It is an old row number saved by mistake, not real data, so it is removed:

```python
df = df.drop(columns=["Unnamed: 0"])
```

Salaries go from about **37 700** to **122 400**, and experience from **1.2** to **10.6** years.
</details>

<details>
<summary><b>Q3. Check for missing values</b></summary>

```python
df.isnull().sum()   # → 0 missing values in every column
df = df.dropna()    # safety step: shape stays (30, 2)
```

No missing values, so nothing is lost.
</details>

<details open>
<summary><b>Q4. Scatter plot of the relationship</b></summary>

<img src="assets/01_scatter_salary.png" width="560" alt="Salary vs years of experience"/>

The points line up almost on a straight upward line: **more experience, higher salary**. A linear model is a good choice.
</details>

<details>
<summary><b>Q5. Define X (feature) and y (target)</b></summary>

```python
X = df[["YearsExperience"]]   # double brackets → DataFrame, shape (30, 1)
y = df["Salary"]              # single brackets → Series, shape (30,)
```

scikit-learn expects **X in two dimensions** (rows × columns), even with a single feature. That is why `X` uses double brackets.
</details>

<details>
<summary><b>Q6. Split into training (80%) and test (20%) sets</b></summary>

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# train: (24, 1)   test: (6, 1)
```

The model learns on 24 rows and is graded on 6 rows it has **never seen**. Testing on the training data would measure memory, not prediction. `random_state=42` makes the split reproducible.
</details>

<details>
<summary><b>Q7 and Q8. Create and train the model</b></summary>

```python
model = LinearRegression()
model.fit(X_train, y_train)
```

`fit` computes the β values that minimise the squared errors on the training set.
</details>

<details open>
<summary><b>Q9. Coefficients β0 and β1</b></summary>

```python
model.intercept_   # β0 = 24 380.20
model.coef_[0]     # β1 =  9 423.82
```

$$\text{Salary} = 24\,380.20 + 9\,423.82 \times \text{Years}$$

- **β1 = 9 423.82**: each extra year of experience adds about **9 424** to the predicted salary.
- **β0 = 24 380.20**: the predicted salary with 0 years of experience, a starting salary.
</details>

<details>
<summary><b>Q10 and Q11. Predict on the test set and compare</b></summary>

```python
y_pred = model.predict(X_test)
```

| Years | Real salary | Predicted | Error |
|:-:|--:|--:|--:|
| 9.7 | 112 636 | 115 791 | −3 155 |
| 5.0 | 67 939 | 71 499 | −3 560 |
| 8.3 | 113 813 | 102 598 | 11 215 |
| 5.4 | 83 089 | 75 269 | 7 820 |
| 3.3 | 64 446 | 55 479 | 8 967 |
| 3.8 | 57 190 | 60 191 | −3 001 |

Predictions are close. The biggest miss (8.3 years, about 11k) is a person paid above the trend.
</details>

<details open>
<summary><b>Q12. Evaluate with R² and MSE</b></summary>

```python
r2_score(y_test, y_pred)            # R²   = 0.9024
mean_squared_error(y_test, y_pred)  # MSE  = 49 830 096.86
np.sqrt(mse)                        # RMSE = 7 059.04
```

The model explains about **90%** of the salary variation on unseen data. The MSE looks huge only because it is in **salary squared**. Its square root, the RMSE, says the model is off by about **7 000** on average, which is small next to salaries of 40k to 120k.
</details>

<details open>
<summary><b>Q13. Plot the data with the regression line</b></summary>

<img src="assets/02_regression_line.png" width="560" alt="Regression line over training and test data"/>

The red line passes through the middle of both the training points (blue) and the test points (orange).
</details>

---

## 🎓 Exercise 2: Multiple linear regression

**Dataset:** [`Student_Performance.csv`](data/Student_Performance.csv), 10 000 rows · 5 features → `Performance Index`

| Feature | Type | Range |
|---|---|---|
| Hours Studied | number | 1 to 9 |
| Previous Scores | number | 40 to 99 |
| Extracurricular Activities | text (Yes / No) | 2 values |
| Sleep Hours | number | 4 to 9 |
| Sample Question Papers Practiced | number | 0 to 9 |

<details>
<summary><b>T1. Load the dataset</b></summary>

```python
df2 = pd.read_csv(DATA_URL + "Student_Performance.csv")
```
</details>

<details open>
<summary><b>T2. Visualize and clean the data</b></summary>

```python
df2.isnull().sum()       # 0 missing values
df2.duplicated().sum()   # 127 duplicated rows
df2 = df2.drop_duplicates()   # → (9 873, 6)
```

The duplicates are removed **before** splitting. Otherwise the same student could end up in both the training and the test set, and the test score would be too optimistic.

<img src="assets/03_histograms.png" width="720" alt="Histograms of every numeric column"/>

<img src="assets/04_boxplots.png" width="720" alt="Box plots of every numeric column"/>

No extreme outliers: every value stays in a realistic range.

**Which features move with the target?**

```python
df2.corr(numeric_only=True)["Performance Index"].sort_values(ascending=False)
```

| Feature | Correlation with performance |
|---|:-:|
| Previous Scores | **0.915** (very strong) |
| Hours Studied | 0.375 (moderate) |
| Sleep Hours | 0.050 (almost none alone) |
| Sample Question Papers Practiced | 0.043 (almost none alone) |

`Extracurricular Activities` does not appear yet: it is still text, and `numeric_only=True` skips it.
</details>

<details>
<summary><b>T3. Split into training (80%) and test (20%) sets</b></summary>

```python
X = df2.drop(columns=["Performance Index"])
y = df2["Performance Index"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# train: (7 898, 5)   test: (1 975, 5)
```
</details>

<details>
<summary><b>T4. Encode the categorical feature (Yes / No → 1 / 0)</b></summary>

```python
X_train = X_train.copy()
X_test = X_test.copy()
mapping = {"Yes": 1, "No": 0}
X_train["Extracurricular Activities"] = X_train["Extracurricular Activities"].map(mapping)
X_test["Extracurricular Activities"] = X_test["Extracurricular Activities"].map(mapping)
```

A linear model only understands numbers. `.copy()` avoids pandas' `SettingWithCopyWarning`, and a check confirms **0 missing values** after the mapping.
</details>

<details>
<summary><b>T5. Train the multiple regression model</b></summary>

```python
model2 = LinearRegression()
model2.fit(X_train, y_train)
```
</details>

<details open>
<summary><b>T6. Coefficients and their meaning</b></summary>

| Feature | β | Meaning (all other features unchanged) |
|---|--:|---|
| *Intercept* | −33.98 | Baseline, not meaningful alone (no student has 0 everywhere) |
| Hours Studied | **2.851** | +1 hour of study → **+2.85** points |
| Previous Scores | **1.018** | +1 previous point → **+1.02** points |
| Extracurricular Activities | 0.574 | Doing activities → **+0.57** points |
| Sleep Hours | 0.472 | +1 hour of sleep → **+0.47** points |
| Sample Question Papers Practiced | 0.189 | +1 practice paper → **+0.19** points |

> ⚠️ **Trap:** the biggest coefficient is *not* the most important feature. Hours go from 1 to 9 while previous scores go from 40 to 99, so the coefficients are on different scales. Across their full range, Previous Scores move the prediction by about **60 points** and Hours Studied by about **23 points**. The correlation (0.915 vs 0.375) tells the same story: **Previous Scores matter most.**

> 💡 Sleep Hours has almost no correlation on its own (0.05), yet its coefficient is clearly positive. Its small effect is hidden behind the huge effect of Previous Scores. Multiple regression holds the other features fixed, which reveals it.
</details>

<details open>
<summary><b>T7. Evaluate with R² and MSE</b></summary>

```python
y_pred2 = model2.predict(X_test)
r2_score(y_test, y_pred2)            # R²   = 0.9884
mean_squared_error(y_test, y_pred2)  # MSE  = 4.3059
np.sqrt(mse_2)                       # RMSE = 2.0751
```

The model explains **98.8%** of the variation in performance and is off by about **2 points** on a 10 to 100 scale. It is also more trustworthy than Exercise 1's model, because it was tested on 1 975 students instead of 6.
</details>

<details open>
<summary><b>T8. Predicted vs actual values</b></summary>

<img src="assets/05_predicted_vs_actual.png" width="520" alt="Predicted vs actual performance"/>

Each dot is a test student. The closer it is to the red diagonal (y = x), the better the prediction. The cloud hugs the line tightly, with no curve or drift: the linear model fits this data well.
</details>

---

## 🎯 Key takeaways

1. **Explore before you model.** A scatter plot and a correlation table already predicted which features would matter.
2. **Clean before you split.** Dropping the useless column and the 127 duplicates kept the evaluation honest.
3. **Always evaluate on unseen data.** The train/test split is what makes R² meaningful.
4. **Compare models with R², not MSE.** MSE is in the target's unit squared (salary² vs points²), so the two exercises' MSEs cannot be compared. R² has no unit.
5. **Coefficient size ≠ importance** when features have different scales.

## ❓ Test yourself

<details>
<summary>1. Why <code>df[["YearsExperience"]]</code> with two pairs of brackets?</summary>

scikit-learn expects X in 2 dimensions (a table). Single brackets return a 1-dimensional Series.
</details>

<details>
<summary>2. What does β1 = 9 423.82 mean in plain words?</summary>

Each extra year of experience adds about 9 424 to the predicted salary.
</details>

<details>
<summary>3. Why split into train and test instead of evaluating on all the data?</summary>

To measure the model on data it has never seen. Otherwise we measure memory, not prediction.
</details>

<details>
<summary>4. Why can't we compare the MSE of Exercise 1 with Exercise 2?</summary>

MSE is in the target's unit squared (salary² vs points²). The scales are completely different. R², which has no unit, is the fair comparison.
</details>

<details>
<summary>5. Hours Studied has the largest coefficient. Why is it not the most important feature?</summary>

The features have different scales (1 to 9 hours vs 40 to 99 points). The correlation (0.915 vs 0.375) shows Previous Scores matter most.
</details>

---

## 📂 Files

| File | Content |
|---|---|
| [`linear_regression.ipynb`](linear_regression.ipynb) | Full notebook with every output (in French) |
| [`data/Salary_dataset.csv`](data/Salary_dataset.csv) | 30 employees · [source on Kaggle](https://www.kaggle.com/datasets/abhishek14398/salary-dataset-simple-linear-regression) (CC0) |
| [`data/Student_Performance.csv`](data/Student_Performance.csv) | 10 000 students · [source on Kaggle](https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression) |
| [`assets/`](assets/) | Figures from the notebook and the two animations |

<div align="center">

[⬅️ Back to all models](../README.md)

</div>
