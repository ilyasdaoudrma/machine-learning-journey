<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0B1215,55:023E8A,100:00B4D8&height=230&section=header&text=Machine%20Learning%20Journey&fontSize=50&fontColor=E7E9EB&animation=fadeIn&fontAlignY=36&desc=From%20linear%20regression%20to%20deep%20learning%2C%20one%20model%20at%20a%20time&descAlignY=56&descSize=17" width="100%" alt="Machine Learning Journey"/>

<a href="#-model-gallery">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=21&duration=2800&pause=900&color=00B4D8&center=true&vCenter=true&width=720&lines=%F0%9F%A7%A0+Training+models+on+real+data;%E2%9A%A1+Every+notebook+opens+in+Google+Colab;%F0%9F%93%9A+Questions%2C+answers+and+results+for+every+lab;%F0%9F%9A%80+Regression+%E2%86%92+Classification+%E2%86%92+Deep+Learning" alt="Typing intro"/>
</a>

<br/>

<img src="https://img.shields.io/badge/Python-3.10+-3A86FF?style=for-the-badge&logo=python&logoColor=E7E9EB"/>
<img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=E7E9EB"/>
<img src="https://img.shields.io/badge/pandas-Data-150458?style=for-the-badge&logo=pandas&logoColor=E7E9EB"/>
<img src="https://img.shields.io/badge/NumPy-Math-013243?style=for-the-badge&logo=numpy&logoColor=E7E9EB"/>
<img src="https://img.shields.io/badge/Matplotlib-Plots-11557C?style=for-the-badge&logo=plotly&logoColor=E7E9EB"/>
<img src="https://img.shields.io/badge/Google%20Colab-Run%20online-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=E7E9EB"/>

<img src="https://img.shields.io/badge/models%20completed-3-2DC653?style=flat-square"/>
<img src="https://img.shields.io/github/last-commit/ilyasdaoudrma/machine-learning-journey?style=flat-square&color=00B4D8"/>
<img src="https://img.shields.io/github/repo-size/ilyasdaoudrma/machine-learning-journey?style=flat-square&color=457B9D"/>
<img src="https://img.shields.io/github/stars/ilyasdaoudrma/machine-learning-journey?style=flat-square&color=F9AB00"/>

</div>

---

<div align="center">
  <img src="01-linear-regression/assets/gradient_descent.gif" width="88%" alt="Gradient descent fitting a regression line to salary data"/>
  <br/>
  <sub><i>A model learning, step by step: gradient descent fits the salary line from lab 01 and lands on exactly the same coefficients as scikit-learn.</i></sub>
</div>

---

## 👋 About this repo

This is my **machine learning and deep learning portfolio**. Every lab I do in my AI courses at **EHEIM** ends up here as a clean, runnable project:

- 📓 **A notebook** with the full code and its outputs, readable directly on GitHub
- ❓ **The questions and my answers**, explained in plain words
- 📊 **Figures and animations** generated from the real data
- ⚡ **One click to run it**: every notebook opens in Google Colab and loads its data from this repo

The goal is simple: one repo that shows, model after model, how my understanding of machine learning grows.

## 🗂️ Model gallery

| # | Project | Model | Task | Datasets | Best score | Open |
|:-:|---|---|---|---|:-:|:-:|
| 01 | [📈 **Linear Regression**](01-linear-regression/) | Simple + multiple linear regression | Regression | Salary · Student Performance | **R² = 0.988** | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ilyasdaoudrma/machine-learning-journey/blob/main/01-linear-regression/linear_regression.ipynb) |
| 02 | [🎯 **KNN Classification**](02-knn-classification/) | K-Nearest Neighbors (k chosen by CV) | Binary classification | Cancer cells | **CV F1 = 0.646** · test acc 0.40 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ilyasdaoudrma/machine-learning-journey/blob/main/02-knn-classification/knn_classification.ipynb) |
| 03 | [🐟 **Polynomial Regression**](03-polynomial-regression/) | Polynomial features + Ridge / Lasso | Regression | Fish Market | **R² = 0.980** | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ilyasdaoudrma/machine-learning-journey/blob/main/03-polynomial-regression/polynomial_regression.ipynb) |

<div align="center">
  <img src="01-linear-regression/assets/regression_plane_3d.gif" width="46%" alt="Rotating 3D multiple regression plane"/>
  <img src="02-knn-classification/assets/knn_decision_regions.gif" width="40%" alt="KNN decision regions as k grows"/>
  <br/>
  <img src="03-polynomial-regression/assets/degree_overfitting.gif" width="86%" alt="Overfitting as the polynomial degree grows"/>
</div>

## 🧭 Roadmap

The next models will be added here as the course goes on.

```mermaid
flowchart LR
    A["📈 Linear Regression ✅"] --> B["🎯 KNN Classification ✅"]
    B --> P["🐟 Polynomial Regression ✅"]
    P --> B2["🎯 More classifiers"]
    B2 --> C["🌳 Trees and Ensembles"]
    C --> D["🧩 Clustering"]
    D --> E["🧠 Neural Networks"]
    E --> F["👁️ Deep Learning (CNN, RNN)"]
    style A fill:#023E8A,stroke:#00B4D8,color:#E7E9EB
    style B fill:#023E8A,stroke:#00B4D8,color:#E7E9EB
    style P fill:#023E8A,stroke:#00B4D8,color:#E7E9EB
```

## 🔁 How every project is built

```mermaid
flowchart LR
    D[("📦 Data")] --> E["🔍 Explore"]
    E --> C["🧹 Clean"]
    C --> S["✂️ Train / test split"]
    S --> T["🏋️ Train"]
    T --> V["📏 Evaluate"]
    V --> P["📊 Visualize and explain"]
```

## 📁 Repo structure

```text
machine-learning-journey/
├── 01-linear-regression/
│   ├── README.md                ← questions, answers, results
│   ├── linear_regression.ipynb  ← full notebook with outputs
│   ├── data/                    ← the datasets used
│   └── assets/                  ← figures and animations
├── 02-knn-classification/
│   ├── README.md
│   ├── knn_classification.ipynb
│   ├── data/
│   └── assets/
├── 03-polynomial-regression/
│   ├── README.md
│   ├── polynomial_regression.ipynb
│   ├── data/
│   └── assets/
├── requirements.txt
└── README.md                    ← you are here
```

Every new model gets its own numbered folder with the same layout: `04-…`, `05-…`, and so on.

## ⚡ Run it

**Online, nothing to install:** click any **Open in Colab** badge above.

**Locally:**

```bash
git clone https://github.com/ilyasdaoudrma/machine-learning-journey.git
cd machine-learning-journey
pip install -r requirements.txt
jupyter notebook
```

## 👤 Author

<div align="center">

**EL ASMI ILYAS DAOUD** · student at EHEIM

[![GitHub](https://img.shields.io/badge/GitHub-ilyasdaoudrma-0B1215?style=for-the-badge&logo=github&logoColor=E7E9EB)](https://github.com/ilyasdaoudrma)

⭐ If this repo helps you understand a model, a star is always appreciated.

</div>

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:00B4D8,45:023E8A,100:0B1215&height=120&section=footer" width="100%"/>
