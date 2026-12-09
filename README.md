# Machine Learning University Subject

> End-to-end machine learning practice: regression, classification, and exploratory data analysis built during a university Machine Learning course. Complete workflows — from data cleaning and visualization to model training, validation, and evaluation — implemented in Python with scikit-learn, pandas, and seaborn.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)  ![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=for-the-badge&logo=numpy&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white) ![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white) 

---



## 📖 About

This repository contains hands-on machine learning scripts developed as part of a university-level Machine Learning subject. The project covers the full modeling pipeline across four notebooks:

- **Regression** — simple linear regression implemented from scratch (ordinary least squares) on synthetic data, with residual/error analysis.
- **Regression Tasks** — house price prediction on the California Housing dataset using linear and polynomial regression, feature engineering with one-hot encoding, and bias/variance diagnosis.
- **Classification** — weather-based rain forecasting with five classifiers (KNN, Decision Tree, Logistic Regression, Linear SVM, RBF SVM), precision/recall evaluation, and ROC–AUC analysis.
- **Titanic** — survival prediction on the Titanic passenger dataset with missing-value imputation, preprocessing pipelines, model comparison, and a final validated Decision Tree model.

Each notebook is self-contained, documented, and includes exploratory data analysis, visualizations, training/validation/test splits, and performance metrics.

---



## 📑 Table of Contents

1. [Project Structure](#-project-structure)
2. [Datasets](#-datasets)
3. [Notebooks & Results](#-notebooks--results)
4. [Key Results at a Glance](#-key-results-at-a-glance)
5. [Skills & Technologies](#-skills--technologies)
6. [How to Run](#-how-to-run)
7. [Key Takeaways](#-key-takeaways)

---



## 🗂 Project Structure

```text
MachineLearningUniversitySubject/
├── README.md                      # Project overview and results
├── Regression.ipynb               # Simple linear regression from scratch (OLS)
├── RegressionTasks.ipynb          # California housing: linear & polynomial regression
├── Classification.ipynb           # Rain prediction: multi-model classification
├── Titanic.ipynb                  # Titanic survival: preprocessing & model selection
└── data/                          # Input datasets
    ├── housing.csv                # California housing (20,640 records)
    ├── reglin_1.csv               # Synthetic regression dataset #1
    ├── reglin_2.csv               # Synthetic regression dataset #2
    ├── reglin_3.csv               # Synthetic regression dataset #3
    └── weather_Portland.csv       # Weather observations, Portland (4,897 records)
```

> ⚠️ Note: `Titanic.ipynb` loads `titanic.csv`, which is a well-known public dataset but is **not included** in this repository.

---



## 🧪 Notebooks & Results



### 1. Regression.ipynb — Simple Linear Regression from Scratch

Implements ordinary least squares (OLS) linear regression **without using scikit-learn** — coefficients are computed directly with NumPy using the normal equations.


| Dataset        | Model   | Equation              | MAE        | MSE    | RMSE   |
| -------------- | ------- | --------------------- | ---------- | ------ | ------ |
| `reglin_1.csv` | Model 1 | ŷ = 1.9777·x − 4.9033 | **0.7446** | 0.8439 | 0.9187 |
| `reglin_2.csv` | Model 2 | —                     | 2.5408     | 8.5042 | 2.9162 |
| `reglin_3.csv` | Model 3 | —                     | 2.6176     | 8.8797 | 2.9799 |


**What it demonstrates:** gradient-free OLS derivation, residual visualization, and regression quality diagnostics (MAE/MSE/RMSE).

---



### 2. RegressionTasks.ipynb — California House Price Prediction

Exploratory analysis and regression modeling on the California Housing dataset (≈20.6k records, 10 features). Target: `median_house_value`.

**Preprocessing & EDA:** missing-value inspection (`total_bedrooms`), categorical distribution (`ocean_proximity`), pairplots, histograms, boxplots, and IQR-based outlier detection.

**Models compared:** Linear Regression and polynomial regressions (2nd–5th degree), with and without one-hot encoding of `ocean_proximity`. Train/test split: 80/20.


| Model                               | Train MAE     | Train RMSE    | Train R²   | Test MAE      | Test RMSE     | Test R²    |
| ----------------------------------- | ------------- | ------------- | ---------- | ------------- | ------------- | ---------- |
| Linear Regression                   | 49,511.84     | 67,828.99     | 0.6558     | 49,839.56     | 68,501.53     | 0.6419     |
| 2nd-Degree Polynomial               | 43,202.54     | 60,854.02     | 0.7230     | 43,744.64     | 62,043.56     | 0.7062     |
| 3rd-Degree Polynomial               | 40,171.98     | 56,890.14     | 0.7579     | 41,124.44     | 58,535.95     | 0.7385     |
| 4th-Degree Polynomial               | 39,556.84     | 55,630.95     | 0.7685     | 41,458.52     | 60,984.19     | 0.7162     |
| 5th-Degree Polynomial               | 40,445.60     | 56,417.94     | 0.7619     | 44,099.50     | 69,400.30     | 0.6325     |
| Linear Regression (One-Hot)         | 48,969.79     | 67,280.26     | 0.6614     | 49,532.59     | 68,160.75     | 0.6455     |
| 2nd-Degree Polynomial (One-Hot)     | 42,500.28     | 59,832.09     | 0.7322     | 43,102.27     | 61,300.75     | 0.7132     |
| **3rd-Degree Polynomial (One-Hot)** | **38,982.84** | **55,510.71** | **0.7695** | **39,864.37** | **57,435.32** | **0.7483** |


**Key insight:** model performance improves up to the 3rd-degree polynomial; higher degrees overfit (train error keeps falling while test error rises). One-hot encoding the categorical `ocean_proximity` feature further improves generalization.

---



### 3. Classification.ipynb — Rain Prediction (Weather, Portland)

Binary classification: will it rain tomorrow (`RainTomorrow`)? Dataset: 4,897 weather records with 24 columns. Preprocessing drops leakage-prone and low-signal columns (`Date`, `Location`, `Evaporation`, `Sunshine`, `RainToday`, `RISK_MM`), handles missing values, and trains/test splits the data.

**Models compared:** KNN, Decision Tree, Logistic Regression, Linear SVM, RBF SVM.


| Model               | Accuracy (Train) | Accuracy (Test) | Precision (Test) | Recall (Test) |
| ------------------- | ---------------- | --------------- | ---------------- | ------------- |
| KNN                 | 0.8202           | 0.6973          | 0.5993           | 0.4884        |
| Decision Tree       | 0.7938           | 0.7662          | 0.7480           | 0.5318        |
| Logistic Regression | 0.8035           | **0.7745**      | 0.7273           | 0.6012        |
| SVM (Linear)        | 0.8017           | 0.7724          | 0.7222           | 0.6012        |
| SVM (RBF)           | 0.8340           | 0.7735          | 0.7380           | 0.6999        |


**Best test accuracy:** Logistic Regression — **77.45%**.

The notebook also plots ROC curves and computes AUC scores to evaluate the probability calibration of the probabilistic models (Decision Tree and Logistic Regression).

---



### 4. Titanic.ipynb — Titanic Survival Prediction

Survival classification on the Titanic passenger list (1,309 records). End-to-end pipeline with scikit-learn `Pipeline` and `ColumnTransformer`.

**Data cleaning:** missing-value strategy by column — `age` imputed (IterativeImputer), `embarked` imputed (mode), `fare` imputed (median); high-leakage columns dropped (`boat`, `body`, `cabin`, `ticket`, `home_dest`); categorical features one-hot encoded; numeric features scaled with MinMaxScaler.

**Model validation (train/validation split):**


| Model                     | Validation Accuracy | Validation F1 |
| ------------------------- | ------------------- | ------------- |
| Baseline (majority class) | 0.6183              | 0.0000        |
| SVM                       | 0.7901              | 0.6452        |
| Decision Tree             | 0.7939              | 0.6707        |
| Random Forest             | 0.7939              | 0.6707        |
| Logistic Regression       | 0.8130              | 0.7538        |
| **KNN**                   | **0.8206**          | **0.7459**    |


The best model (Decision Tree, depth=3, leaf=1 after tuning) was retrained on train + validation data and evaluated on the held-out test set:


| Metric       | Test Result         |
| ------------ | ------------------- |
| **Accuracy** | **0.8435 (84.35%)** |
| **F1-score** | **0.7807**          |


Includes confusion matrix and classification report (precision/recall/F1 per class).

---



## 📊 Key Results at a Glance


| Notebook         | Task                                    | Best Model                      | Metric        | Result     |
| ---------------- | --------------------------------------- | ------------------------------- | ------------- | ---------- |
| Regression       | Simple linear regression (from scratch) | OLS on `reglin_1`               | RMSE          | **0.9187** |
| Regression Tasks | House price regression                  | 3rd-degree polynomial + one-hot | Test R²       | **0.7483** |
| Classification   | Rain tomorrow (binary)                  | Logistic Regression             | Test Accuracy | **77.45%** |
| Titanic          | Survival prediction                     | Decision Tree (depth=3)         | Test Accuracy | **84.35%** |


---



## 🛠 Skills & Technologies

**Languages & tools:** Python 3, Jupyter / Google Colab, Git

**Data stack:** pandas, NumPy, matplotlib, seaborn

**Machine learning (scikit-learn):**

- Regression: OLS (from scratch), Linear Regression, PolynomialFeatures, train/test split, MAE/MSE/RMSE/R²
- Classification: KNN, Decision Tree, Random Forest, Logistic Regression, Linear & RBF SVM
- Preprocessing: MinMaxScaler, OneHotEncoder, IterativeImputer, SimpleImputer, ColumnTransformer, Pipeline
- Evaluation: accuracy, precision, recall, F1-score, confusion matrix, ROC curve, AUC, cross-validation
- Diagnostics: bias/variance analysis, outlier detection (IQR), categorical encoding, missing-value imputation

---



## ▶ How to Run

1. **Clone the repository**
  ```bash
   git clone https://github.com/<your-username>/MachineLearningUniversitySubject.git
   cd MachineLearningUniversitySubject
  ```
2. **Install dependencies**
  ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
  ```
3. **Open a notebook**
  ```bash
   jupyter notebook
  ```
   Or upload any `.ipynb` file to [Google Colab](https://colab.research.google.com/) and run it directly.
4. **Datasets** — all required CSVs are in `data/`, except `titanic.csv` (see note in [Project Structure](#-project-structure)).

---



## 🎯 Key Takeaways

- Implemented ordinary least squares regression **from first principles** with NumPy, then cross-checked against scikit-learn.
- Diagnosed overfitting empirically: polynomial degree above 3 reduced training error but increased test error on housing data — a practical demonstration of the bias–variance tradeoff.
- Identified and avoided **target leakage** (e.g., excluding `boat`/`body` columns in Titanic, `RISK_MM` in weather classification).
- Built production-style scikit-learn pipelines combining imputation, encoding, scaling, and classification in a single reproducible object.
- Compared multiple algorithms on the same data and selected models based on validation performance, not training score.

