# Loan-Risk-Analysis-Feature-Engineering
# 🏦 Loan Risk Analysis & Feature Engineering

A complete, end-to-end data science project that predicts loan default risk using Python. Built as a learning/demo notebook, it walks through the full pipeline — from raw, messy data to a trained machine learning model that scores new loan applicants as **High Risk** or **Low Risk**.

## 📌 Project Description

This project simulates a real-world credit risk analysis workflow for a lending institution. Using a synthetic loan applicant dataset, the notebook demonstrates how to clean and explore data, engineer meaningful financial features, visualize risk patterns, and train a classification model to predict the probability that an applicant will default on their loan.

The goal is to showcase practical, job-ready skills across the data science lifecycle: **data cleaning → exploratory data analysis (EDA) → feature engineering → encoding & scaling → model training → evaluation → prediction.**

## 🚀 What's Inside

- **Data Cleaning**: Type coercion, text normalization, missing value imputation (median/mode)
- **Exploratory Data Analysis**: Summary statistics, duplicate/null checks, sorting & ranking
- **Feature Engineering**:
  - `Loan_to_Income` ratio
  - `Age_Group` binning
  - `Credit_Category` binning (Poor → Excellent, based on standard FICO bands)
- **Outlier Detection**: IQR-based outlier counts across key numeric features
- **Visualization**: Histograms, scatter plots, bar charts, Seaborn distribution/boxplots, and a correlation heatmap
- **Risk Analysis**: Default rates by education level and credit category
- **Machine Learning Pipeline**:
  - `ColumnTransformer` for numeric scaling + categorical one-hot encoding
  - `RandomForestClassifier` with class balancing
  - Stratified train/test split to prevent data leakage
- **Model Evaluation**: Accuracy, classification report, confusion matrix
- **Live Prediction**: Scores a new sample applicant and returns a default probability

## 🛠️ Tech Stack

- **Python 3**
- **NumPy** & **Pandas** — data manipulation
- **Matplotlib** & **Seaborn** — visualization
- **Scikit-learn** — preprocessing pipeline & Random Forest model

## 📂 Project Structure

```
loan-risk-analysis/
│
├── Loan_Risk_Analysis.ipynb   # Main notebook (EDA → ML pipeline)
├── data/
│   └── loan_data.csv          # Synthetic loan applicant dataset
└── README.md                  # Project documentation
```

## ▶️ How to Run

1. Clone the repository and navigate into the project folder
2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```
3. Place `loan_data.csv` inside a `data/` folder
4. Launch the notebook:
   ```bash
   jupyter notebook Loan_Risk_Analysis.ipynb
   ```
5. Run all cells top to bottom

## 📈 Sample Output

The final cell predicts default risk for a new applicant, e.g.:

```
Prediction: Low Risk
Estimated default probability: 12.4%
```

## 🔮 Future Work

This notebook is designed as the foundation for a future web-app version — a Flask API can be layered on top to serve real-time risk predictions.

## ⚠️ Disclaimer

This project uses **synthetic data for educational/demo purposes only** and is not intended for real lending or credit decisions.

## 📄 License

This project is open-sourced for learning purposes. Feel free to fork, adapt, and build on it.
