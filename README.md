# 📋 Credit-Wise Loan Approval System

An analytical machine learning pipeline designed to predict loan approval outcomes while strictly minimizing high-risk defaults. 

## 🎯 Business Objective
The primary goal of this project is to maximize **Precision** to protect institutional assets from False Positives—approving loans that ultimately end in default. While recall is important, the core business constraint dictates that avoiding bad loans takes absolute priority over maximizing total loan volume.

## 📊 Dataset & Preprocessing
The model is trained on a comprehensive dataset of applicants, featuring both numerical and categorical risk factors (Income, Credit Score, DTI Ratio, Collateral Value, etc.).

**Data Cleaning & Processing:**
* **Missing Value Imputation:** Utilized `SimpleImputer` (Mean for numerical, Most Frequent for categorical features).
* **Encoding:** Applied `LabelEncoder` for ordinal data (Education Level) and `OneHotEncoder` (dropping the first column to avoid multi-collinearity) for nominal data.
* **Feature Scaling:** Standardized the distribution using `StandardScaler` to optimize linear algorithms.

## 🛠️ Feature Engineering
Exploratory Data Analysis (EDA) and correlation heatmaps revealed that Credit Score and Debt-to-Income (DTI) ratio were the strongest predictors of approval. To capture non-linear relationships and amplify these features, polynomial transformations were applied:
* $DTI\_Ratio^2$ (`DTI_Ratio_sq`)
* $Credit\_Score^2$ (`Credit_Score_sq`)

## 🧠 Model Evaluation
Several machine learning algorithms were evaluated against the strict Precision constraint. 

| Model | Precision | Recall | F1-Score | Accuracy | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | **~79.0%** | ~80.3% | ~79.6% | ~87.5% | 🏆 **Best Performer.** Highly balanced with the lowest rate of False Positives. |
| **Naive Bayes** | ~78.3% | ~77.0% | ~77.6% | ~86.5% | Strong baseline, but slightly higher risk tolerance. |
| **K-Nearest Neighbors (KNN)** | ~62.0% | ~50.8% | ~55.8% | ~75.5% | Discarded. Distance metrics degraded due to high feature sparsity from One-Hot Encoding. |

## 💻 Tech Stack
* **Language:** Python
* **Libraries:** Pandas, NumPy, Scikit-Learn, Seaborn, Matplotlib

## 🚀 How to Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/Raghvendrasharma1708/Credit-wise-loan-system.git](https://github.com/Raghvendrasharma1708/Credit-wise-loan-system.git)
2. Install the required dependencies:
   ```bash
   pip install pandas numpy scikit-learn seaborn matplotlib
3. Open the notebook in Jupyter or VS Code to execute the end-to-end pipeline.   
