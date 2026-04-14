# Income Prediction Using AdaBoost Classifier with Hyperparameter Tuning

## Problem Statement
The income classification problem involves predicting whether an individual
earns more or less than $50K annually based on demographic and employment
attributes such as age, education, occupation, marital status and work hours.

While individual Decision Trees overfit and Random Forest uses parallel
trees, AdaBoost takes a different approach — it builds trees sequentially,
focusing more on misclassified samples at each step. This project leverages
AdaBoost's boosting power on the Adult Census Dataset (32,561 records) to
build an accurate and optimized income prediction model.

## Objective
- Predict income category (<=50K or >50K) using AdaBoost Classifier
- Handle missing values encoded as ' ?' in the Adult dataset
- Apply One-Hot Encoding with drop_first=True to avoid multicollinearity
- Tune n_estimators, learning_rate and estimator depth using GridSearchCV
- Evaluate using Accuracy, Precision, Recall, F1 and Classification Report
- Compare Before and After tuning performance

## Dataset
| Detail | Info |
|---|---|
| Name | Adult Census Income Dataset |
| Records | 32,561 |
| Features | 14 |
| Target | income (<=50K or >50K) |
| Missing Values | Encoded as ' ?' |
| Class Distribution | 24,720 (<=50K) vs 7,841 (>50K) |

## Tech Stack
| Tool | Usage |
|---|---|
| Python | Programming Language |
| Pandas | Data Manipulation |
| NumPy | Numerical Operations |
| Scikit-learn | ML Model & Evaluation |
| Jupyter Notebook | Development Environment |

## ML Pipeline
```
1. Import Libraries
2. Load Dataset
3. Data Understanding
4. Data Preprocessing
   - Handle Missing Values (' ?' → NaN → dropna)
   - One-Hot Encoding (get_dummies, drop_first=True, dtype=int)
5. Model Building
   - Split Features & Target
   - Train-Test Split (80/20)
   - Model Before Tuning (default AdaBoost)
   - GridSearchCV Hyperparameter Tuning
   - Model After Tuning (best params)
6. Evaluation & Classification Report
```

## Results

| Metric | Before Tuning | After Tuning |
|---|---|---|
| **Accuracy** | 84.87% | **86.40%**  |
| **Precision** | 0.756 | **0.762**  |
| **Recall** | 0.530 | **0.615**  |
| **F1 Score** | 0.623 | **0.681**  |

### Best Parameters Found
| Parameter | Value |
|---|---|
| estimator | DecisionTreeClassifier(max_depth=3) |
| learning_rate | 1.0 |
| n_estimators | 200 |

## Key Insights
- Accuracy improved from **84.87% → 86.40%** after tuning 
- All 4 metrics improved after hyperparameter tuning 
- Recall improved significantly from **0.530 → 0.615** 
- F1 Score improved from **0.623 → 0.681** 
- max_depth=3 → deeper weak learners performed better than stumps 
- n_estimators=200 → 200 sequential trees boosted performance 
- Class imbalance present: 4976 (<=50K) vs 1537 (>50K)
- Weighted avg F1 Score = 0.86 → strong model performance 
- AdaBoost outperformed single Decision Tree (~85% → 86.40%) 
- GridSearchCV with 5-fold CV used to find optimal parameters
  
## Project Structure
```
Income-Prediction-AdaBoost-Classifier/
│
├── Adaboost_Classifier_Project.ipynb   # Main Jupyter Notebook
├── Adult_Dataset.csv                   # Dataset
└── README.md                           # Project Documentation
```
## How to Run

1. Clone the repository
```bash
git clone https://github.com/yourusername/Income-Prediction-AdaBoost-Classifier.git
```

2. Install dependencies
```bash
pip install pandas numpy scikit-learn
```

3. Open Jupyter Notebook
```bash
jupyter notebook Adaboost_Classifier_Project.ipynb
```

## Why AdaBoost?

| | Decision Tree | Random Forest | AdaBoost |
|---|---|---|---|
| Type | Single | Bagging | Boosting  |
| Trees | 1 | Parallel | Sequential |
| Focus | All samples | Random samples | Misclassified  |
| Accuracy | ~85% | ~86% | **86.40%** |

## Conclusion
The AdaBoost Classifier successfully predicted individual income categories
with an accuracy of **86.40%** after hyperparameter tuning — an improvement
from the **84.87%** baseline.

Unlike Random Forest which builds trees in parallel, AdaBoost builds trees
sequentially — each tree focusing more on the samples misclassified by the
previous one. This sequential boosting approach delivered improved Recall
(0.530 → 0.615) and F1 Score (0.623 → 0.681).

GridSearchCV found the optimal combination of n_estimators=200,
learning_rate=1.0 and base estimator with max_depth=3. The Classification
Report confirmed strong performance with weighted average F1 Score of **0.86**.

This project demonstrates the power of boosting ensemble methods for
real-world income classification tasks involving class imbalance and
mixed data types.

## Author
**Vishal Sukale**

