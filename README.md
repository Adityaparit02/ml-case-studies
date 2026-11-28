# Machine Learning Case Studies

End-to-end machine learning case studies built during the Python Machine Learning programme at Marvellous Infosystems. Each folder is a self-contained case study with its dataset (small public CSVs) and scripts that build the pipeline step by step: data loading → EDA → preprocessing → train/test split → training → evaluation → visualization → prediction.

| Case study | What it covers |
|---|---|
| [`01_ball_classification`](01_ball_classification/) | Decision-tree classifier on a small hand-built dataset (first ML model) |
| [`02_iris_classification`](02_iris_classification/) | Iris species classification — EDA, train/test split, Decision Tree, accuracy, confusion matrix, classification report (built step by step) |
| [`03_decision_tree_and_visualization`](03_decision_tree_and_visualization/) | Decision Tree on Iris with tree visualization, plus Pandas Series/DataFrame and Matplotlib plotting basics |
| [`04_wine_quality_knn`](04_wine_quality_knn/) | K-Nearest Neighbours — a user-defined KNN from scratch and a Wine class predictor with scikit-learn |
| [`05_linear_regression_from_scratch`](05_linear_regression_from_scratch/) | Linear regression implemented from scratch (slope, intercept, predictions and error) |
| [`06_advertising_sales_regression`](06_advertising_sales_regression/) | Simple and multiple linear regression predicting sales from TV / radio / newspaper ad spend |
| [`07_titanic_survival_logistic`](07_titanic_survival_logistic/) | Titanic survival prediction with Logistic Regression — loading, preprocessing, split, training, saving and reloading the model |
| [`08_customer_segmentation_kmeans`](08_customer_segmentation_kmeans/) | Mall customer segmentation with K-Means clustering and the elbow method |
| [`09_breast_cancer_ensembles`](09_breast_cancer_ensembles/) | Breast cancer detection comparing Decision Tree, KNN and Logistic Regression with Bagging, Boosting, Random Forest and hard/soft Voting ensembles |
| [`10_california_housing_ensembles`](10_california_housing_ensembles/) | California housing price regression with Decision Tree, Bagging and Boosting |

## Run any case study
```bash
pip install -r requirements.txt
cd 09_breast_cancer_ensembles
python Ensable_BreastCancer_RandomForest.py
```
Scripts with higher numbers / `X` suffixes are the more complete versions of each step.

## Tech stack
Python · Pandas · NumPy · scikit-learn · Matplotlib · Seaborn

## Author

**Aditya Namdeo Parit** · B.Tech CSE (Hons. AI & ML), KIT's College of Engineering, Kolhapur  
GitHub: [Adityaparit02](https://github.com/Adityaparit02) · LinkedIn: [aditya-parit-3702a4232](https://www.linkedin.com/in/aditya-parit-3702a4232)
