# Machine Learning Case Studies

18 end-to-end machine learning case studies built during the Python Machine Learning programme at Marvellous Infosystems. Each folder is a self-contained case study with its dataset (small public CSVs) and scripts that build the pipeline step by step: data loading → EDA → preprocessing → train/test split → training → evaluation → visualization → prediction.

| Case study | What it covers |
|---|---|
| [`01_ball_classification`](01_ball_classification/) | Decision-tree classifier on a small hand-built dataset (first ML model) |
| [`02_iris_classification`](02_iris_classification/) | Iris species classification — EDA, train/test split, Decision Tree, accuracy, confusion matrix, classification report (built step by step) |
| [`03_decision_tree_and_visualization`](03_decision_tree_and_visualization/) | Decision Tree on Iris with tree visualization, plus Pandas Series/DataFrame and Matplotlib plotting basics |
| [`04_wine_quality_knn`](04_wine_quality_knn/) | K-Nearest Neighbours — a user-defined KNN from scratch and a Wine class predictor with scikit-learn |
| [`05_linear_regression_from_scratch`](05_linear_regression_from_scratch/) | Linear regression implemented from scratch (slope, intercept, predictions and error) |
| [`06_advertising_sales_regression`](06_advertising_sales_regression/) | Simple and multiple linear regression predicting sales from TV / radio / newspaper ad spend |
| [`07_titanic_survival_logistic`](07_titanic_survival_logistic/) | Titanic survival prediction with Logistic Regression and a depth-tuned Decision Tree — loading, preprocessing, split, training, saving and reloading the model |
| [`08_customer_segmentation_kmeans`](08_customer_segmentation_kmeans/) | Mall customer segmentation with K-Means clustering and the elbow method |
| [`09_breast_cancer_ensembles`](09_breast_cancer_ensembles/) | Breast cancer detection comparing Decision Tree, KNN, Logistic Regression and SVM with Bagging, Boosting, Random Forest and hard/soft Voting ensembles |
| [`10_california_housing_ensembles`](10_california_housing_ensembles/) | California housing price regression with Decision Tree, Bagging and Boosting |
| [`11_loan_default_prediction`](11_loan_default_prediction/) | Loan default / repayment prediction with Random Forest and Gradient Boosting, feature engineering (total income, EMI-to-income ratio), ROC-AUC and feature importance |
| [`12_diabetes_detection`](12_diabetes_detection/) | Diabetes detection on the Pima dataset — fixes medically impossible zero values, compares Logistic Regression, KNN, Decision Tree and Random Forest on accuracy and recall |
| [`13_ad_click_prediction`](13_ad_click_prediction/) | Predicts the probability that a user clicks an ad from behaviour data (time on site, internet usage, age, income, time features) — Logistic Regression vs Random Forest with ROC curves |
| [`14_movie_recommendation_engine`](14_movie_recommendation_engine/) | MovieLens recommender: K-Means genre clustering (elbow method) plus item-based collaborative filtering with cosine similarity |
| [`15_sentiment_analysis_ensembles`](15_sentiment_analysis_ensembles/) | IMDB review sentiment with TF-IDF (bigrams, negations kept) — single Decision Tree vs Bagging, Random Forest, AdaBoost and Gradient Boosting (+12 % accuracy) |
| [`16_head_brain_analysis`](16_head_brain_analysis/) | Head size vs brain weight: correlation analysis, linear regression from the least-squares formula, scikit-learn simple and multiple regression |
| [`17_industrial_ml_pipeline`](17_industrial_ml_pipeline/) | MLOps-style pipeline for several projects from one config: data validation, ColumnTransformer preprocessing, cross-validated model selection, logging, versioned model artifacts and a batch-prediction CLI |
| [`18_data_visualization_analytics`](18_data_visualization_analytics/) | Global Superstore EDA: KPIs, statistical tests (correlation, ANOVA), a 6-panel dashboard and an auto-generated HTML report |

## Datasets
All datasets are small public datasets stored next to their scripts (the IMDB file is a balanced 5,000-review sample of the 50K IMDB dataset; the Superstore file is a 1,000-order sample of Global Superstore). Every new script saves its graphs into an `Output/` folder.

## Run any case study
```bash
pip install -r requirements.txt
cd 09_breast_cancer_ensembles
python Ensable_BreastCancer_RandomForest.py
```
Scripts with higher numbers / `X` suffixes are the more complete versions of each step.

## Tech stack
Python · Pandas · NumPy · SciPy · scikit-learn · Matplotlib · Seaborn

## Author

**Aditya Namdeo Parit** · B.Tech CSE (Hons. AI & ML), KIT's College of Engineering, Kolhapur  
GitHub: [Adityaparit02](https://github.com/Adityaparit02) · LinkedIn: [aditya-parit-3702a4232](https://www.linkedin.com/in/aditya-parit-3702a4232)
