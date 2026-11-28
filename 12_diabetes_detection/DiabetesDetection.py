###############################################################################################
#
#   Case Study    : Diabetes Detection System
#   Description   : Predicts whether a patient has diabetes from medical measurements and
#                   compares four classification algorithms.
#   Dataset       : diabetes.csv  (Pima Indians Diabetes dataset - 768 patients)
#   Target        : Outcome  ( 1 = diabetic , 0 = not diabetic )
#   Algorithms    : Logistic Regression , KNN , Decision Tree , Random Forest
#   Author        : Aditya Namdeo Parit
#   Date          : 28/11/26
#
###############################################################################################

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, recall_score

Border = "-" * 70
OUTPUT_FOLDER = "Output"


######################## Step 1 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : LoadData
# Description   : Loads the diabetes dataset from csv file
# Input         : Name of csv file
# Output        : Data Frame
#----------------------------------------------------------------------------------------------
def LoadData(FileName):
    df = pd.read_csv(FileName)

    print(Border)
    print("Step 1 : Dataset Loaded Successfully")
    print("Shape of dataset : ", df.shape)
    print(df.head())

    return df


######################## Step 2 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : CleanData
# Description   : In this dataset a value of 0 for Glucose, BloodPressure, SkinThickness,
#                 Insulin and BMI is medically impossible. It means "value not recorded".
#                 Such zeros are replaced with the median of that column.
# Input         : Data Frame
# Output        : Cleaned Data Frame
#----------------------------------------------------------------------------------------------
def CleanData(df):
    print(Border)
    print("Step 2 : Data Cleaning")

    ZeroColumns = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

    for Column in ZeroColumns:
        Count = (df[Column] == 0).sum()
        df[Column] = df[Column].replace(0, np.nan)
        df[Column] = df[Column].fillna(df[Column].median())
        print(Column, " : replaced ", Count, " zero values with median")

    return df


######################## Step 3 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : ExploreData
# Description   : Performs EDA - class balance, correlation heatmap and glucose distribution
# Input         : Data Frame
# Output        : None
#----------------------------------------------------------------------------------------------
def ExploreData(df):
    print(Border)
    print("Step 3 : Exploratory Data Analysis")
    print(df.describe().T[["mean", "min", "max"]])
    print("Outcome distribution :")
    print(df["Outcome"].value_counts())

    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "1_correlation_heatmap.png"))
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x="Glucose", hue="Outcome", kde=True, bins=30)
    plt.title("Glucose level - Diabetic vs Non Diabetic")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "2_glucose_distribution.png"))
    plt.close()


######################## Step 4 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : SplitData
# Description   : Splits data into training and testing parts (80 : 20)
# Input         : Data Frame
# Output        : X_train , X_test , Y_train , Y_test
#----------------------------------------------------------------------------------------------
def SplitData(df):
    X = df.drop("Outcome", axis=1)
    Y = df["Outcome"]

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42, stratify=Y
    )

    print(Border)
    print("Step 4 : Dataset Splitting Completed")
    return X_train, X_test, Y_train, Y_test


######################## Step 5 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : TrainModels
# Description   : Trains 4 models. Models which depend on distance (LR, KNN) are wrapped in a
#                 Pipeline with StandardScaler so that all features are on the same scale.
# Input         : Training features and labels
# Output        : Dictionary of trained models
#----------------------------------------------------------------------------------------------
def TrainModels(X_train, Y_train):
    Models = {
        "Logistic Regression": Pipeline([("scaler", StandardScaler()),
                                         ("model", LogisticRegression(max_iter=1000))]),
        "KNN": Pipeline([("scaler", StandardScaler()),
                         ("model", KNeighborsClassifier(n_neighbors=11))]),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=7, random_state=42),
    }

    print(Border)
    print("Step 5 : Model Training")
    for Name, Model in Models.items():
        Model.fit(X_train, Y_train)
        print(Name, " trained successfully")

    return Models


######################## Step 6 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : EvaluateModels
# Description   : Compares models. In medical problems recall (catching real diabetics) is
#                 as important as accuracy, so both are reported.
# Input         : Models , testing features and labels
# Output        : Name of the best model
#----------------------------------------------------------------------------------------------
def EvaluateModels(Models, X_test, Y_test):
    print(Border)
    print("Step 6 : Model Evaluation")

    Results = []
    for Name, Model in Models.items():
        Y_Pred = Model.predict(X_test)
        Results.append({
            "Model": Name,
            "Accuracy": accuracy_score(Y_test, Y_Pred) * 100,
            "Recall (Diabetic)": recall_score(Y_test, Y_Pred) * 100,
        })

    ResultTable = pd.DataFrame(Results).sort_values("Accuracy", ascending=False)
    print(ResultTable.to_string(index=False, float_format="%.2f"))

    BestName = ResultTable.iloc[0]["Model"]
    Y_Pred = Models[BestName].predict(X_test)

    print(Border)
    print("Best Model : ", BestName)
    print(classification_report(Y_test, Y_Pred, target_names=["Not Diabetic", "Diabetic"]))

    plt.figure(figsize=(5, 4))
    sns.heatmap(confusion_matrix(Y_test, Y_Pred), annot=True, fmt="d", cmap="Greens",
                xticklabels=["Not Diabetic", "Diabetic"], yticklabels=["Not Diabetic", "Diabetic"])
    plt.title(BestName + " - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "3_confusion_matrix_best_model.png"))
    plt.close()

    plt.figure(figsize=(7, 4))
    ResultTable.plot(x="Model", y=["Accuracy", "Recall (Diabetic)"], kind="bar", ax=plt.gca())
    plt.xticks(rotation=0)
    plt.title("Model Comparison")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "4_model_comparison.png"))
    plt.close()

    return BestName


######################## Step 7 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : PredictNewPatient
# Description   : Uses the trained model to predict diabetes for a new patient record
# Input         : Model , dictionary of patient values
# Output        : None
#----------------------------------------------------------------------------------------------
def PredictNewPatient(Model, Patient):
    Sample = pd.DataFrame([Patient])
    Result = Model.predict(Sample)[0]
    Probability = Model.predict_proba(Sample)[0][1] * 100

    print(Border)
    print("Step 7 : Prediction for new patient")
    print(Patient)
    print("Result : ", "Diabetic" if Result == 1 else "Not Diabetic",
          "(probability of diabetes %.1f %%)" % Probability)


#----------------------------------------------------------------------------------------------
# Function Name : main
# Description   : Entry point function which runs the complete ML pipeline
#----------------------------------------------------------------------------------------------
def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    df = LoadData("diabetes.csv")                                       # Step 1
    df = CleanData(df)                                                  # Step 2
    ExploreData(df)                                                     # Step 3
    X_train, X_test, Y_train, Y_test = SplitData(df)                    # Step 4
    Models = TrainModels(X_train, Y_train)                              # Step 5
    BestName = EvaluateModels(Models, X_test, Y_test)                   # Step 6

    NewPatient = {"Pregnancies": 2, "Glucose": 150, "BloodPressure": 72, "SkinThickness": 30,
                  "Insulin": 120, "BMI": 33.5, "DiabetesPedigreeFunction": 0.6, "Age": 45}
    PredictNewPatient(Models[BestName], NewPatient)                     # Step 7

    joblib.dump(Models[BestName], "MarvellousDiabetesModel.pkl")        # Step 8
    print(Border)
    print("Step 8 : Model Preserved With Name : MarvellousDiabetesModel.pkl")


if __name__ == "__main__":
    main()
