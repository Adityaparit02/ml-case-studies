###############################################################################################
#
#   Case Study    : Loan Default Prediction
#   Description   : Predicts whether a loan application will be repaid (approved) or is at risk
#                   of default, using Random Forest and Gradient Boosting classifiers.
#   Dataset       : loan_train.csv  (Loan Prediction dataset - 614 applications)
#   Target        : Loan_Status  ( Y = repaid / approved , N = default risk )
#   Algorithms    : RandomForestClassifier , GradientBoostingClassifier
#   Author        : Aditya Namdeo Parit
#   Date          : 28/11/26
#
###############################################################################################

import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # save plots to files (works without a display)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

Border = "-" * 70
OUTPUT_FOLDER = "Output"


######################## Step 1 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : LoadData
# Description   : Loads the loan dataset from csv file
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
# Function Name : ExploreData
# Description   : Performs Exploratory Data Analysis (EDA) and saves graphs
# Input         : Data Frame
# Output        : None
#----------------------------------------------------------------------------------------------
def ExploreData(df):
    print(Border)
    print("Step 2 : Exploratory Data Analysis")

    print("Missing values in every column :")
    print(df.isnull().sum())

    print("Loan Status distribution :")
    print(df["Loan_Status"].value_counts())

    # Graph 1 : How many loans were repaid vs default risk
    plt.figure(figsize=(6, 4))
    sns.countplot(x="Loan_Status", data=df)
    plt.title("Loan Status Distribution")
    plt.savefig(os.path.join(OUTPUT_FOLDER, "1_loan_status_distribution.png"))
    plt.close()

    # Graph 2 : Credit history is the strongest signal in this dataset
    plt.figure(figsize=(6, 4))
    sns.countplot(x="Credit_History", hue="Loan_Status", data=df)
    plt.title("Credit History vs Loan Status")
    plt.savefig(os.path.join(OUTPUT_FOLDER, "2_credit_history_vs_status.png"))
    plt.close()


######################## Step 3 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : PreprocessData
# Description   : Handles missing values, creates new features and encodes categorical columns
# Input         : Data Frame
# Output        : Cleaned Data Frame
#----------------------------------------------------------------------------------------------
def PreprocessData(df):
    print(Border)
    print("Step 3 : Data Preprocessing")

    # Loan_ID is only an identifier, it does not help prediction
    df = df.drop(columns=["Loan_ID"])

    # Fill missing categorical values with the most frequent value (mode)
    for Column in ["Gender", "Married", "Dependents", "Self_Employed", "Credit_History", "Loan_Amount_Term"]:
        df[Column] = df[Column].fillna(df[Column].mode()[0])

    # Fill missing loan amount with median (median is safe against outliers)
    df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())

    # Feature Engineering : total household income and EMI-to-income ratio
    df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    df["EMI"] = df["LoanAmount"] / df["Loan_Amount_Term"]
    df["EMI_Income_Ratio"] = df["EMI"] / df["TotalIncome"]

    # '3+' dependents is converted to number 3
    df["Dependents"] = df["Dependents"].replace("3+", "3").astype(int)

    # Convert target column : Y -> 1 (repaid) , N -> 0 (default risk)
    df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})

    # One-hot encoding of categorical columns
    df = pd.get_dummies(
        df,
        columns=["Gender", "Married", "Education", "Self_Employed", "Property_Area"],
        drop_first=True,
        dtype=int
    )

    print("Data Preprocessing Completed. New shape : ", df.shape)
    return df


######################## Step 4 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : SplitData
# Description   : Splits data into training and testing parts (80 : 20)
# Input         : Data Frame
# Output        : X_train , X_test , Y_train , Y_test
#----------------------------------------------------------------------------------------------
def SplitData(df):
    X = df.drop("Loan_Status", axis=1)
    Y = df["Loan_Status"]

    # stratify keeps the same Y/N ratio in train and test data
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42, stratify=Y
    )

    print(Border)
    print("Step 4 : Dataset Splitting Completed")
    print("Training rows : ", len(X_train), " Testing rows : ", len(X_test))

    return X_train, X_test, Y_train, Y_test


######################## Step 5 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : TrainModels
# Description   : Trains Random Forest and Gradient Boosting models
# Input         : Training features and labels
# Output        : Dictionary of trained models
#----------------------------------------------------------------------------------------------
def TrainModels(X_train, Y_train):
    Models = {
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42),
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
# Description   : Tests every model, prints metrics and saves confusion matrices
# Input         : Models , testing features and labels
# Output        : Name of the best model
#----------------------------------------------------------------------------------------------
def EvaluateModels(Models, X_test, Y_test):
    print(Border)
    print("Step 6 : Model Evaluation")

    BestName, BestAccuracy = None, 0

    for Name, Model in Models.items():
        Y_Pred = Model.predict(X_test)
        Y_Prob = Model.predict_proba(X_test)[:, 1]

        Accuracy = accuracy_score(Y_test, Y_Pred)
        AUC = roc_auc_score(Y_test, Y_Prob)

        print(Border)
        print(Name)
        print("Accuracy : %.2f %%" % (Accuracy * 100))
        print("ROC AUC  : %.3f" % AUC)
        print(classification_report(Y_test, Y_Pred, target_names=["Default Risk", "Repaid"]))

        plt.figure(figsize=(5, 4))
        sns.heatmap(confusion_matrix(Y_test, Y_Pred), annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Default Risk", "Repaid"], yticklabels=["Default Risk", "Repaid"])
        plt.title(Name + " - Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_FOLDER, "3_confusion_" + Name.replace(" ", "_").lower() + ".png"))
        plt.close()

        if Accuracy > BestAccuracy:
            BestName, BestAccuracy = Name, Accuracy

    print(Border)
    print("Best Model : ", BestName, " with accuracy %.2f %%" % (BestAccuracy * 100))
    return BestName


######################## Step 7 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : ShowFeatureImportance
# Description   : Saves a bar chart of the most important features of Random Forest
# Input         : Trained Random Forest model , list of feature names
# Output        : None
#----------------------------------------------------------------------------------------------
def ShowFeatureImportance(Model, FeatureNames):
    Importance = pd.Series(Model.feature_importances_, index=FeatureNames).sort_values(ascending=False)

    print(Border)
    print("Step 7 : Top 5 important features")
    print(Importance.head(5))

    plt.figure(figsize=(8, 5))
    Importance.head(10).plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title("Random Forest - Feature Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "4_feature_importance.png"))
    plt.close()


######################## Step 8 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : PreserveModel
# Description   : Saves the best model into a .pkl file for later prediction
# Input         : Model , file name
# Output        : None
#----------------------------------------------------------------------------------------------
def PreserveModel(Model, FileName):
    joblib.dump(Model, FileName)

    print(Border)
    print("Step 8 : Model Preserved With Name : ", FileName)


#----------------------------------------------------------------------------------------------
# Function Name : main
# Description   : Entry point function which runs the complete ML pipeline
#----------------------------------------------------------------------------------------------
def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    df = LoadData("loan_train.csv")                                     # Step 1
    ExploreData(df)                                                     # Step 2
    df = PreprocessData(df)                                             # Step 3
    X_train, X_test, Y_train, Y_test = SplitData(df)                    # Step 4
    Models = TrainModels(X_train, Y_train)                              # Step 5
    BestName = EvaluateModels(Models, X_test, Y_test)                   # Step 6
    ShowFeatureImportance(Models["Random Forest"], X_train.columns)     # Step 7
    PreserveModel(Models[BestName], "MarvellousLoanDefaultModel.pkl")   # Step 8

    print(Border)
    print("Graphs are saved inside the folder : ", OUTPUT_FOLDER)


if __name__ == "__main__":
    main()
