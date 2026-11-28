###############################################################################################
#
#   Case Study    : Ad Click Prediction
#   Description   : Predicts the probability that an internet user will click on an
#                   advertisement, using user-behaviour data and classification techniques.
#   Dataset       : advertising.csv  (1000 users)
#   Target        : Clicked on Ad  ( 1 = clicked , 0 = not clicked )
#   Algorithms    : Logistic Regression , Random Forest
#   Author        : Aditya Namdeo Parit
#   Date          : 28/11/26
#
###############################################################################################

import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, RocCurveDisplay

Border = "-" * 70
OUTPUT_FOLDER = "Output"


######################## Step 1 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : LoadData
# Description   : Loads the advertising dataset from csv file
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
# Description   : EDA - compares behaviour of users who clicked vs did not click
# Input         : Data Frame
# Output        : None
#----------------------------------------------------------------------------------------------
def ExploreData(df):
    print(Border)
    print("Step 2 : Exploratory Data Analysis")
    print("Missing values : ", df.isnull().sum().sum())
    print("Average behaviour grouped by click :")
    print(df.groupby("Clicked on Ad")[["Daily Time Spent on Site", "Age",
                                       "Area Income", "Daily Internet Usage"]].mean())

    sns.pairplot(df[["Daily Time Spent on Site", "Age", "Area Income",
                     "Daily Internet Usage", "Clicked on Ad"]], hue="Clicked on Ad")
    plt.savefig(os.path.join(OUTPUT_FOLDER, "1_pairplot_by_click.png"))
    plt.close()


######################## Step 3 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : PreprocessData
# Description   : Creates time features from Timestamp and removes free-text columns
#                 (Ad Topic Line, City, Country are almost unique for every row, so they
#                 do not help the model and only add noise)
# Input         : Data Frame
# Output        : Feature Data Frame
#----------------------------------------------------------------------------------------------
def PreprocessData(df):
    print(Border)
    print("Step 3 : Data Preprocessing and Feature Engineering")

    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df["Hour"] = df["Timestamp"].dt.hour
    df["DayOfWeek"] = df["Timestamp"].dt.dayofweek
    df["Month"] = df["Timestamp"].dt.month

    df = df.drop(columns=["Ad Topic Line", "City", "Country", "Timestamp"])

    print("Final columns : ", list(df.columns))
    return df


######################## Step 4 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : SplitData
# Description   : Splits data into training and testing parts (75 : 25)
# Input         : Data Frame
# Output        : X_train , X_test , Y_train , Y_test
#----------------------------------------------------------------------------------------------
def SplitData(df):
    X = df.drop("Clicked on Ad", axis=1)
    Y = df["Clicked on Ad"]

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.25, random_state=42, stratify=Y
    )

    print(Border)
    print("Step 4 : Dataset Splitting Completed")
    return X_train, X_test, Y_train, Y_test


######################## Step 5 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : TrainModels
# Description   : Trains Logistic Regression (with scaling) and Random Forest
# Input         : Training features and labels
# Output        : Dictionary of trained models
#----------------------------------------------------------------------------------------------
def TrainModels(X_train, Y_train):
    Models = {
        "Logistic Regression": Pipeline([("scaler", StandardScaler()),
                                         ("model", LogisticRegression(max_iter=1000))]),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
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
# Description   : Prints accuracy, ROC-AUC and report; draws ROC curves of both models
# Input         : Models , testing features and labels
# Output        : Name of the best model
#----------------------------------------------------------------------------------------------
def EvaluateModels(Models, X_test, Y_test):
    print(Border)
    print("Step 6 : Model Evaluation")

    BestName, BestAUC = None, 0
    plt.figure(figsize=(6, 5))

    for Name, Model in Models.items():
        Y_Pred = Model.predict(X_test)
        Y_Prob = Model.predict_proba(X_test)[:, 1]
        AUC = roc_auc_score(Y_test, Y_Prob)

        print(Border)
        print(Name)
        print("Accuracy : %.2f %%" % (accuracy_score(Y_test, Y_Pred) * 100))
        print("ROC AUC  : %.3f" % AUC)
        print("Confusion Matrix :")
        print(confusion_matrix(Y_test, Y_Pred))
        print(classification_report(Y_test, Y_Pred, target_names=["Not Clicked", "Clicked"]))

        RocCurveDisplay.from_predictions(Y_test, Y_Prob, name=Name, ax=plt.gca())

        if AUC > BestAUC:
            BestName, BestAUC = Name, AUC

    plt.title("ROC Curve - Ad Click Prediction")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "2_roc_curve.png"))
    plt.close()

    print("Best Model : ", BestName)
    return BestName


######################## Step 7 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : PredictClickProbability
# Description   : Predicts the click probability for a new user
# Input         : Model , dictionary with user behaviour
# Output        : None
#----------------------------------------------------------------------------------------------
def PredictClickProbability(Model, User):
    Probability = Model.predict_proba(pd.DataFrame([User]))[0][1] * 100

    print(Border)
    print("Step 7 : Click probability for a new user")
    print(User)
    print("Probability of clicking the ad : %.1f %%" % Probability)


#----------------------------------------------------------------------------------------------
# Function Name : main
# Description   : Entry point function which runs the complete ML pipeline
#----------------------------------------------------------------------------------------------
def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    df = LoadData("advertising.csv")                                    # Step 1
    ExploreData(df)                                                     # Step 2
    df = PreprocessData(df)                                             # Step 3
    X_train, X_test, Y_train, Y_test = SplitData(df)                    # Step 4
    Models = TrainModels(X_train, Y_train)                              # Step 5
    BestName = EvaluateModels(Models, X_test, Y_test)                   # Step 6

    # Two sample users : a light internet user and a heavy internet user
    LightUser = {"Daily Time Spent on Site": 45.0, "Age": 42, "Area Income": 38000.0,
                 "Daily Internet Usage": 130.0, "Male": 1, "Hour": 21, "DayOfWeek": 5, "Month": 4}
    HeavyUser = {"Daily Time Spent on Site": 78.0, "Age": 29, "Area Income": 64000.0,
                 "Daily Internet Usage": 230.0, "Male": 0, "Hour": 10, "DayOfWeek": 2, "Month": 4}
    PredictClickProbability(Models[BestName], LightUser)                # Step 7
    PredictClickProbability(Models[BestName], HeavyUser)

    joblib.dump(Models[BestName], "MarvellousAdClickModel.pkl")         # Step 8
    print(Border)
    print("Step 8 : Model Preserved With Name : MarvellousAdClickModel.pkl")


if __name__ == "__main__":
    main()
