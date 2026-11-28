import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix


######################## Step1 ###################################################
#---------------------------------------------------------------------------------
# Function Name : LoadData
# Description   : Load Data from csv
# input         : Name of csv file
# Output        : Data Frame
# Author        : Aditya Namdeo Parit
# Date          : 16/08/26
#---------------------------------------------------------------------------------
def LoadData(filename):
    df = pd.read_csv(filename)

    print("Dataset Loaded Successfully")
    print(df.head())

    return df


######################## Step2 ###################################################
#---------------------------------------------------------------------------------
# Function Name : PreprocessData
# Description   : It performs Exploratory Data Analysis (EDA)
# input         : Data Frame
# Output        : Updated Data Frame
# Author        : Aditya Namdeo Parit
# Date          : 16/08/26
#---------------------------------------------------------------------------------
def PreprocessData(df):
    df = df.drop(['Passengerid','zero','name'] , errors = "ignore")

    #Handle Missing Values
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    #convert categorical to numeric
    df = pd.get_dummies(
        df,
        columns=["Embarked"],
        drop_first=True,
        dtype=int
    )
    print(df.head())

    print("Data Preprocessing Completed")
    return df



######################## Step3 ###################################################
#---------------------------------------------------------------------------------
# Function Name : SplitData
# Description   : It performs Splitting Activity
# input         : Data Frame
# Output        : 4 Subsets for training and testing
# Author        : Aditya Namdeo Parit
# Date          : 16/08/26
#---------------------------------------------------------------------------------
def SplitData(df):
    X = df.drop("Survived" , axis = 1)
    Y = df["Survived"]

    X_train , X_test , Y_train , Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

    print("Dataset Splitting Completed Successfuly")

    return X_train , X_test , Y_train , Y_test


######################## Step4 ###################################################
#---------------------------------------------------------------------------------
# Function Name : TrainModel
# Description   : It performs Model Training
# input         : Training Features and labels
# Output        : Trained Model
# Author        : Aditya Namdeo Parit
# Date          : 16/08/26
#---------------------------------------------------------------------------------
def TrainModel(X_train ,Y_train ):
    model = LogisticRegression(max_iter=1000)
    model = model.fit(X_train,Y_train)

    print("Model Trained Successfully")

    return model


######################## Step5 ###################################################
#---------------------------------------------------------------------------------
# Function Name : EvaluateModel
# Description   : It performs Model Testing
# input         : Model , Testing Data(features , labels)
# Output        : None
# Author        : Aditya Namdeo Parit
# Date          : 16/08/26
#---------------------------------------------------------------------------------
def EvaluateModel(model, X_test,Y_test):

    Y_Pred = model.predict(X_test)

    accuracy = accuracy_score(Y_test,Y_Pred)

    print("Accuracy is : ", accuracy*100)
    print(confusion_matrix(Y_test,Y_Pred))



######################## Step6 ###################################################
#---------------------------------------------------------------------------------
# Function Name : PreserveModel
# Description   : It performs Model Preservation into .pkl file
# input         : Model 
# Output        : None
# Author        : Aditya Namdeo Parit
# Date          : 16/08/26
#---------------------------------------------------------------------------------
def PreserveModel(Model,FileName):
    joblib.dump(Model,FileName)

    print("Model Preserved With Name : ",FileName)

    
#---------------------------------------------------------------------------------
# Function Name : Main
# Description   : Entry Point Function
# input         : None
# Output        : None
# Author        : Aditya Namdeo Parit
# Date          : 16/08/26
#---------------------------------------------------------------------------------
def main():
    #Step 1
    df = LoadData("MarvellousTitanicDataset.csv")

    #Step2
    df = PreprocessData(df)

    #Step3
    X_train , X_test , Y_train , Y_test = SplitData(df)

    #Step4
    model = TrainModel(X_train,Y_train)

    #Step5
    EvaluateModel(model,X_test,Y_test)

    #Step6
    PreserveModel(model,"MarvellousTitanic.pkl")

if __name__ == "__main__":
    main()