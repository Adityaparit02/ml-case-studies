import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix

###############################################################################################
#   Titanic Survival Predictor using Decision Tree (compared with Logistic Regression)
#   Author : Aditya Namdeo Parit
#   Date   : 28/11/26
###############################################################################################

Border = "-" * 70


######################## Step1 ###################################################
#---------------------------------------------------------------------------------
# Function Name : LoadData
# Description   : Load Data from csv
# input         : Name of csv file
# Output        : Data Frame
#---------------------------------------------------------------------------------
def LoadData(filename):
    df = pd.read_csv(filename)

    print("Dataset Loaded Successfully")
    print(df.head())

    return df


######################## Step2 ###################################################
#---------------------------------------------------------------------------------
# Function Name : PreprocessData
# Description   : Removes columns which do not help prediction and fills missing values
#                 (columns= is used so that pandas removes columns, not rows)
# input         : Data Frame
# Output        : Updated Data Frame
#---------------------------------------------------------------------------------
def PreprocessData(df):
    df = df.drop(columns=['Passengerid','zero'] , errors = "ignore")

    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    df = pd.get_dummies(df, columns=["Embarked"], drop_first=True, dtype=int)

    print("Data Preprocessing Completed")
    return df


######################## Step3 ###################################################
#---------------------------------------------------------------------------------
# Function Name : SplitData
# Description   : It performs Splitting Activity
# input         : Data Frame
# Output        : 4 Subsets for training and testing
#---------------------------------------------------------------------------------
def SplitData(df):
    X = df.drop("Survived" , axis = 1)
    Y = df["Survived"]

    return train_test_split(X,Y,test_size=0.2,random_state=42)


######################## Step4 ###################################################
#---------------------------------------------------------------------------------
# Function Name : TrainAndCompare
# Description   : Trains Decision Tree with different depths and Logistic Regression,
#                 prints accuracy of each. A very deep tree memorises the training data
#                 (overfitting), so depth is limited.
# input         : Training and testing data
# Output        : Best Decision Tree model
#---------------------------------------------------------------------------------
def TrainAndCompare(X_train, X_test, Y_train, Y_test):
    print(Border)
    BestModel, BestAccuracy = None, 0

    for Depth in [2, 3, 4, 5, 6, 8, None]:
        Model = DecisionTreeClassifier(max_depth=Depth, random_state=42).fit(X_train,Y_train)
        TrainAcc = accuracy_score(Y_train, Model.predict(X_train)) * 100
        TestAcc = accuracy_score(Y_test, Model.predict(X_test)) * 100
        print("Decision Tree depth %-4s Train %.2f %%  Test %.2f %%" % (Depth, TrainAcc, TestAcc))
        if TestAcc > BestAccuracy:
            BestModel, BestAccuracy = Model, TestAcc

    Logistic = LogisticRegression(max_iter=1000).fit(X_train,Y_train)
    print(Border)
    print("Logistic Regression       Test %.2f %%" % (accuracy_score(Y_test, Logistic.predict(X_test)) * 100))
    print("Best Decision Tree (depth %s) Test %.2f %%" % (BestModel.max_depth, BestAccuracy))
    print("Confusion Matrix of best Decision Tree :")
    print(confusion_matrix(Y_test, BestModel.predict(X_test)))

    return BestModel


######################## Step5 ###################################################
#---------------------------------------------------------------------------------
# Function Name : VisualizeTree
# Description   : Saves the decision tree diagram as image
# input         : Model , feature names
# Output        : None
#---------------------------------------------------------------------------------
def VisualizeTree(Model, FeatureNames):
    plt.figure(figsize=(22, 10))
    plot_tree(Model, feature_names=list(FeatureNames), class_names=["Died", "Survived"],
              filled=True, max_depth=3, fontsize=9)
    plt.title("Titanic Decision Tree (top 3 levels)")
    plt.savefig("TitanicDecisionTree.png")
    plt.close()
    print(Border)
    print("Tree diagram saved as TitanicDecisionTree.png")


#---------------------------------------------------------------------------------
# Function Name : main
# Description   : Entry Point Function
#---------------------------------------------------------------------------------
def main():
    df = LoadData("MarvellousTitanicDataset.csv")
    df = PreprocessData(df)
    X_train , X_test , Y_train , Y_test = SplitData(df)
    Model = TrainAndCompare(X_train, X_test, Y_train, Y_test)
    VisualizeTree(Model, X_train.columns)


if __name__ == "__main__":
    main()
