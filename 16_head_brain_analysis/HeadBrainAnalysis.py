###############################################################################################
#
#   Case Study    : Head Brain Analysis
#   Description   : Studies the relationship between head size and brain weight of 237 adults.
#                   1) Correlation analysis
#                   2) Simple Linear Regression implemented manually (least squares formula)
#                   3) Same model with scikit-learn, compared with the manual result
#                   4) Multiple Linear Regression using Gender and Age Range as well
#   Dataset       : headbrain.csv  (Gender, Age Range, Head Size(cm^3), Brain Weight(grams))
#   Author        : Aditya Namdeo Parit
#   Date          : 28/11/26
#
###############################################################################################

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

Border = "-" * 70
OUTPUT_FOLDER = "Output"


######################## Step 1 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : LoadData
# Description   : Loads head brain dataset from csv file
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
# Function Name : CorrelationAnalysis
# Description   : Prints statistics and the correlation matrix, saves heatmap
#                 Gender     : 1 = Male , 2 = Female
#                 Age Range  : 1 = 20-46 years , 2 = 46+ years
# Input         : Data Frame
# Output        : None
#----------------------------------------------------------------------------------------------
def CorrelationAnalysis(df):
    print(Border)
    print("Step 2 : Statistical and Correlation Analysis")
    print(df.describe().T[["mean", "std", "min", "max"]])

    Corr = df.corr()
    print("Correlation of every column with Brain Weight :")
    print(Corr["Brain Weight(grams)"].sort_values(ascending=False))

    plt.figure(figsize=(6, 5))
    sns.heatmap(Corr, annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "1_correlation_heatmap.png"))
    plt.close()

    print("Average brain weight by gender (1 = Male, 2 = Female) :")
    print(df.groupby("Gender")["Brain Weight(grams)"].mean())


######################## Step 3 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : ManualLinearRegression
# Description   : Calculates slope (m) and intercept (c) of the best fit line Y = mX + c
#                 using the least squares formulas:
#                 m = sum((X - mean_X) * (Y - mean_Y)) / sum((X - mean_X)^2)
#                 c = mean_Y - m * mean_X
#                 and R square = 1 - (sum of squared errors / total sum of squares)
# Input         : X values , Y values
# Output        : slope , intercept
#----------------------------------------------------------------------------------------------
def ManualLinearRegression(X, Y):
    MeanX, MeanY = np.mean(X), np.mean(Y)

    Numerator = np.sum((X - MeanX) * (Y - MeanY))
    Denominator = np.sum((X - MeanX) ** 2)

    m = Numerator / Denominator
    c = MeanY - m * MeanX

    Y_Pred = m * X + c
    R2 = 1 - np.sum((Y - Y_Pred) ** 2) / np.sum((Y - MeanY) ** 2)

    print(Border)
    print("Step 3 : Manual Simple Linear Regression")
    print("Slope (m)     : %.4f" % m)
    print("Intercept (c) : %.4f" % c)
    print("Equation      : Brain Weight = %.4f * Head Size + %.4f" % (m, c))
    print("R square      : %.4f" % R2)

    plt.figure(figsize=(7, 5))
    plt.scatter(X, Y, alpha=0.6, label="Actual data")
    Line = np.linspace(X.min(), X.max(), 100)
    plt.plot(Line, m * Line + c, color="red", label="Regression line")
    plt.xlabel("Head Size (cm^3)")
    plt.ylabel("Brain Weight (grams)")
    plt.title("Head Size vs Brain Weight")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "2_regression_line.png"))
    plt.close()

    return m, c


######################## Step 4 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : SklearnRegression
# Description   : Trains simple and multiple linear regression with scikit-learn on 80 %
#                 data and tests on the remaining 20 %
# Input         : Data Frame , manual slope and intercept
# Output        : Trained multiple regression model
#----------------------------------------------------------------------------------------------
def SklearnRegression(df, ManualSlope, ManualIntercept):
    Target = "Brain Weight(grams)"
    Train, Test = train_test_split(df, test_size=0.2, random_state=42)

    print(Border)
    print("Step 4 : Regression using scikit-learn")

    # Simple regression - only head size
    Simple = LinearRegression().fit(Train[["Head Size(cm^3)"]], Train[Target])
    Pred = Simple.predict(Test[["Head Size(cm^3)"]])
    print("Simple   : slope %.4f  intercept %.4f  | test R2 %.4f  RMSE %.2f g"
          % (Simple.coef_[0], Simple.intercept_, r2_score(Test[Target], Pred),
             np.sqrt(mean_squared_error(Test[Target], Pred))))

    # Multiple regression - head size, gender and age range
    Features = ["Head Size(cm^3)", "Gender", "Age Range"]
    Multiple = LinearRegression().fit(Train[Features], Train[Target])
    Pred = Multiple.predict(Test[Features])
    print("Multiple : test R2 %.4f  RMSE %.2f g"
          % (r2_score(Test[Target], Pred), np.sqrt(mean_squared_error(Test[Target], Pred))))
    for Name, Coef in zip(Features, Multiple.coef_):
        print("   coefficient of %-16s : %.4f" % (Name, Coef))

    # Note : the manual line used all 237 rows while scikit-learn used 80 % for training,
    # so the slopes are close but not exactly the same.
    print("Manual slope on full data : %.4f" % ManualSlope)

    plt.figure(figsize=(6, 5))
    plt.scatter(Test[Target], Pred, alpha=0.7)
    Limits = [Test[Target].min(), Test[Target].max()]
    plt.plot(Limits, Limits, color="red")
    plt.xlabel("Actual Brain Weight")
    plt.ylabel("Predicted Brain Weight")
    plt.title("Multiple Regression - Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "3_actual_vs_predicted.png"))
    plt.close()

    return Multiple


######################## Step 5 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : PredictBrainWeight
# Description   : Predicts brain weight of a new person
# Input         : Model , head size , gender , age range
# Output        : None
#----------------------------------------------------------------------------------------------
def PredictBrainWeight(Model, HeadSize, Gender, AgeRange):
    Sample = pd.DataFrame([[HeadSize, Gender, AgeRange]],
                          columns=["Head Size(cm^3)", "Gender", "Age Range"])
    Result = Model.predict(Sample)[0]

    print(Border)
    print("Step 5 : Prediction")
    print("Head size %d cm^3, Gender %d, Age range %d  ->  predicted brain weight %.1f grams"
          % (HeadSize, Gender, AgeRange, Result))


#----------------------------------------------------------------------------------------------
# Function Name : main
# Description   : Entry point function
#----------------------------------------------------------------------------------------------
def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    df = LoadData("headbrain.csv")                                      # Step 1
    CorrelationAnalysis(df)                                             # Step 2
    m, c = ManualLinearRegression(df["Head Size(cm^3)"].values,
                                  df["Brain Weight(grams)"].values)     # Step 3
    Model = SklearnRegression(df, m, c)                                 # Step 4
    PredictBrainWeight(Model, 4000, 1, 1)                               # Step 5


if __name__ == "__main__":
    main()
