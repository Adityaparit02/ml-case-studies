import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix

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


#---------------------------------------------------------------------------------
# Function Name : Main
# Description   : Entry Point Function
# input         : None
# Output        : None
# Author        : Aditya Namdeo Parit
# Date          : 16/08/26
#---------------------------------------------------------------------------------
def main():
    LoadData("MarvellousTitanicDataset.csv")

if __name__ == "__main__":
    main()