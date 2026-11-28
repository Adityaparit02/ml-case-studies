import pandas as pd
import matplotlib.pyplot as plt


from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix
from sklearn.preprocessing import StandardScaler


def MarvellousClassifier(DataPath):
    border = "-"*30

####################################################################################################################
    #Step 1 : Load The Dataset from CSV File
####################################################################################################################

    print(border)
    print("Step 1 : Load The Dataset from CSV File")
    print(border)

    df = pd.read_csv(DataPath)

    print(border)
    print("some Entries from dataset : ")
    print(df.head())
    print(border)


####################################################################################################################
    #Step 2 : Clean The Dataset 
####################################################################################################################
 
    print(border)
    print("Step 2 : Clean The Dataset ")
    print(border)

    ########## delete empty values
    df.dropna(inplace=True)

    ########## display stats
    print("Shape of Dataset : ",df.shape)
    print("Total Records : ",df.shape[0])
    print("Total Columns : ",df.shape[1])
    print(border)



####################################################################################################################
    #Step 3 : Seperate Independant and Dependant Variables  
####################################################################################################################

    print(border)
    print("Step 3 : Seperate Independant and Dependant Variables ")
    print(border)

    X = df.drop(columns=['Class'])                      #leaving class everything else considered as X 
    Y = df['Class']

    print("Shape of X : ",X.shape)
    print("Shape of Y : ",Y.shape)
    print(border)

    print("Input Columns : ",X.columns.to_list())
    print("Output Columns : Class")
    print(border)



####################################################################################################################
    #Step 4 : Split Dataset for Training and Testing  
####################################################################################################################

    print(border)
    print("Step 4 : Split Dataset for Training and Testing  ")
    print(border)

    X_train, X_test, y_train, y_test = train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)

    print(border)
    print("Details of Training and Testing Data : ")
    print(border)

    print("Shape of X_Train : ", X_train.shape)
    print("Shape of X_Test : ", X_test.shape)
    print("Shape of Y_Train : ", y_train.shape)
    print("Shape of Y_Test : ", y_test.shape)
    print(border)


####################################################################################################################
    #Step 5 : Feature Scaling  
####################################################################################################################

    print(border)
    print("Step 5 : Feature Scaling ")
    print(border)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.fit_transform(X_test)

    print("Feature Scaling Done ")
    print(border)


def main():
    



    MarvellousClassifier("WinePredictor.csv")


if __name__ == "__main__":
    main()