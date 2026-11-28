import numpy as np
from sklearn.neighbors import KNeighborsClassifier

def main():
    #Independant
    X = np.array([
        [1,2],
        [2,3],
        [3,1],
        [5,6]
    ])

    #Dependant
    Y = np.array(["Red","Red","Blue","Blue"])

    new_point = np.array([[3,3]])

    print("Independant Variables are : ")
    print(X)

    print("Dependant variables are : ")
    print(Y)

    print("Testing Point is : ")
    print(new_point)    

if __name__=="__main__":
    main()