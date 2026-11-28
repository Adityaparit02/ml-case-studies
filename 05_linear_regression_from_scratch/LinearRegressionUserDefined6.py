import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def MarvellousPredictor():
    #################################################
    #                   Load Data                   #
    #################################################

    X = [1,2,3,4,5]
    Y = [3,4,2,4,5]

    print("Values of Independent variables (X)" , X)
    print("Values of Dependent  variables (Y)" , Y)


    #################################################
    #                   Mean of data                #
    #################################################
    sum_X = 0
    sum_Y = 0

    for i in range (len(X)):
        sum_X = sum_X + X[i]
        sum_Y = sum_Y + Y[i]

    mean_X = sum_X / len(X)
    mean_Y = sum_Y / len(Y)

    print("Meam_X is : ",mean_X)
    print("Meam_Y is : ",mean_Y)


    #################################################
    #               Calculate Slope                 #
    #################################################
    n = len(X)      #5
    numerator = 0
    denominator = 0

    #m = summation[(x-xmean) * (y - ymean)] / summation[(x-xmean)] **2

    #Calculate Slope(m)
    for i in range(n):
        numerator = numerator + ((X[i] - mean_X) * (Y[i] - mean_Y))
        denominator = denominator + ((X[i] - mean_X) **2)

    m = numerator / denominator

    print("Slope is : ",m)


    #################################################
    #         Calculate Y Intercept (C)             #
    #################################################
    #y = m * x + c
    #c = y - m * x
    #c = y_mean - m * x_mean

    c = mean_Y - m * mean_X

    print("Y Intercept that is C : ",c)



    x = np.linspace(1,6,n)
    y = c + m * x

    plt.plot(x,y,color = 'g' , label = "Regression Line")
    plt.scatter(X,Y, color = 'r' , label = "Scatter Plot")

    plt.xlabel("X : Independant Variables")
    plt.ylabel("Y : Dependant Variables")

    plt.legend()
    plt.show()

def main():
    MarvellousPredictor()

if __name__ == "__main__":
    main()