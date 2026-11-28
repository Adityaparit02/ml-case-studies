import numpy as np
import pandas as pd
import matplotlib.pyplot as pd


def MarvellousPredictor():
    #################################################
    #                   Load Data                   #
    #################################################

    X = [1,2,3,4,5]
    Y = [3,4,2,4,5]
    print("Values of Independent variables (X)" , X)
    print("Values of Dependent  variables (Y)" , Y)

    #################################################
    #                   Mean of data                   #
    #################################################
    mean_X = np.mean(X)
    mean_Y = np.mean(Y)
    print("Meam_X is : ",mean_X)
    print("Meam_Y is : ",mean_Y)

def main():
    MarvellousPredictor()

if __name__ == "__main__":
    main()