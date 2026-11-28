def MarvellousKNNClassifier():
    border = "-"*30
    Data = [
        {'Point':'A' , 'X' :1, 'Y' : 2, 'label' :'Red',},
        {'Point':'B' , 'X' :2, 'Y' : 3, 'label' :'Red',},
        {'Point':'C' , 'X' :3, 'Y' : 1, 'label' :'Blue',},
        {'Point':'D' , 'X' :5, 'Y' : 6, 'label' :'Blue',},
    ]

    print(border)
    print("Marvellous KNN Classifier")
    print(border)

    for i in Data:
        print(i)

    print(border)
    
def main():
    MarvellousKNNClassifier()

if __name__ == "__main__":
    main()