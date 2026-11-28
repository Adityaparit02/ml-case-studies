import math

def MarvellousEucDistance(p1,p2):
    Ans = math.sqrt(((p1['X']) - (p2['X']))**2 + ((p1['Y']) - (p2['Y']))**2)
    return Ans

def MarvellousKNNClassifier(k = 3):

    #Data
    border = "-"*30
    Data = [
        {'Point':'A' , 'X' :1, 'Y' : 2, 'label' :'Red',},
        {'Point':'B' , 'X' :2, 'Y' : 3, 'label' :'Red',},
        {'Point':'C' , 'X' :3, 'Y' : 1, 'label' :'Blue',},
        {'Point':'D' , 'X' :5, 'Y' : 6, 'label' :'Blue',},
        {'Point':'E' , 'X' :6, 'Y' : 6, 'label' :'Blue',},
        {'Point':'F' , 'X' :3, 'Y' : 4, 'label' :'Red',},
        {'Point':'G' , 'X' :3, 'Y' : 2, 'label' :'Red',},
    ]

    print(border)
    print("Marvellous KNN Classifier")
    print(border)

    #printing Data
    for i in Data:
        print(i)

    print(border)


    #Testing Point taken
    new_point = {'X' : 3, 'Y' : 3}


    #Finding distances with all points
    print(border)
    print("Distances of all Points are : ")
    for d in Data :
        d['distance']=(MarvellousEucDistance(d,new_point))

    for d in Data :
        print(d)
    print(border)


    #sort as per distance value
    sorted_data = sorted(Data,key=lambda item : item['distance'])

    print(border)
    print("Sorted Data : ")
    for d in sorted_data:
        print(d)
    print(border)


    #Taking top 3 nearest
    nearest = sorted_data[:k]
    print(border)
    print("Nearest 3 members are : ")
    print(border)
    for d in nearest:
        print(d)


    #For Voting
    votes = {}

    for neighnours in nearest:
        label = neighnours['label']
        votes[label] = votes.get(label,0) + 1

    print(border)
    print("Voting Result is : ")
    print(border)
    for d in votes:
        print("Name: ",d,"Number of Votes : ",votes[d])
    print(border)

    #vote counting and prediction
    iMax = 0 
    Name = ""
    for d in votes:
        if(votes[d] > iMax):
            iMax = votes[d]
            Name = d

    print("Final Prediction is : ",Name)

def main():
    MarvellousKNNClassifier(5)

if __name__ == "__main__":
    main()