import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

############################################################################
#   Breast Cancer Detection using Support Vector Machine (SVM)
#   Author : Aditya Namdeo Parit
#   Date   : 28/11/26
############################################################################

############################################################################
#Step 1 : Load the Dataset
############################################################################

df = pd.read_csv("breast_cancer.csv")

print("Shape of Dataset : ", df.shape)
print("First Few Records")
print(df.head())


############################################################################
#Step 2 : Seperate Features and Labels
############################################################################

X = df.drop("target",axis=1)
Y = df["target"]

print("X Shape :",X.shape)
print("Y Shape :",Y.shape)


############################################################################
#Step 3 : Split Dataset for Training and Testing
############################################################################

X_train , X_test , Y_train ,Y_test = train_test_split(X,
                                                      Y,
                                                      test_size=0.2,
                                                      random_state=42)


############################################################################
#Step 4 : Scale the Features
#         SVM works on distances, so scaling is compulsory.
#         The scaler learns mean and std from training data only (fit_transform)
#         and applies the same values to test data (transform).
############################################################################

Scalar = StandardScaler()

X_train = Scalar.fit_transform(X_train)
X_test = Scalar.transform(X_test)


############################################################################
#Step 5 : Model Creation
#         kernel = "rbf" lets SVM draw a curved boundary between the classes
#         C      = penalty for wrong classification (higher C = stricter)
############################################################################

Model = SVC(kernel="rbf", C=1.0, gamma="scale")


############################################################################
#Step 6 : Train Model
############################################################################

Model = Model.fit(X_train,Y_train)


############################################################################
#Step 7 : Test the Model
############################################################################

Y_Pred = Model.predict(X_test)


############################################################################
#Step 8 : Evaluate the Model
############################################################################

print("-"*70)
accuracy = accuracy_score(Y_test,Y_Pred)
print("Accuracy of SVM Model is : ",accuracy*100)
print("-"*70)

print("Confusion Matrix : ")
print(confusion_matrix(Y_test,Y_Pred))
print("-"*70)

print("Classification Report : ")
print(classification_report(Y_test,Y_Pred,target_names=["Malignant","Benign"]))
print("-"*70)


############################################################################
#Step 9 : Compare Kernels
############################################################################

print("Comparison of SVM kernels : ")
for Kernel in ["linear", "poly", "rbf"]:
    Temp = SVC(kernel=Kernel).fit(X_train,Y_train)
    print("Kernel %-7s Accuracy : %.2f %%" % (Kernel, accuracy_score(Y_test,Temp.predict(X_test))*100))
print("-"*70)
