###############################################################################################
#
#   Case Study    : Sentiment Analysis with Ensemble Methods
#   Description   : Classifies movie reviews as positive or negative and shows how ensemble
#                   methods (Bagging and Boosting) improve over a single Decision Tree.
#   Dataset       : imdb_reviews_5000.csv  (5,000 IMDB reviews, 2,500 positive / 2,500 negative,
#                   sampled from the 50K IMDB movie review dataset)
#   Algorithms    : Decision Tree (baseline) , Bagging , Random Forest , AdaBoost ,
#                   Gradient Boosting
#   Author        : Aditya Namdeo Parit
#   Date          : 28/11/26
#
###############################################################################################

import os
import re
import time
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    BaggingClassifier,
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)
from sklearn.metrics import accuracy_score, f1_score, classification_report

Border = "-" * 70

# Default English stop words also contain "not", "no", "never" ... but these words flip the
# meaning of a review ("not good"), so they are kept as features.
NEGATION_WORDS = {"not", "no", "nor", "never", "nothing", "none", "cannot"}
STOP_WORDS = list(ENGLISH_STOP_WORDS - NEGATION_WORDS)
OUTPUT_FOLDER = "Output"


######################## Step 1 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : LoadData
# Description   : Loads review dataset from csv file
# Input         : Name of csv file
# Output        : Data Frame
#----------------------------------------------------------------------------------------------
def LoadData(FileName):
    df = pd.read_csv(FileName)

    print(Border)
    print("Step 1 : Dataset Loaded Successfully")
    print("Shape of dataset : ", df.shape)
    print(df["sentiment"].value_counts())

    return df


######################## Step 2 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : CleanText
# Description   : Cleans one review - removes HTML tags (<br />), numbers, punctuation and
#                 converts the text into lowercase
# Input         : Review text
# Output        : Cleaned text
#----------------------------------------------------------------------------------------------
def CleanText(Text):
    Text = re.sub(r"<.*?>", " ", Text)          # remove html tags
    Text = re.sub(r"[^a-zA-Z]", " ", Text)      # keep only letters
    Text = re.sub(r"\s+", " ", Text)            # remove extra spaces
    return Text.lower().strip()


#----------------------------------------------------------------------------------------------
# Function Name : PreprocessData
# Description   : Cleans every review and converts the label into 1 / 0
# Input         : Data Frame
# Output        : Updated Data Frame
#----------------------------------------------------------------------------------------------
def PreprocessData(df):
    df["clean_review"] = df["review"].apply(CleanText)
    df["label"] = df["sentiment"].map({"positive": 1, "negative": 0})

    print(Border)
    print("Step 2 : Text Cleaning Completed")
    print("Before : ", df["review"].iloc[0][:120])
    print("After  : ", df["clean_review"].iloc[0][:120])

    return df


######################## Step 3 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : VectorizeText
# Description   : Splits data and converts text into numbers using TF-IDF.
#                 TF-IDF gives high weight to words which are important in one review but
#                 not common in every review. Stop words (the, is, and ...) are removed but
#                 negation words are kept, and word pairs (bigrams like "not good") are used.
# Input         : Data Frame
# Output        : Vectorizer , X_train , X_test , Y_train , Y_test
#----------------------------------------------------------------------------------------------
def VectorizeText(df):
    X_train_text, X_test_text, Y_train, Y_test = train_test_split(
        df["clean_review"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    Vectorizer = TfidfVectorizer(stop_words=STOP_WORDS, max_features=5000, ngram_range=(1, 2), min_df=3)

    # fit only on training data, so that test data stays unseen
    X_train = Vectorizer.fit_transform(X_train_text)
    X_test = Vectorizer.transform(X_test_text)

    print(Border)
    print("Step 3 : TF-IDF Vectorization Completed")
    print("Training matrix : ", X_train.shape, "  Testing matrix : ", X_test.shape)

    return Vectorizer, X_train, X_test, Y_train, Y_test


######################## Step 4 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : BuildModels
# Description   : Creates a single Decision Tree (baseline) and four ensemble models
#                 Bagging  : many trees trained on random samples, final answer by voting
#                 Boosting : trees trained one after another, each fixing previous mistakes
# Input         : None
# Output        : Dictionary of models
#----------------------------------------------------------------------------------------------
def BuildModels():
    return {
        "Decision Tree (baseline)": DecisionTreeClassifier(max_depth=30, random_state=42),
        "Bagging (Decision Trees)": BaggingClassifier(DecisionTreeClassifier(max_depth=30),
                                                      n_estimators=50, random_state=42, n_jobs=-1),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(n_estimators=300, learning_rate=0.5, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.2,
                                                        max_depth=3, random_state=42),
    }


######################## Step 5 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : TrainAndEvaluate
# Description   : Trains every model, measures accuracy, F1 score and training time
# Input         : Models , training and testing data
# Output        : Result table , trained models
#----------------------------------------------------------------------------------------------
def TrainAndEvaluate(Models, X_train, X_test, Y_train, Y_test):
    print(Border)
    print("Step 4 and 5 : Training and Evaluating models")

    Results = []
    for Name, Model in Models.items():
        Start = time.time()
        Model.fit(X_train, Y_train)
        Seconds = time.time() - Start

        Y_Pred = Model.predict(X_test)
        Accuracy = accuracy_score(Y_test, Y_Pred) * 100
        F1 = f1_score(Y_test, Y_Pred) * 100
        Results.append({"Model": Name, "Accuracy": Accuracy, "F1 Score": F1, "Train Time (s)": Seconds})
        print("%-28s Accuracy %.2f %%   F1 %.2f %%   (%.1f s)" % (Name, Accuracy, F1, Seconds))

    Table = pd.DataFrame(Results)
    Baseline = Table.iloc[0]["Accuracy"]
    Table["Improvement over baseline"] = Table["Accuracy"] - Baseline

    print(Border)
    print(Table.to_string(index=False, float_format="%.2f"))

    plt.figure(figsize=(9, 4))
    plt.barh(Table["Model"], Table["Accuracy"])
    plt.axvline(Baseline, color="red", linestyle="--", label="Single Decision Tree")
    plt.xlim(60, 90)
    plt.xlabel("Accuracy (%)")
    plt.title("Ensemble Methods vs Single Decision Tree")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "1_ensemble_comparison.png"))
    plt.close()

    return Table, Models


######################## Step 6 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : PredictReviews
# Description   : Predicts sentiment of new reviews written by user
# Input         : Best model , vectorizer , list of reviews
# Output        : None
#----------------------------------------------------------------------------------------------
def PredictReviews(Model, Vectorizer, Reviews):
    print(Border)
    print("Step 6 : Predicting new reviews")
    Vectors = Vectorizer.transform([CleanText(r) for r in Reviews])
    for Review, Label in zip(Reviews, Model.predict(Vectors)):
        print("%-9s <- %s" % ("Positive" if Label == 1 else "Negative", Review))


#----------------------------------------------------------------------------------------------
# Function Name : main
# Description   : Entry point function
#----------------------------------------------------------------------------------------------
def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    df = LoadData("imdb_reviews_5000.csv")                              # Step 1
    df = PreprocessData(df)                                             # Step 2
    Vectorizer, X_train, X_test, Y_train, Y_test = VectorizeText(df)    # Step 3
    Models = BuildModels()                                              # Step 4
    Table, Models = TrainAndEvaluate(Models, X_train, X_test, Y_train, Y_test)   # Step 5

    BestName = Table.sort_values("Accuracy", ascending=False).iloc[0]["Model"]
    Best = Models[BestName]
    print("Best Model : ", BestName)
    print(classification_report(Y_test, Best.predict(X_test), target_names=["Negative", "Positive"]))

    PredictReviews(Best, Vectorizer, [                                  # Step 6
        "The story was brilliant and the acting was wonderful, I loved every minute.",
        "A boring, badly written film. Total waste of time and money.",
        "Not good at all, the plot made no sense.",
    ])

    joblib.dump({"model": Best, "vectorizer": Vectorizer}, "MarvellousSentimentEnsemble.pkl")
    print(Border)
    print("Step 7 : Model and vectorizer preserved in MarvellousSentimentEnsemble.pkl")


if __name__ == "__main__":
    main()
