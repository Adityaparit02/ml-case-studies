###############################################################################################
#
#   Case Study    : Industrial ML Pipeline Implementation (MLOps-style workflow)
#   Description   : One reusable, production-style pipeline that can train, test, evaluate,
#                   version and serve models for MULTIPLE ML projects from a single config.
#
#                   Workflow for every project:
#                   Load data -> Validate data -> Preprocess (ColumnTransformer) ->
#                   Compare models with 5-fold Cross Validation -> Train best model ->
#                   Test -> Save reports & graphs -> Version the model -> Predict new data
#
#   Projects      : diabetes , loan_default , ad_click   (datasets from case studies 11-13)
#
#   Usage         : python MarvellousMLPipeline.py train   --project diabetes
#                   python MarvellousMLPipeline.py train   --project all
#                   python MarvellousMLPipeline.py predict --project diabetes --input new_patients.csv
#                   python MarvellousMLPipeline.py list
#
#   Author        : Aditya Namdeo Parit
#   Date          : 28/11/26
#
###############################################################################################

import os
import sys
import json
import argparse
import logging
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report

BASE_FOLDER = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_FOLDER = os.path.join(BASE_FOLDER, "artifacts")
LOG_FOLDER = os.path.join(BASE_FOLDER, "logs")


#==============================================================================================
#   PROJECT CONFIGURATION
#   To add a new project, only add a new entry here - no pipeline code changes are needed.
#==============================================================================================
PROJECTS = {
    "diabetes": {
        "data": "../12_diabetes_detection/diabetes.csv",
        "target": "Outcome",
        "drop": [],
        "zero_as_missing": ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"],
        "positive_label": 1,
    },
    "loan_default": {
        "data": "../11_loan_default_prediction/loan_train.csv",
        "target": "Loan_Status",
        "drop": ["Loan_ID"],
        "zero_as_missing": [],
        "positive_label": "Y",
    },
    "ad_click": {
        "data": "../13_ad_click_prediction/advertising.csv",
        "target": "Clicked on Ad",
        "drop": ["Ad Topic Line", "City", "Country", "Timestamp"],
        "zero_as_missing": [],
        "positive_label": 1,
    },
}

# Candidate models - every project tries all of them and keeps the best one
CANDIDATE_MODELS = {
    "LogisticRegression": LogisticRegression(max_iter=2000),
    "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
}


#----------------------------------------------------------------------------------------------
# Function Name : SetupLogger
# Description   : Creates a logger which writes to the console and to a dated log file
#----------------------------------------------------------------------------------------------
def SetupLogger():
    os.makedirs(LOG_FOLDER, exist_ok=True)
    LogFile = os.path.join(LOG_FOLDER, "pipeline_%s.log" % datetime.now().strftime("%Y-%m-%d"))

    Logger = logging.getLogger("MarvellousPipeline")
    Logger.setLevel(logging.INFO)
    if not Logger.handlers:
        Format = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
        for Handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(LogFile)):
            Handler.setFormatter(Format)
            Logger.addHandler(Handler)
    return Logger


Log = SetupLogger()


######################## Stage 1 ##############################################################
#----------------------------------------------------------------------------------------------
# Function Name : LoadData
# Description   : Loads the dataset of a project and removes unused columns
#----------------------------------------------------------------------------------------------
def LoadData(Config):
    Path = os.path.join(BASE_FOLDER, Config["data"])
    df = pd.read_csv(Path)
    df = df.drop(columns=Config["drop"], errors="ignore")

    for Column in Config["zero_as_missing"]:
        df[Column] = df[Column].replace(0, np.nan)

    Log.info("Stage 1 - Data loaded : %s rows x %s columns", df.shape[0], df.shape[1])
    return df


######################## Stage 2 ##############################################################
#----------------------------------------------------------------------------------------------
# Function Name : ValidateData
# Description   : Data quality checks - stops the pipeline early if the data is not usable
#----------------------------------------------------------------------------------------------
def ValidateData(df, Config):
    Target = Config["target"]
    Problems = []

    if Target not in df.columns:
        Problems.append("Target column '%s' not found" % Target)
    elif df[Target].isnull().any():
        Problems.append("Target column contains missing values")
    if len(df) < 100:
        Problems.append("Too few rows (%d)" % len(df))
    if df.duplicated().sum() > 0:
        Log.warning("Stage 2 - %d duplicate rows found, removing them", df.duplicated().sum())

    if Problems:
        for P in Problems:
            Log.error("Stage 2 - Validation failed : %s", P)
        raise ValueError("Data validation failed")

    Missing = df.isnull().sum()
    Log.info("Stage 2 - Validation passed. Columns with missing values : %s",
             dict(Missing[Missing > 0]) or "none")
    return df.drop_duplicates()


######################## Stage 3 ##############################################################
#----------------------------------------------------------------------------------------------
# Function Name : BuildPreprocessor
# Description   : Builds a ColumnTransformer which automatically detects column types
#                 Numeric columns     : median imputation + standard scaling
#                 Categorical columns : most-frequent imputation + one-hot encoding
#                 Because preprocessing is part of the saved pipeline, new data is cleaned
#                 exactly the same way at prediction time (no training/serving mismatch).
#----------------------------------------------------------------------------------------------
def BuildPreprocessor(X):
    NumericColumns = X.select_dtypes(include="number").columns.tolist()
    CategoricalColumns = X.select_dtypes(exclude="number").columns.tolist()

    Numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    Categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore"))])

    Log.info("Stage 3 - Numeric columns : %d , Categorical columns : %d",
             len(NumericColumns), len(CategoricalColumns))

    return ColumnTransformer([("num", Numeric, NumericColumns),
                              ("cat", Categorical, CategoricalColumns)])


######################## Stage 4 ##############################################################
#----------------------------------------------------------------------------------------------
# Function Name : SelectBestModel
# Description   : Compares all candidate models using 5-fold stratified cross validation
#                 on the training data only, and returns the best one
#----------------------------------------------------------------------------------------------
def SelectBestModel(Preprocessor, X_train, Y_train):
    Folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    Scores = {}

    for Name, Model in CANDIDATE_MODELS.items():
        Candidate = Pipeline([("preprocess", Preprocessor), ("model", Model)])
        Result = cross_val_score(Candidate, X_train, Y_train, cv=Folds, scoring="f1")
        Scores[Name] = Result.mean()
        Log.info("Stage 4 - %-18s CV F1 = %.3f (+/- %.3f)", Name, Result.mean(), Result.std())

    BestName = max(Scores, key=Scores.get)
    Log.info("Stage 4 - Selected model : %s", BestName)
    return BestName, Scores


######################## Stage 5 ##############################################################
#----------------------------------------------------------------------------------------------
# Function Name : EvaluateModel
# Description   : Tests the trained pipeline on unseen test data and saves graphs
#----------------------------------------------------------------------------------------------
def EvaluateModel(Pipe, X_test, Y_test, RunFolder, ProjectName):
    Y_Pred = Pipe.predict(X_test)
    Y_Prob = Pipe.predict_proba(X_test)[:, 1]

    Metrics = {
        "accuracy": round(accuracy_score(Y_test, Y_Pred), 4),
        "f1": round(f1_score(Y_test, Y_Pred), 4),
        "roc_auc": round(roc_auc_score(Y_test, Y_Prob), 4),
        "test_rows": int(len(Y_test)),
    }
    Log.info("Stage 5 - Test metrics : %s", Metrics)
    Log.info("Stage 5 - Classification report\n%s", classification_report(Y_test, Y_Pred))

    plt.figure(figsize=(5, 4))
    sns.heatmap(confusion_matrix(Y_test, Y_Pred), annot=True, fmt="d", cmap="Blues")
    plt.title(ProjectName + " - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(RunFolder, "confusion_matrix.png"))
    plt.close()

    return Metrics


######################## Stage 6 ##############################################################
#----------------------------------------------------------------------------------------------
# Function Name : SaveArtifacts
# Description   : Model versioning - every training run gets its own timestamped folder with
#                 the model, metrics and metadata. "latest.txt" points to the newest version.
#----------------------------------------------------------------------------------------------
def SaveArtifacts(Pipe, Metrics, Scores, BestName, Columns, RunFolder, ProjectFolder):
    joblib.dump(Pipe, os.path.join(RunFolder, "model.joblib"))

    Metadata = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "model": BestName,
        "cv_f1_scores": {k: round(v, 4) for k, v in Scores.items()},
        "test_metrics": Metrics,
        "input_columns": Columns,
    }
    with open(os.path.join(RunFolder, "metadata.json"), "w") as File:
        json.dump(Metadata, File, indent=2)

    with open(os.path.join(ProjectFolder, "latest.txt"), "w") as File:
        File.write(os.path.basename(RunFolder))

    Log.info("Stage 6 - Model version saved : %s", RunFolder)


#----------------------------------------------------------------------------------------------
# Function Name : TrainProject
# Description   : Runs all stages for one project
#----------------------------------------------------------------------------------------------
def TrainProject(ProjectName):
    Config = PROJECTS[ProjectName]
    Log.info("=" * 60)
    Log.info("TRAINING PROJECT : %s", ProjectName)

    df = ValidateData(LoadData(Config), Config)

    Y = (df[Config["target"]] == Config["positive_label"]).astype(int)
    X = df.drop(columns=[Config["target"]])

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)

    Preprocessor = BuildPreprocessor(X_train)
    BestName, Scores = SelectBestModel(Preprocessor, X_train, Y_train)

    Pipe = Pipeline([("preprocess", Preprocessor), ("model", CANDIDATE_MODELS[BestName])])
    Pipe.fit(X_train, Y_train)

    ProjectFolder = os.path.join(ARTIFACT_FOLDER, ProjectName)
    RunFolder = os.path.join(ProjectFolder, datetime.now().strftime("v%Y%m%d_%H%M%S"))
    os.makedirs(RunFolder, exist_ok=True)

    Metrics = EvaluateModel(Pipe, X_test, Y_test, RunFolder, ProjectName)
    SaveArtifacts(Pipe, Metrics, Scores, BestName, X.columns.tolist(), RunFolder, ProjectFolder)
    return Metrics


######################## Stage 7 ##############################################################
#----------------------------------------------------------------------------------------------
# Function Name : PredictProject
# Description   : Loads the latest model version of a project and generates predictions for
#                 a csv of new records. Output is written next to the input file.
#----------------------------------------------------------------------------------------------
def PredictProject(ProjectName, InputFile):
    ProjectFolder = os.path.join(ARTIFACT_FOLDER, ProjectName)
    LatestFile = os.path.join(ProjectFolder, "latest.txt")
    if not os.path.exists(LatestFile):
        Log.error("No trained model for '%s'. Run : train --project %s", ProjectName, ProjectName)
        return

    Version = open(LatestFile).read().strip()
    RunFolder = os.path.join(ProjectFolder, Version)
    Pipe = joblib.load(os.path.join(RunFolder, "model.joblib"))
    Metadata = json.load(open(os.path.join(RunFolder, "metadata.json")))

    New = pd.read_csv(InputFile)
    MissingColumns = set(Metadata["input_columns"]) - set(New.columns)
    if MissingColumns:
        Log.error("Input file is missing columns : %s", sorted(MissingColumns))
        return

    Data = New[Metadata["input_columns"]].copy()
    for Column in PROJECTS[ProjectName]["zero_as_missing"]:
        Data[Column] = Data[Column].replace(0, np.nan)

    New["prediction"] = Pipe.predict(Data)
    New["probability"] = Pipe.predict_proba(Data)[:, 1].round(4)

    OutputFile = os.path.splitext(InputFile)[0] + "_predictions.csv"
    New.to_csv(OutputFile, index=False)
    Log.info("Stage 7 - %d predictions written to %s using model %s (%s)",
             len(New), OutputFile, Version, Metadata["model"])


#----------------------------------------------------------------------------------------------
# Function Name : ListModels
# Description   : Shows every saved model version with its test metrics
#----------------------------------------------------------------------------------------------
def ListModels():
    if not os.path.isdir(ARTIFACT_FOLDER):
        print("No models trained yet")
        return
    for Project in sorted(os.listdir(ARTIFACT_FOLDER)):
        Folder = os.path.join(ARTIFACT_FOLDER, Project)
        Latest = open(os.path.join(Folder, "latest.txt")).read().strip()
        print("Project :", Project)
        for Version in sorted(v for v in os.listdir(Folder) if v.startswith("v")):
            Meta = json.load(open(os.path.join(Folder, Version, "metadata.json")))
            Mark = "  <- latest" if Version == Latest else ""
            print("   %s  %-18s %s%s" % (Version, Meta["model"], Meta["test_metrics"], Mark))


#----------------------------------------------------------------------------------------------
# Function Name : main
# Description   : Command line entry point
#----------------------------------------------------------------------------------------------
def main():
    Parser = argparse.ArgumentParser(description="Marvellous Industrial ML Pipeline")
    Parser.add_argument("command", choices=["train", "predict", "list"])
    Parser.add_argument("--project", default="all", help="diabetes | loan_default | ad_click | all")
    Parser.add_argument("--input", help="csv file with new records (for predict)")
    Args = Parser.parse_args()

    if Args.command == "list":
        ListModels()

    elif Args.command == "train":
        Names = list(PROJECTS) if Args.project == "all" else [Args.project]
        Summary = {Name: TrainProject(Name) for Name in Names}
        Log.info("=" * 60)
        for Name, Metrics in Summary.items():
            Log.info("SUMMARY %-13s accuracy %.3f  f1 %.3f  auc %.3f",
                     Name, Metrics["accuracy"], Metrics["f1"], Metrics["roc_auc"])

    elif Args.command == "predict":
        if not Args.input or Args.project == "all":
            Parser.error("predict needs --project <name> and --input <file.csv>")
        PredictProject(Args.project, Args.input)


if __name__ == "__main__":
    main()
