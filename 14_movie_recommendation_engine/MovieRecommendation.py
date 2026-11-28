###############################################################################################
#
#   Case Study    : Movie Recommendation Engine
#   Description   : Recommends movies using two techniques -
#                   1) Clustering        : K-Means groups movies with similar genres
#                   2) Similarity based  : Item-based collaborative filtering using cosine
#                                          similarity between movies' user-rating vectors
#   Dataset       : MovieLens small (movies.csv - 9,742 movies , ratings.csv - 100,836 ratings)
#   Algorithms    : KMeans , Cosine Similarity
#   Author        : Aditya Namdeo Parit
#   Date          : 28/11/26
#
###############################################################################################

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

Border = "-" * 70
OUTPUT_FOLDER = "Output"


######################## Step 1 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : LoadData
# Description   : Loads movies and ratings csv files
# Input         : Names of both csv files
# Output        : Two Data Frames
#----------------------------------------------------------------------------------------------
def LoadData(MoviesFile, RatingsFile):
    Movies = pd.read_csv(MoviesFile)
    Ratings = pd.read_csv(RatingsFile)

    print(Border)
    print("Step 1 : Dataset Loaded Successfully")
    print("Movies  : ", Movies.shape, "   Ratings : ", Ratings.shape)
    print(Movies.head())

    return Movies, Ratings


######################## Step 2 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : ExploreData
# Description   : EDA - rating distribution and most rated movies
# Input         : Movies , Ratings data frames
# Output        : None
#----------------------------------------------------------------------------------------------
def ExploreData(Movies, Ratings):
    print(Border)
    print("Step 2 : Exploratory Data Analysis")
    print("Number of users : ", Ratings["userId"].nunique())
    print("Average rating  : %.2f" % Ratings["rating"].mean())

    MostRated = Ratings.groupby("movieId").size().sort_values(ascending=False).head(5)
    print("Most rated movies :")
    print(Movies.set_index("movieId").loc[MostRated.index, "title"].to_string())

    plt.figure(figsize=(6, 4))
    Ratings["rating"].value_counts().sort_index().plot(kind="bar")
    plt.title("Rating Distribution")
    plt.xlabel("Rating")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "1_rating_distribution.png"))
    plt.close()


######################## Step 3 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : BuildGenreFeatures
# Description   : Converts the "Action|Comedy|Drama" genre text into 0/1 columns
#                 (one column for every genre)
# Input         : Movies data frame
# Output        : Genre feature matrix
#----------------------------------------------------------------------------------------------
def BuildGenreFeatures(Movies):
    Genres = Movies["genres"].str.get_dummies(sep="|")
    Genres = Genres.drop(columns=["(no genres listed)"], errors="ignore")

    print(Border)
    print("Step 3 : Genre feature matrix created : ", Genres.shape)
    return Genres


######################## Step 4 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : ClusterMovies
# Description   : Finds a good number of clusters with the Elbow method and groups the
#                 movies with K-Means
# Input         : Movies data frame , genre matrix
# Output        : Movies data frame with a "Cluster" column
#----------------------------------------------------------------------------------------------
def ClusterMovies(Movies, Genres, K=12):
    print(Border)
    print("Step 4 : K-Means Clustering")

    Inertia = []
    for k in range(2, 21):
        Inertia.append(KMeans(n_clusters=k, random_state=42, n_init=10).fit(Genres).inertia_)

    plt.figure(figsize=(6, 4))
    plt.plot(range(2, 21), Inertia, marker="o")
    plt.title("Elbow Method for choosing K")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Inertia")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "2_elbow_method.png"))
    plt.close()

    Model = KMeans(n_clusters=K, random_state=42, n_init=10)
    Movies["Cluster"] = Model.fit_predict(Genres)

    # Describe every cluster by its 3 most common genres
    for c in range(K):
        Top = Genres[Movies["Cluster"] == c].mean().sort_values(ascending=False).head(3)
        print("Cluster %2d (%4d movies) : %s" % (c, (Movies["Cluster"] == c).sum(), ", ".join(Top.index)))

    return Movies


######################## Step 5 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : BuildSimilarityMatrix
# Description   : Creates a movie x user rating matrix and calculates cosine similarity
#                 between every pair of movies. Only movies with at least 50 ratings are
#                 used so that the similarity is reliable.
# Input         : Movies , Ratings data frames
# Output        : Similarity data frame (movie title x movie title)
#----------------------------------------------------------------------------------------------
def BuildSimilarityMatrix(Movies, Ratings, MinRatings=50):
    Counts = Ratings.groupby("movieId").size()
    Popular = Counts[Counts >= MinRatings].index
    Data = Ratings[Ratings["movieId"].isin(Popular)].merge(Movies[["movieId", "title"]], on="movieId")

    # Rows = movies , Columns = users , missing rating = 0
    Matrix = Data.pivot_table(index="title", columns="userId", values="rating").fillna(0)

    Similarity = pd.DataFrame(cosine_similarity(Matrix), index=Matrix.index, columns=Matrix.index)

    print(Border)
    print("Step 5 : Similarity matrix created for ", len(Matrix), " popular movies")
    return Similarity


######################## Step 6 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : RecommendSimilar
# Description   : Recommends movies which were rated similarly by the same users
# Input         : Similarity matrix , movie title , number of recommendations
# Output        : None
#----------------------------------------------------------------------------------------------
def RecommendSimilar(Similarity, Title, Count=5):
    print(Border)
    print("Because you watched : ", Title)
    if Title not in Similarity.index:
        print("Movie not found or has too few ratings")
        return
    Scores = Similarity[Title].drop(Title).sort_values(ascending=False).head(Count)
    for Name, Score in Scores.items():
        print("   %-55s similarity %.2f" % (Name, Score))


######################## Step 7 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : RecommendFromCluster
# Description   : Recommends the best rated movies from the same genre cluster
# Input         : Movies , Ratings , movie title , number of recommendations
# Output        : None
#----------------------------------------------------------------------------------------------
def RecommendFromCluster(Movies, Ratings, Title, Count=5):
    Row = Movies[Movies["title"] == Title]
    if Row.empty:
        print("Movie not found")
        return
    Cluster = Row["Cluster"].iloc[0]

    Stats = Ratings.groupby("movieId")["rating"].agg(["mean", "count"])
    Same = Movies[(Movies["Cluster"] == Cluster) & (Movies["title"] != Title)].merge(Stats, left_on="movieId", right_index=True)
    Same = Same[Same["count"] >= 30].sort_values("mean", ascending=False).head(Count)

    print(Border)
    print("Same genre group as : ", Title, " (cluster ", Cluster, ")")
    for _, R in Same.iterrows():
        print("   %-55s avg rating %.2f" % (R["title"], R["mean"]))


#----------------------------------------------------------------------------------------------
# Function Name : main
# Description   : Entry point function
#----------------------------------------------------------------------------------------------
def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    Movies, Ratings = LoadData("movies.csv", "ratings.csv")             # Step 1
    ExploreData(Movies, Ratings)                                        # Step 2
    Genres = BuildGenreFeatures(Movies)                                 # Step 3
    Movies = ClusterMovies(Movies, Genres)                              # Step 4
    Similarity = BuildSimilarityMatrix(Movies, Ratings)                 # Step 5

    for Title in ["Toy Story (1995)", "Matrix, The (1999)", "Titanic (1997)"]:
        RecommendSimilar(Similarity, Title)                             # Step 6
        RecommendFromCluster(Movies, Ratings, Title)                    # Step 7


if __name__ == "__main__":
    main()
