import pandas as pd
import numpy as np
import os

# Paths live here so everything else can just import load_data()
FOLDER = "cleaned-100k"


def clean_ratings(ratings):
    ratings = ratings[["userId", "movieId", "rating"]].copy()
    ratings["userId"] = ratings["userId"].astype(int)
    ratings["movieId"] = ratings["movieId"].astype(int)
    ratings["rating"] = ratings["rating"].astype(float)
    return ratings


def load_data():
    ratings_path = os.path.join(FOLDER, "ratings.csv")
    movie_path = os.path.join(FOLDER, "movies.csv")

    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movie_path)
    ratings = clean_ratings(ratings)

    # Precompute titles once so we reuse them everywhere
    movie_titles = movies.set_index("movieId")["title"]

    return ratings, movies, movie_titles


def train_test_split_by_user(ratings, test_size=0.2):
    test_indices = []

    # Group by user and sample ratings for the test set per user
    for user_id, user_ratings in ratings.groupby("userId"):
        num_ratings = len(user_ratings)

        # If user has only one rating, keep it in training
        if num_ratings <= 1:
            continue

        # Number of test ratings for this user
        num_test = max(1, int(num_ratings * test_size))

        sampled = user_ratings.sample(n=num_test)
        test_indices.extend(sampled.index.tolist())

    test_ratings = ratings.loc[test_indices]
    train_ratings = ratings.drop(test_indices)

    return train_ratings, test_ratings
