# makeCleanDataset.py
import os
import json
import pandas as pd

from dataLoader import load_data, clean_ratings


def makeCleanDataset(outFolder="data/cleaned-100k", targetRows=100_000):
    os.makedirs(outFolder, exist_ok=True)

    ratings, movies, movie_titles = load_data()

    # Clean again just to be safe (uses your function)
    ratings = clean_ratings(ratings)

    # Remove duplicates (same user/movie) - keep last one
    ratings = ratings.drop_duplicates(subset=["userId", "movieId"], keep="last")

    # Clamp ratings to expected range
    ratings["rating"] = ratings["rating"].clip(lower=0.5, upper=5.0)

    # If you want exactly 100k rows, randomly sample (NO seed)
    if len(ratings) > targetRows:
        ratings = ratings.sample(n=targetRows).reset_index(drop=True)
    else:
        ratings = ratings.reset_index(drop=True)

    # Save cleaned ratings + movies
    ratingsPath = os.path.join(outFolder, "ratings_clean.csv")
    moviesPath = os.path.join(outFolder, "movies_clean.csv")
    titlesPath = os.path.join(outFolder, "movie_titles.json")

    ratings.to_csv(ratingsPath, index=False)
    movies.to_csv(moviesPath, index=False)

    # Save titles mapping (handy if you want to load titles without pandas)
    with open(titlesPath, "w", encoding="utf-8") as f:
        json.dump(
            {str(mid): title for mid, title in movie_titles.items()},
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("Saved cleaned dataset:")
    print(" -", ratingsPath)
    print(" -", moviesPath)
    print(" -", titlesPath)
    print(
        f"Rows: {len(ratings)}, Users: {ratings['userId'].nunique()}, Movies: {ratings['movieId'].nunique()}"
    )


if __name__ == "__main__":
    makeCleanDataset()
