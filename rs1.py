import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# Mean-centering item-based CF
# In the lecture notes.
def meanCentering(ratingsDf):
    userItemMatrix = ratingsDf.pivot(index="userId", columns="movieId", values="rating")
    userMeans = userItemMatrix.mean(axis=1)
    userItemCentered = userItemMatrix.sub(userMeans, axis=0).fillna(0.0)
    return userItemMatrix, userItemCentered, userMeans


def itemItemCosine(userItemCentered):
    # items x users
    itemMatrix = userItemCentered.T.to_numpy(dtype=np.float64)

    # cosine sim
    norms = np.linalg.norm(itemMatrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    itemMatrixNorm = itemMatrix / norms

    similarityMatrix = itemMatrixNorm @ itemMatrixNorm.T  # items x items

    movieIds = userItemCentered.columns
    return pd.DataFrame(similarityMatrix, index=movieIds, columns=movieIds)


def initRs1(trainRatings, k=20):
    userItem, userItemCentered, userMeans = meanCentering(trainRatings)
    itemSimilarity = itemItemCosine(userItemCentered)

    return {
        "k": k,
        "userItem": userItem,
        "userItemCentered": userItemCentered,
        "userMeans": userMeans,
        "itemSimilarity": itemSimilarity,
        "globalMean": float(userMeans.mean()),
    }


def predictRating(userId, movieId, model, clampMin=0.5, clampMax=5.0):
    userId = int(userId)
    movieId = int(movieId)

    userItem = model["userItem"]
    userItemCentered = model["userItemCentered"]
    userMeans = model["userMeans"]
    itemSimilarity = model["itemSimilarity"]
    k = model["k"]

    # Check user and item exist in the training model
    if userId not in userItem.index:
        return max(clampMin, min(clampMax, float(model["globalMean"])))
    if movieId not in userItem.columns:
        return max(clampMin, min(clampMax, float(model["globalMean"])))
    if movieId not in itemSimilarity.index:
        return max(clampMin, min(clampMax, float(model["globalMean"])))

    # User bias (their average rating)
    userMean = userMeans.get(userId)
    if pd.isna(userMean):
        pred = float(model["globalMean"])
        return max(clampMin, min(clampMax, pred))

    # Which items this user has actually rated
    userRatingsRow = userItem.loc[userId]
    ratedMask = ~userRatingsRow.isna()
    if not ratedMask.any():
        pred = float(model["globalMean"])
        return max(clampMin, min(clampMax, pred))

    ratedMovies = userRatingsRow.index[ratedMask]

    # Use centred ratings only for deviations
    userCenteredRow = userItemCentered.loc[userId]

    # Similarities between target item and items the user has rated
    similarities = itemSimilarity.loc[movieId, ratedMovies]

    # Take top-k neighbours by absolute similarity
    absSimilarities = similarities.abs()
    nonZeroMask = absSimilarities > 0
    if not nonZeroMask.any():
        pred = float(model["globalMean"])
        return max(clampMin, min(clampMax, pred))

    similarities = similarities[nonZeroMask]
    neighbourRatings = userCenteredRow.loc[similarities.index]

    # Limit to k neighbours
    if len(similarities) > k:
        sortedSimilarities = similarities.abs().sort_values(ascending=False)
        topKItems = sortedSimilarities.index[:k]
        similarities = similarities.loc[topKItems]
        neighbourRatings = neighbourRatings.loc[topKItems]

    numerator = float((similarities * neighbourRatings).sum())
    denominator = float(similarities.abs().sum())

    if denominator == 0:
        pred = float(model["globalMean"])
        return max(clampMin, min(clampMax, pred))

    predictedDeviation = numerator / denominator
    predictedRating = float(userMean + predictedDeviation)

    # Clamp to rating range of 0.5 and 5 which is max and min vlaues (I think)
    predictedRating = max(clampMin, min(clampMax, predictedRating))
    return predictedRating


def recommendForUser(userId, n, model, trainRatings, movieTitles):
    userId = int(userId)

    userItem = model["userItem"]

    if userId not in userItem.index:
        print(f"User {userId} not found in training data.")
        return []

    # Items the user has already rated we dont care for this.
    userRatings = trainRatings[trainRatings["userId"] == userId]
    alreadyRatedMovies = set(userRatings["movieId"].astype(int))

    predictions = []

    for movieId in userItem.columns:
        if movieId in alreadyRatedMovies:
            continue

        predictedRating = predictRating(
            userId,
            movieId,
            model,
            defaultRating=model["globalMean"],
        )

        predictions.append((movieId, predictedRating))

    # Sort by predicted rating descending
    # We want highest first.
    predictions.sort(key=lambda item: item[1], reverse=True)

    results = []
    # get the top predicted movies from the sorted movies
    for movieId, score in predictions[:n]:
        title = movieTitles.get(movieId, f"Movie {movieId}")
        results.append((movieId, title, score))

    return results
