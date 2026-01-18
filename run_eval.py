import pandas as pd
from dataLoader import load_data, train_test_split_by_user

from rs1 import initRs1, predictRating as predictRatingRs1
from rs2 import initRs2, predictRating as predictRatingRs2


# May play around with different ks but important to keep them consistant with the k in the acutal running.
def evaluate_rs1(train_ratings: pd.DataFrame, test_ratings: pd.DataFrame, k=20):
    # Build model on training data
    model = initRs1(train_ratings, k=k)

    # Metric 2 before one IDK
    userCounts = train_ratings["userId"].value_counts()

    lowThresh = userCounts.quantile(0.25)
    highThresh = userCounts.quantile(0.75)

    lowActivityUsers = set(userCounts[userCounts <= lowThresh].index.astype(int))
    highActivityUsers = set(userCounts[userCounts >= highThresh].index.astype(int))

    lowAbsErr = 0.0
    lowUsed = 0
    highAbsErr = 0.0
    highUsed = 0

    # Init the metrics
    absErr = 0.0
    sqErr = 0.0
    numUsed = 0

    # For what's in test data
    for row in test_ratings.itertuples(index=False):
        userId = int(row.userId)
        movieId = int(row.movieId)
        trueRating = float(row.rating)

        # Predict ratings for each item in test
        pred = predictRatingRs1(userId, movieId, model)

        err = pred - trueRating

        absErr += abs(err)
        sqErr += err * err
        numUsed += 1

        # Fairness tracking
        if userId in lowActivityUsers:
            lowAbsErr += abs(err)
            lowUsed += 1

        if userId in highActivityUsers:
            highAbsErr += abs(err)
            highUsed += 1

    # Another case of cold start.
    if numUsed == 0:
        print("NO PREDICTIONS MADE")
        return {
            "mae": None,
            "rmse": None,
            "n_used": None,
            "n_skipped": None,
            "k": k,
            "maeLowActivity": None,
            "maeHighActivity": None,
            "fairnessGap": None,
        }

    mae = absErr / numUsed
    rmse = (sqErr / numUsed) ** 0.5

    maeLowActivity = (lowAbsErr / lowUsed) if lowUsed > 0 else None
    maeHighActivity = (highAbsErr / highUsed) if highUsed > 0 else None

    fairnessGap = abs(maeLowActivity - maeHighActivity)

    # Return metrics
    metrics = {
        "mae": mae,
        "rmse": rmse,
        "maeLowActivity": maeLowActivity,
        "maeHighActivity": maeHighActivity,
        "fairnessGap": fairnessGap,
    }

    return metrics


# Keep hyperparams consistent with whatever I use
def evaluate_rs2(
    train_ratings,
    test_ratings,
    factors=20,
    epochs=3,
    lr=0.01,
    reg=0.02,
):
    # Build model on training data
    model = initRs2(
        train_ratings,
        factors=factors,
        epochs=epochs,
        lr=lr,
        reg=reg,
    )

    # Count how many ratings each user has in the train set
    userCounts = train_ratings["userId"].value_counts()

    # Bottom 25% users vs top 25% users
    lowThresh = userCounts.quantile(0.25)
    highThresh = userCounts.quantile(0.75)

    lowActivityUsers = set(userCounts[userCounts <= lowThresh].index.astype(int))
    highActivityUsers = set(userCounts[userCounts >= highThresh].index.astype(int))

    lowAbsErr = 0.0
    lowUsed = 0
    highAbsErr = 0.0
    highUsed = 0

    # Init the metrics
    absErr = 0.0
    sqErr = 0.0
    numUsed = 0

    # For what's in test data
    for row in test_ratings.itertuples(index=False):
        userId = int(row.userId)
        movieId = int(row.movieId)
        trueRating = float(row.rating)

        # Predict ratings for each item in test
        pred = predictRatingRs2(userId, movieId, model)

        err = pred - trueRating
        absErr += abs(err)
        sqErr += err * err
        numUsed += 1

        # Update fairness metric
        if userId in lowActivityUsers:
            lowAbsErr += abs(err)
            lowUsed += 1

        if userId in highActivityUsers:
            highAbsErr += abs(err)
            highUsed += 1

    mae = absErr / numUsed
    rmse = (sqErr / numUsed) ** 0.5

    # Finalise fairness numbers
    maeLowActivity = (lowAbsErr / lowUsed) if lowUsed > 0 else None
    maeHighActivity = (highAbsErr / highUsed) if highUsed > 0 else None

    fairnessGap = abs(maeLowActivity - maeHighActivity)

    metrics = {
        "mae": mae,
        "rmse": rmse,
        "factors": factors,
        "epochs": epochs,
        "maeLowActivity": maeLowActivity,
        "maeHighActivity": maeHighActivity,
        "fairnessGap": fairnessGap,
    }

    return metrics


if __name__ == "__main__":
    ratings, movies, movieTitles = load_data()

    trainRatings, testRatings = train_test_split_by_user(ratings, test_size=0.2)
    print("Runing RS1 evaluate")
    print(f"RS1 Metrics: {evaluate_rs1(trainRatings, testRatings, k=20)}")
    print("Running RS2 evaluate")
    print(f"RS2 Metrics: {evaluate_rs2(trainRatings, testRatings)}")
