import pandas as pd
import numpy as np
import torch


def getImplicitVector(
    userIdx, userRatedMovieTensors, factors, implicitNorm, implicitFactors
):
    ratedIdxTensor = userRatedMovieTensors[userIdx]
    if ratedIdxTensor.numel() == 0:
        return torch.zeros(factors)
    return implicitNorm[userIdx] * implicitFactors[ratedIdxTensor].sum(dim=0)


def initRs2(trainRatings, factors=20, epochs=3, lr=0.01, reg=0.02):
    ratings = trainRatings.copy()

    # Map to IDs
    userIds = ratings["userId"].unique()
    movieIds = ratings["movieId"].unique()

    userToIndex = {}
    for i, uid in enumerate(userIds):
        userToIndex[uid] = i

    movieToIndex = {}
    for i, mid in enumerate(movieIds):
        movieToIndex[mid] = i

    ratings["userIndex"] = ratings["userId"].map(userToIndex).astype(int)
    ratings["movieIndex"] = ratings["movieId"].map(movieToIndex).astype(int)

    numUsers = len(userIds)
    numMovies = len(movieIds)

    # Build implicit feedback sets
    # For each user u and user_items[u] store list of items they rated
    userRatedMovies = [[] for _ in range(numUsers)]
    for u, m in zip(ratings["userIndex"].to_numpy(), ratings["movieIndex"].to_numpy()):
        userRatedMovies[u].append(m)

    # Precompute the normanalisation (1/sqrt(|N(u)))
    implicitNormNp = np.zeros(numUsers, dtype=np.float32)
    for u in range(numUsers):
        count = len(userRatedMovies[u])
        implicitNormNp[u] = (1.0 / np.sqrt(count)) if count > 0 else 0.0

    mu = float(
        ratings["rating"].mean()
    )  # global average rating (Needed for cold start)

    userBias = torch.zeros(numUsers, requires_grad=True)  # User bias
    movieBias = torch.zeros(numMovies, requires_grad=True)  # Item bias

    userFactors = (0.01 * torch.randn(numUsers, factors)).requires_grad_()
    movieFactors = (0.01 * torch.randn(numMovies, factors)).requires_grad_()
    implicitFactors = (0.01 * torch.randn(numMovies, factors)).requires_grad_()

    implicitNorm = torch.tensor(implicitNormNp, dtype=torch.float32)

    optimizer = torch.optim.SGD(
        [userBias, movieBias, userFactors, movieFactors, implicitFactors], lr=lr
    )

    # Convert training set to tensors so I can loop effeciently
    userIndexTensor = torch.tensor(ratings["userIndex"].to_numpy(), dtype=torch.long)
    movieIndexTensor = torch.tensor(ratings["movieIndex"].to_numpy(), dtype=torch.long)
    ratingTensor = torch.tensor(ratings["rating"].to_numpy(), dtype=torch.float32)

    numRatings = len(ratings)

    # Precompute tensors for each user's rated movie indices (huge speedup)
    userRatedMovieTensors = []
    for ratedMovies in userRatedMovies:
        userRatedMovieTensors.append(torch.tensor(ratedMovies, dtype=torch.long))

    for epoch in range(epochs):
        order = torch.randperm(numRatings)  # Random order which is good for SGD

        for t in order:

            userIdx = int(userIndexTensor[t].item())
            movieIdx = int(movieIndexTensor[t].item())
            trueRating = ratingTensor[t]

            optimizer.zero_grad()

            # Build implicit vector for user
            implicitVector = getImplicitVector(
                userIdx, userRatedMovieTensors, factors, implicitNorm, implicitFactors
            )

            # Predict rating with SVD++
            predictedRating = (
                mu
                + userBias[userIdx]
                + movieBias[movieIdx]
                + torch.dot(
                    movieFactors[movieIdx],
                    userFactors[userIdx] + implicitVector,
                )
            )

            error = trueRating - predictedRating

            # squared error
            loss = error * error

            # L2 regularisation on biases and latent factors
            loss += reg * (userBias[userIdx] ** 2)
            loss += reg * (movieBias[movieIdx] ** 2)
            loss += reg * (userFactors[userIdx] ** 2).sum()
            loss += reg * (movieFactors[movieIdx] ** 2).sum()

            # regularise implicit vectors used by this user
            ratedIdxTensor = userRatedMovieTensors[userIdx]
            if ratedIdxTensor.numel() > 0:
                loss += (
                    reg
                    * (implicitFactors[ratedIdxTensor] ** 2).sum()
                    * implicitNorm[userIdx]
                )

            # backprop + update
            loss.backward()
            optimizer.step()

    # return model
    # detach the gradients for the tensors when returning
    return {
        "mu": mu,
        "factors": factors,
        "userBias": userBias.detach(),
        "movieBias": movieBias.detach(),
        "userFactors": userFactors.detach(),
        "movieFactors": movieFactors.detach(),
        "implicitFactors": implicitFactors.detach(),
        "implicitNorm": implicitNorm,
        "userRatedMovies": userRatedMovies,
        "userToIndex": userToIndex,
        "movieToIndex": movieToIndex,
    }


def predictRating(userId, movieId, model, clampMin=0.5, clampMax=5.0):
    # Get user and movie rating
    userId = int(userId)
    movieId = int(movieId)

    mu = model["mu"]
    userBias = model["userBias"]
    movieBias = model["movieBias"]
    userFactors = model["userFactors"]
    movieFactors = model["movieFactors"]
    implicitFactors = model["implicitFactors"]
    implicitNorm = model["implicitNorm"]
    userRatedMovies = model["userRatedMovies"]
    k = model["factors"]
    # Cold start
    # Check user and movie is in data
    if userId not in model["userToIndex"] and movieId not in model["movieToIndex"]:
        return max(clampMin, min(clampMax, mu))

    # New user, known movie
    if userId not in model["userToIndex"] and movieId in model["movieToIndex"]:
        movieIdx = model["movieToIndex"][movieId]
        return max(clampMin, min(clampMax, mu + movieBias[movieIdx].item()))

    # Known user, new movie
    if userId in model["userToIndex"] and movieId not in model["movieToIndex"]:
        userIdx = model["userToIndex"][userId]
        return max(clampMin, min(clampMax, mu + userBias[userIdx].item()))

    # Convert real into internal indices used by model
    userIdx = model["userToIndex"][userId]
    movieIdx = model["movieToIndex"][movieId]
    # Give list of items user has rated
    ratedMovies = userRatedMovies[userIdx]
    if ratedMovies:
        # If user has history then build implict feedback vector
        implicitVector = implicitFactors[ratedMovies].sum(dim=0) * float(
            implicitNorm[userIdx].item()
        )
    else:
        # No history then fall back to global mean
        implicitVector = torch.zeros(k)

    # Compute prediction value
    predictedRating = float(
        mu
        + userBias[userIdx]
        + movieBias[movieIdx]
        + torch.dot(
            movieFactors[movieIdx],
            userFactors[userIdx] + implicitVector,
        )
    )

    # Clamp to allowed range
    return max(clampMin, min(clampMax, predictedRating))


def recommendForUser(userId, n, model, trainRatings, movieTitles):
    userId = int(userId)

    # Check user is in training data
    if userId not in model["userToIndex"]:
        print(f"User {userId} not found in training data.")
        return []

    # Items the user has already rated we dont care for this.
    userRatings = trainRatings[trainRatings["userId"] == userId]
    alreadyRatedMovies = set(userRatings["movieId"].astype(int))

    predictions = []

    # Loop through all movies the model knows about
    for movieId in model["movieToIndex"]:
        if movieId in alreadyRatedMovies:
            continue

        predictedRating = predictRating(userId, movieId, model)
        predictions.append((movieId, predictedRating))

    # Sort by predicted rating descending
    # We want highest first.
    predictions.sort(key=lambda item: item[1], reverse=True)

    # Attach titles and cut to top n
    results = []
    # get the top predicted movies from the sorted movies
    for movieId, score in predictions[:n]:
        title = movieTitles.get(movieId, f"Movie {movieId}")
        results.append((movieId, title, score))

    return results
