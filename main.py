from dataLoader import load_data, train_test_split_by_user
import rs1
import rs2
from run_eval import evaluate_rs1, evaluate_rs2


# BOTH are bascially the same functions
# Low might combine into one
def run_rs1(ratings, movie_titles, amount, k):
    print("Preparing RS1 (Item–Item CF)...")

    model = rs1.initRs1(ratings, k=k)

    print("RS1 ready.\n")

    while True:
        u = input("Enter a userId (or q to quit RS1): ")
        if u.lower() == "q":
            break

        try:
            u = int(u)

            recs = rs1.recommendForUser(
                u,
                amount,
                model,
                ratings,
                movie_titles,
            )

            if not recs:
                print("No recommendations found.\n")
                continue

            print(f"\nTop recommendations for user {u} (RS1):")
            for i, (mid, title, score) in enumerate(recs, start=1):
                print(f"{i}. {title} (pred: {score:.2f})")
            print()

        except Exception as e:
            print("Error:", e)


def run_rs2(ratings, movie_titles, amount):
    print("Preparing RS2 (Advanced model)...")
    model = rs2.initRs2(ratings)

    print("RS2 ready.\n")

    while True:
        u = input("Enter a userId (or q to quit RS2): ")
        if u.lower() == "q":
            break

        try:
            u = int(u)

            recs = rs2.recommendForUser(
                u,
                amount,
                model,
                ratings,
                movie_titles,
            )

            if not recs:
                print("No recommendations found.\n")
                continue

            print(f"\nTop recommendations for user {u} (RS2):")
            for i, (mid, title, score) in enumerate(recs, start=1):
                print(f"{i}. {title} (pred: {score:.2f})")
            print()

        except Exception as e:
            print("Error:", e)


if __name__ == "__main__":
    ratings, movies, movie_titles = load_data()

    # number of neighbours and predictions
    k = 20
    amount = 0

    # split ratings into train/test allows evaluate to be run in here ease for debugging
    train_ratings, test_ratings = train_test_split_by_user(ratings, test_size=0.2)

    while True:
        print("\n--- Choose Recommender System ---")
        print("1. RS1 (Item–Item Collaborative Filtering)")
        print("2. RS2 (Advanced Model)")
        print("3. RS1 Test")
        print("4. RS2 Test")
        print("q. Quit Program")
        choice = input("Enter option: ")

        while amount <= 0:
            print("\nHow many recommended do you want?")
            amount = abs(int(input("Enter amount: ")))
            if amount <= 0:
                print("Must be an integer and greater than 0")

        if choice == "1":
            run_rs1(ratings, movie_titles, amount, k)

        elif choice == "2":
            run_rs2(ratings, movie_titles, amount)

        elif choice == "3":
            print(evaluate_rs1(train_ratings, test_ratings, k))

        elif choice == "4":
            print(evaluate_rs2(train_ratings, test_ratings))

        elif choice.lower() == "q":
            print("Goodbye!")
            break

        else:
            print("Invalid selection.\n")
