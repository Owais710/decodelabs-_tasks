import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

DATA_PATH = "Social_Network_Ads.csv"
FEATURES = ["Age", "EstimatedSalary"]
TARGET = "Purchased"
TEST_SIZE = 0.2
RANDOM_STATE = 42
K = 5


# ---------------------------------------------------------------------------
# INPUT
# ---------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    """Load and briefly inspect the dataset."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows, {df.shape[1]} columns.")
    print("\nClass balance (Purchased):")
    print(df[TARGET].value_counts(normalize=True).round(3))
    return df


def prepare_features(df: pd.DataFrame):
    """Select the model's inputs (X) and target (y)."""
    X = df[FEATURES].values
    y = df[TARGET].values
    return X, y


# ---------------------------------------------------------------------------
# PROCESS
# ---------------------------------------------------------------------------
def split_and_scale(X, y):
    """Shuffle-split into train/test, then scale features."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,        # keep the same class ratio in both splits
    )

    # Age (~18-60) and EstimatedSalary (~15,000-150,000) live on wildly
    # different scales. KNN measures distance between points, so without
    # scaling, salary alone would dominate every distance calculation.
    # Fit the scaler on the TRAINING data only, then apply it to both sets
    # (fitting on test data would leak test information into training).
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test


def train_model(X_train, y_train, k: int = K) -> KNeighborsClassifier:
    """Instantiate and fit the KNN classifier."""
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    return model


# ---------------------------------------------------------------------------
# OUTPUT
# ---------------------------------------------------------------------------
def evaluate(model, X_test, y_test):
    """Score the model and print diagnostics beyond raw accuracy."""
    predictions = model.predict(X_test)

    print("\nAccuracy:", round(accuracy_score(y_test, predictions), 3))
    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_test, predictions))
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, target_names=["No", "Yes"]))


def find_best_k(X_train, y_train, X_test, y_test, k_range=range(1, 21)):
    """Bonus: sweep K to find the 'elbow' — the error-minimizing K."""
    print("\nK sweep (accuracy per K):")
    best_k, best_acc = None, 0
    for k in k_range:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        print(f"  k={k:2d}  accuracy={acc:.3f}")
        if acc > best_acc:
            best_k, best_acc = k, acc
    print(f"\nBest K found: {best_k} (accuracy={best_acc:.3f})")
    return best_k


def main():
    df = load_data(DATA_PATH)
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_and_scale(X, y)

    model = train_model(X_train, y_train, k=K)
    print(f"\n=== Results with K={K} ===")
    evaluate(model, X_test, y_test)

    # Bonus: tune K instead of guessing
    find_best_k(X_train, y_train, X_test, y_test)


if __name__ == "__main__":
    main()
