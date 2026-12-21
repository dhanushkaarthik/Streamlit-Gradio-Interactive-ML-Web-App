from pathlib import Path
from urllib.request import urlopen

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split


DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
FEATURES = ["pclass", "sex", "age", "fare"]
TARGET = "survived"
MODEL_PATH = Path(__file__).with_name("model.joblib")


def load_training_data():
    with urlopen(DATA_URL, timeout=30) as response:
        data = pd.read_csv(response)

    data = data[FEATURES + [TARGET]].copy()
    data["sex"] = data["sex"].map({"female": 1, "male": 0})
    data = data.dropna()
    data = data[data["age"].between(1, 80)]
    data = data[data["fare"].between(0, 500)]
    return data


def main():
    data = load_training_data()
    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=8,
        min_samples_leaf=3,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.3f}")
    print(f"Test ROC AUC: {roc_auc_score(y_test, probabilities):.3f}")

    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")
    print(f"Feature order: {FEATURES}")


if __name__ == "__main__":
    main()
