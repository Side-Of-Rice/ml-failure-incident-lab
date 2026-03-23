import pandas as pd
import joblib
from prettytable import PrettyTable
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score

def main():
    df = pd.read_csv("clean_data.csv")
    model = joblib.load("model.pkl")

    X = df.drop("TrueSegment", axis=1)
    y = df["TrueSegment"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preds = model.predict(X_test)

    rf_accuracy_test = accuracy_score(y_test, preds)
    rf_precision_test = precision_score(y_test, preds, average = 'macro')
    rf_recall_test = recall_score(y_test, preds, average = 'macro')

    Performance_Metrics = PrettyTable(["Accuracy", "Precision", "Recall"])
    Performance_Metrics.add_row([rf_accuracy_test, rf_precision_test, rf_recall_test])

    print(Performance_Metrics)

if __name__ == "__main__":
    main()