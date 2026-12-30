"""Evaluation helpers: precision/recall reporting for the detector."""
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from data_generator import make_data
from model import train_detector


def evaluate(model, X_test, y_test):
    """Return (report_text, confusion) for a trained model."""
    predictions = model.predict(X_test)
    report = classification_report(
        y_test, predictions, target_names=["normal", "attack"]
    )
    return report, confusion_matrix(y_test, predictions)


def main():
    X, y = make_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=1
    )
    model = train_detector(X_train, y_train)
    report, confusion = evaluate(model, X_test, y_test)
    print(report)
    print("confusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion)


if __name__ == "__main__":
    main()
