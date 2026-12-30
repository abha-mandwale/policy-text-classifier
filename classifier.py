import sys

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline


training_examples = [
    ("hospital expenses and medical treatment", "health"),
    ("cashless hospital admission and surgery", "health"),
    ("car insurance covering accidents and theft", "motor"),
    ("vehicle damage and third party liability", "motor"),
    ("life insurance death benefit for nominee", "life"),
    ("term life cover for the insured person", "life"),
]

# Keep these examples out of training. Travel descriptions should return Unknown.
evaluation_examples = [
    ("cashless medical treatment", "health"),
    ("hospital surgery expenses", "health"),
    ("car accident damage", "motor"),
    ("vehicle theft insurance", "motor"),
    ("death benefit for nominee", "life"),
    ("term life insurance", "life"),
    ("international trip cancellation and", "Unknown"),
    ("international travel insurance", "Unknown"),
]

texts, labels = zip(*training_examples)
# Ignore common words but keep "third" in "third party liability".
model = make_pipeline(
    CountVectorizer(stop_words=["and", "for", "the"]),
    MultinomialNB(),
)
model.fit(texts, labels)


def predict(prediction_text):
    vectorizer = model.named_steps["countvectorizer"]
    word_counts = vectorizer.transform([prediction_text])
    if word_counts.nnz == 0:
        return "Unknown"
    return model.predict([prediction_text])[0]


def evaluate():
    descriptions, expected_labels = zip(*evaluation_examples)
    predictions = [predict(text) for text in descriptions]

    print(f"{'Expected':<10} {'Predicted':<10} Description")
    for expected, predicted, text in zip(expected_labels, predictions, descriptions):
        print(f"{expected:<10} {predicted:<10} {text}")

    print()
    print(classification_report(expected_labels, predictions, zero_division=0))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "predict":
        print(predict(sys.argv[2]))
    elif sys.argv[1:] == ["evaluate"]:
        evaluate()
    else:
        print('Usage: python classifier.py predict "your text"')
        print("       python classifier.py evaluate")
        sys.exit(1)
