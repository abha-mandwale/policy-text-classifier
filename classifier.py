import sys
from sklearn.feature_extraction.text import CountVectorizer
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
texts, labels = zip(*training_examples)
# Ignore common words but keep "third" in "third party liability".
model = make_pipeline(
    CountVectorizer(stop_words=["and", "for", "the"]),
    MultinomialNB(),
)
model.fit(texts, labels)

if len(sys.argv) != 3 or sys.argv[1] != "predict":
    print('Usage: python classifier.py predict "your text"')
    sys.exit(1)

prediction_text = sys.argv[2] if len(sys.argv) > 2 else None
vectorizer = model.named_steps['countvectorizer']
word_counts = vectorizer.transform([prediction_text])

if word_counts.nnz == 0:
    print("Unknown")
else:
    prediction = model.predict([prediction_text])
    print(prediction[0])
