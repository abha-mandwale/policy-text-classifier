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

model = make_pipeline(CountVectorizer(), MultinomialNB())
model.fit(texts, labels)

prediction = model.predict(["travel"])

vectorizer = model.named_steps['countvectorizer']
word_counts = vectorizer.transform(["travel"])

if word_counts.nnz == 0:
    print("The word 'travel' was not seen in the training data.")       
else:
    print(prediction[0])
