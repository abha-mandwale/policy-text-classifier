from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# Each description has a label that tells the model the correct answer.
training_examples = [
    ("hospital expenses and medical treatment", "health"),
    ("cashless hospital admission and surgery", "health"),
    ("medical coverage for family members", "health"),
    ("car insurance covering accidents and theft", "motor"),
    ("vehicle damage and third party liability", "motor"),
    ("car repair after a vehicle accident", "motor"),
    ("life insurance death benefit for nominee", "life"),
    ("term life cover for the insured person", "life"),
    ("death benefit payable to the beneficiary", "life"),
]

descriptions, labels = zip(*training_examples)

# CountVectorizer converts words to counts.
# MultinomialNB learns which words are associated with each policy type.
model = make_pipeline(CountVectorizer(), MultinomialNB())   
model.fit(descriptions, labels)  # Train the model with the training data
vectorizer = model.named_steps['countvectorizer']

new_descriptions = [
    "cashless medical treatment in hospital",
    "vehicle insurance for car damage",
    "death benefit paid to the nominee",
    "travel international trips"
]

for description, word_counts, prediction in zip(
    new_descriptions, vectorizer.transform(new_descriptions), model.predict(new_descriptions)
):
    if word_counts.nnz == 0:
        print(f"{description} -> Unknown")
    else:
        print(f"{description} -> {prediction}")


    

