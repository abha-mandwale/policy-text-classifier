# What I Learned Building an Insurance Policy Classifier

## What I built

I built a Python model that predicts whether an insurance description
belongs to the health, motor, or life category.

## What each part does

| Code | What I learned |
| --- | --- |
| `zip(*training_examples)` | Separates the descriptions and labels while keeping them in the same order. |
| `CountVectorizer()` | Learns a vocabulary from the training text and converts descriptions into word counts. |
| `MultinomialNB()` | Learns how frequently words appear in each policy category and uses that information to score new descriptions. |
| `make_pipeline()` | Connects the vectorizer and classifier so both steps can be trained and used together. |
| `model.fit()` | Learns from the training descriptions and their labels. |
| `model.predict()` | Returns a predicted label for each new description. |
| `classification_report()` | Compares the predictions with the expected labels and reports precision, recall, F1, and support. |

## My first experiment

- Input: `cashless hospital treatment`
- Expected result: `health`
- Actual result: [Fill in after running the model]
- What I learned: [Explain which words the model had seen in training]

## What happened with an unfamiliar description?

- Input: `international trip cancellation and baggage loss`
- Expected behavior: My model only supports health, motor, and life.
- Actual result: [Record the label your model returned]
- What I learned: [Explain why a model can return a label for a category outside its training scope]

## How I would use this in BimaDesk

I would use the text extracted from a policy PDF to suggest a policy type.
Staff would confirm the suggestion before saving the policy.