# Insurance Policy Text Classifier

A small Python machine learning project inspired by BimaDesk. It classifies text descriptions into three insurance categories: health, motor, and life. The project uses 15 synthetic training examples and six separate synthetic evaluation examples.

## Run on macOS

Use Python 3.10 or newer and a compatible scikit-learn release. The project was developed with Python 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python classifier.py predict "cashless medical treatment in hospital"
python classifier.py evaluate
```

The first command that runs the script prints `health`. The evaluation command prints each expected and predicted label, followed by precision, recall, F1, and support. The model trains each time you run the script.

## What we learn

1. How text and labels form a supervised learning dataset.
2. How a bag-of-words vectorizer converts text into a sparse count matrix.
3. How Multinomial Naive Bayes learns class and word statistics.
4. How a pipeline applies the same feature mapping at training and prediction time.
5. How to evaluate predictions on examples held out from training.

Read the [learning guide](LEARNING.md) for the code walkthrough and the [interview questions](INTERVIEW_QUESTIONS.md) for practice.

## Scope

The demo illustrates text classification with hand-written examples. Its evaluation scores describe only those six examples. The classifier expects text and supports three known categories. The CLI rejects descriptions with zero recognized tokens. Descriptions with some recognized tokens can still be ambiguous or outside those categories.

A BimaDesk integration would receive extracted text from the PDF processing workflow, suggest a policy type, and let staff confirm it. Use de-identified, representative documents and hold out entire documents when evaluating that integration.
