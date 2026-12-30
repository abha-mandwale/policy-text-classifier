# Insurance Policy Text Classifier

This Python practice project uses scikit-learn to classify a short insurance description as `health`, `motor`, or `life`. If the description contains no words from the learned vocabulary, the script prints `Unknown`.

## Set up on macOS

From the project directory, run these commands with Python 3.10 or newer. The project was tested with Python 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In a new terminal session, run `source .venv/bin/activate` again from the project directory.

## Predict a policy type

```bash
python classifier.py predict "cashless medical treatment in hospital"
```

This prints `health`. Keep the quotes around a multiword description so the shell passes it as one argument. [classifier.py](classifier.py) supports one command, `predict`, and takes one description per run.

| Try this command | Expected output |
| --- | --- |
| `python classifier.py predict "third party liability"` | `motor` |
| `python classifier.py predict "death benefit for nominee"` | `life` |
| `python classifier.py predict "international trip cancellation and"` | `Unknown` |

## How it works

Each run trains a new model on six hand-written examples, two per category. `CountVectorizer` converts text into word counts and skips the common words `and`, `for`, and `the`. `MultinomialNB` learns how often each word appears in each category.

For the travel example above, the vectorizer filters out `and` and has never seen the other three words. The script prints `Unknown` before calling the classifier.

**A recognized word can still lead to a wrong prediction.** For example, `international travel insurance` currently returns `life` because only `insurance` matches the vocabulary. The script has no confidence threshold or travel category.

## Explore the project

- Follow one prediction through the code in the [learning guide](LEARNING.md).
- Practice explaining the model with the [interview questions](INTERVIEW_QUESTIONS.md).

This demo has no built-in evaluation command. Before using it in BimaDesk, test it on representative, de-identified policies kept separate from training. Staff could review each suggested policy type before saving it.
