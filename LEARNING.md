# What I learned building an insurance policy classifier

I traced this command through [classifier.py](classifier.py) to understand how a sentence becomes a prediction.

```bash
python classifier.py predict "cashless medical treatment in hospital"
```

## 1. How the sentence reaches Python

The shell keeps the quoted sentence together. Python makes the script name and arguments available in `sys.argv`.

| Expression | Value |
| --- | --- |
| `sys.argv[0]` | `classifier.py` |
| `sys.argv[1]` | `predict` |
| `sys.argv[2]` | `cashless medical treatment in hospital` |

The script trains the model first. It accepts `predict` with one description or `evaluate` with no description. Any other combination prints a usage message and exits with status `1`.

## 2. What the model learns on each run

```python
texts, labels = zip(*training_examples)
model = make_pipeline(
    CountVectorizer(stop_words=["and", "for", "the"]),
    MultinomialNB(),
)
model.fit(texts, labels)
```

- `zip(*training_examples)` separates the six descriptions from their labels while preserving the order. Each category has two examples.
- `CountVectorizer` lowercases the text, removes the three listed stop words and learns a vocabulary of 25 distinct words. Each description becomes a row of counts with one column per vocabulary word.
- `MultinomialNB` learns how frequent each category is and how often words occur within each category. It uses those statistics to score new descriptions.

The pipeline keeps both steps together. The model lives in memory for one run.

## 3. How the script decides what to print

```python
def predict(prediction_text):
    vectorizer = model.named_steps["countvectorizer"]
    word_counts = vectorizer.transform([prediction_text])
    if word_counts.nnz == 0:
        return "Unknown"
    return model.predict([prediction_text])[0]
```

The brackets around `prediction_text` give the vectorizer a collection containing one document. The fitted vectorizer uses the vocabulary it learned during training.

For my example, `cashless`, `medical`, `treatment`, and `hospital` each have a count of one. The word `in` never appeared in training. The resulting row has four nonzero entries, so the script calls `model.predict()`. The pipeline converts the sentence to counts again and returns one label. The script prints `health`.

## 4. Why adding “and” used to change the answer

I tried a description outside the three supported categories.

```bash
python classifier.py predict "international trip cancellation and"
```

Before filtering stop words, `and` was the only recognized word. It appeared twice in health and twice in motor. Health had fewer total training words, so the model gave `and` a slightly higher probability in health and predicted `health`.

With the custom stop list, `and` is excluded during training and prediction. The other words are unseen, so `word_counts.nnz` is zero and the script prints `Unknown`. Keeping the list short preserves `third` in `third party liability`.

## 5. What the check catches and misses

| Description | Recognized words | `nnz` | Output |
| --- | --- | ---: | --- |
| `cashless hospital treatment` | cashless, hospital, treatment | 3 | `health` |
| `hospital hospital` | hospital (twice) | 1 | `health` |
| `international trip cancellation and baggage loss` | None | 0 | `Unknown` |
| `international travel insurance` | insurance | 1 | `life` |

The repeated word shows that `nnz` counts distinct recognized words in this row. The last example shows why a nonzero count alone cannot tell me whether the prediction is reliable. In BimaDesk, I would show the suggested type alongside the extracted policy text so staff could check it before saving.

## 6. How I check predictions against expected answers

```bash
python classifier.py evaluate
```

The script uses `training_examples` to fit the model and keeps `evaluation_examples` separate. For each evaluation description, `evaluate()` calls the same `predict()` function I use for a single prediction. This includes the check for an empty word-count row.

I can compare each expected label with the prediction, then read the summary from `classification_report()`. Both travel descriptions should return `Unknown`, but only one does. That gives `Unknown` a recall of 1 out of 2, or 0.50. All six descriptions in the supported categories are correct, bringing the overall accuracy to 7 out of 8.
