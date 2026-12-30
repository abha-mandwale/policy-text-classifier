# Interview questions and answers

## 1. Why is this supervised learning?

Each of the six training descriptions has a known label. The model learns from two examples each of `health`, `motor`, and `life` to classify new descriptions.

## 2. How does the command line pass a description to the model?

In `python classifier.py predict "third party liability"`, the quotes keep the description together. The script checks that `sys.argv[1]` is `predict` and reads the description from `sys.argv[2]`. An invalid command or argument count produces a usage message and exit status `1`.

## 3. How do fit, transform, and predict differ?

`model.fit(texts, labels)` learns the vocabulary and trains the classifier. `vectorizer.transform([text])` converts a description to word counts using that vocabulary. `model.predict([text])` runs the pipeline on the description and returns an array containing one predicted label.

## 4. Why use Multinomial Naive Bayes?

It is a simple baseline for word counts. It combines the prior probability of each class with the likelihood of the observed words given that class. It assumes word occurrences are conditionally independent given the class.

## 5. Why use a custom stop word list?

The word `and` once caused `international trip cancellation and` to return `health` because it was the only recognized word. Filtering `and`, `for`, and `the` removes that signal. The custom list also preserves `third` in `third party liability`, which scikit-learn's built-in English stop list would remove.

## 6. What does word_counts.nnz measure?

It counts nonzero entries in the sparse matrix. For one description, that is the number of distinct recognized words. For `hospital hospital`, the hospital column holds a count of two and `nnz` is one.

## 7. Is Unknown a trained category?

No. If `word_counts.nnz == 0`, the script prints `Unknown` and skips prediction. Without this check, Multinomial Naive Bayes would score an all-zero row using only the class priors. All three priors are equal in this dataset.

## 8. Can the classifier still mislabel a travel policy?

Yes. For `international travel insurance`, only `insurance` is recognized. That single match passes the check and the model predicts `life`. I would test more out-of-scope descriptions before deciding whether a confidence threshold would help.

## 9. How would you evaluate the classifier without data leakage?

The current script only supports `predict`. For evaluation, I would set aside labeled policies before fitting the pipeline, keeping all text from each policy in the same split. I would learn the vocabulary and train the model using only the training split, then compare predictions with the held-out labels. I would also check how often unrelated descriptions receive `Unknown`.

## 10. What is the difference between precision and recall?

Health precision asks what fraction of the predictions labeled `health` were correct. Health recall asks what fraction of actual health policies the classifier identified. An actual health policy that receives `Unknown` counts as a missed health policy for recall.
