# Interview Questions and Answers

## 1. Why is this supervised learning?

Each training description has a known label such as health, motor, or life.
The model learns from these labeled examples to classify new descriptions.

## 2. What is the difference between fit, transform, and predict?

`fit()` learns from data. A fitted vectorizer uses `transform()` to
convert text into numbers using its existing vocabulary. The pipeline
uses `predict()` to convert new text and return a policy type.

## 3. Why did you choose Multinomial Naive Bayes?

It is a simple baseline that works with word counts. It estimates how
likely words are in each category and uses those estimates to score new
descriptions. It assumes word occurrences are conditionally independent
given the category.

## 4. How did you prevent data leakage?

I kept my evaluation descriptions separate and fitted the entire
pipeline only on the training examples. This means the evaluation
descriptions did not influence the learned vocabulary.

## 5. What is the difference between precision and recall?

Health precision asks how many predictions labeled health were correct.
Health recall asks how many of the actual health examples the model found.

## 6. What happens when a word is missing from the training vocabulary?

The vectorizer ignores it. If every word is unknown, the description
becomes an all-zero vector and the classifier scores it using the
class priors.