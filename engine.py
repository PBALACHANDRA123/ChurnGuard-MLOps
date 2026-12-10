"""Train Bernoulli naive Bayes and score a separately supplied holdout."""
import math

def rows(payload, key):
    records = payload[key]
    if not isinstance(records, list) or not 1 <= len(records) <= 500:
        raise ValueError(f"{key} requires 1–500 rows")
    for row in records:
        if not isinstance(row, list) or len(row) != 4 or any(type(x) is not int or x not in (0, 1) for x in row):
            raise ValueError("Each row requires three binary features and one binary label")
    return records

def evaluate(payload):
    if not isinstance(payload, dict):
        raise ValueError("Expected an object")
    train, test = rows(payload, "train"), rows(payload, "holdout")
    counts = [sum(row[3] == label for row in train) for label in (0, 1)]
    if not all(counts):
        raise ValueError("Training set must contain both labels")
    likelihoods = [[(1 + sum(row[i] for row in train if row[3] == label)) / (counts[label] + 2)
                    for i in range(3)] for label in (0, 1)]
    matrix = [[0, 0], [0, 0]]
    predictions = []
    for row in test:
        scores = [math.log(counts[label] / len(train)) +
                  sum(math.log(p if x else 1 - p) for x, p in zip(row, likelihoods[label]))
                  for label in (0, 1)]
        probability = 1 / (1 + math.exp(scores[0] - scores[1]))
        predicted = int(probability >= .5)
        matrix[row[3]][predicted] += 1
        predictions.append({"label": predicted, "probability": round(probability, 6)})
    return {"confusion_matrix": matrix, "predictions": predictions}
