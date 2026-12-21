from pathlib import Path
from itertools import product
import pandas as pd

data = pd.read_csv(Path(__file__).with_name("training_data.csv"))
X = data.iloc[:, :-1].to_numpy()
y = data.iloc[:, -1].to_numpy()

# Find-S generalizes only when a positive example disagrees.
h = [None] * X.shape[1]
for row, label in zip(X, y):
    if label == "Yes":
        for j, value in enumerate(row):
            if h[j] is None:
                h[j] = value
            elif h[j] != value:
                h[j] = "?"
        print("After positive example:", h)
print("Most specific hypothesis:", h)

# Check all generalizations of h against both positive and negative rows.
def matches(rule, row):
    return all(a == "?" or a == b for a, b in zip(rule, row))


print("All consistent hypotheses:")
choices = [[v, "?"] if v != "?" else ["?"] for v in h]
for rule in product(*choices):
    if all(matches(rule, row) == (label == "Yes") for row, label in zip(X, y)):
        print(rule)
