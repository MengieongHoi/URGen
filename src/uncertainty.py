"""Vote aggregation and confidence estimation."""
import math
from collections import Counter
from statistics import mean

from .retrieval import entropy


def aggregate(q, votes, context, calibration=None):
    options = q["options"]
    multi = q["question_type"] == "multiple_select"
    if len(votes) != 5 or any(set(v) - options.keys() or (not multi and len(v) != 1) for v in votes):
        raise ValueError(f"Invalid votes for {q['id']}")
    if multi:
        counts = {k: sum(k in v for v in votes) for k in options}
        pred = "".join(k for k,n in counts.items() if n >= 3)
        a = mean(entropy([n/5, (5-n)/5])/math.log(2) for n in counts.values())
    else:
        counts = Counter(votes)
        pred = counts.most_common(1)[0][0]
        a = min(1., entropy(n/5 for n in counts.values())/math.log(len(options)))
    x, y = a * context, (1-a) * (1-context)
    confidence = y/(x+y) if x+y else 0.5
    if calibration:
        def evidence(z):
            eps = calibration["eps"]
            return math.log((1-z+eps)/(z+eps))
        score = (calibration["intercept"] + calibration["answer"] * evidence(a)
                 + calibration["context"] * evidence(context))
        confidence = 1/(1+math.exp(-score))
    return dict(pred=pred, answer_entropy=a, confidence=confidence)
