"""Metrics use percentages. OC is normalized by the entire dataset."""
from statistics import mean


def evaluate(rows, gold):
    bins = [0.] * 5
    credits, exact, oc = [], [], 0.
    for row in rows:
        target = set(gold[row["id"]])
        pred = set(row["pred"])
        credit = len(target & pred)/len(target)
        credits.append(credit)
        exact.append(pred == target)
        p = row["confidence"]
        bins[next(i for i in range(5) if p <= (i+1)/5)] += p-credit
        if p >= 0.8:
            oc += 1-credit
    return dict(acc=100*mean(credits), oc=100*oc/len(rows),
                ece=100*sum(map(abs,bins))/len(rows), exact=100*mean(exact))
