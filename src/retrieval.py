"""Rank all guideline summaries, then choose the retrieval depth."""
import math
import re
import string
from collections import Counter

IDS = string.ascii_lowercase + string.digits
RANK = """You are a clinical guideline assistant. Your job is to arrange candidate guideline keypoints by how useful they are for answering the question."""

def blocks(texts):
    assert len(texts) <= len(IDS)
    result = {}
    for k, t in zip(IDS, texts):
        text = t["text"].strip()
        title = t["summary"]
        if not title:
            text = re.sub(r"^Key Point [\d.]+:\s*", "", text)
            title = re.split(r"(?<=\.)\s+(?=[A-Z0-9])", text, 1)[0]
            text = text[len(title) :].strip()
        result[k] = (title, text)
    return result


def query(q):
    return (
        "Question: "
        + q["question"]
        + "\nOptions: "
        + "\n".join(f"({k}) {v}" for k, v in q["options"].items())
    )


TEMPS = (0.3, 0.4, 0.5, 0.6, 0.7)


def entropy(ps):
    return -sum(p * math.log(p) for p in ps if p)


def zard(lists, alpha=1.8, scale=1.0):
    assert len(lists) == 5 and all(len(set(row)) == len(row) == 5 for row in lists)
    points = Counter()
    for row in lists:
        for i, key in enumerate(row):
            points[key] += 5 - i
    top = [k for k, _ in points.most_common(5)]
    # Softmax, restriction to top K and power renormalization collapse to one softmax.
    weights = [math.exp(alpha * scale * (points[k] - points[top[0]])) for k in top]
    probs = [w / sum(weights) for w in weights]
    h = entropy(probs)
    depth = min(5, max(1, math.floor(math.exp(h) + 1e-12)))
    return dict(
        points=dict(points),
        top=top,
        probs=probs,
        selected=top[:depth],
        context=min(1.0, h / math.log(5)),
    )



def rank(engine, q, corpus, rng):
    rows = []
    for key, (summary, _) in corpus.items():
        ids = engine.tok.encode(summary, add_special_tokens=False)
        rows.append(f"[k_{key}] {engine.tok.decode(ids)}")
    blocks = "\n".join(rows)
    question = query(q)
    prompts = []
    for temp in TEMPS:
        tag = f"t{temp:g}"
        prefix = '{"version":"urgen-step1-v1","tau":"' + tag + '","ordered_keypoints":["k_'
        body = f"""{question}
Candidate keypoints (ID and text):
{blocks}
Temperature tag: {tag} (logging only)
INSTRUCTIONS
Return a single ordered list of keypoint IDs, from most useful to least useful.
Rank by how well each keypoint helps distinguish among options, prioritizing diagnostic criteria, thresholds, contraindications, and treatment rules.
Output strict JSON only following the schema below, with no extra text.
HARD RULE
Do not answer the question.
OUTPUT JSON SCHEMA
{prefix}<ID>", "k_<ID>", "..."]}}"""
        prompts.append(engine.encode(body, prefix, RANK))
    return engine.sample(prompts, list(corpus), rng, rank=True)
