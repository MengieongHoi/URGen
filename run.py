"""Run inference or recompute predictions and metrics from saved rankings and votes."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import mean

from src.evaluation import evaluate
from src.generation import AnswerFormat, Engine, answer
from src.retrieval import blocks, rank, zard
from src.uncertainty import aggregate

ROOT = Path(__file__).resolve().parent


def read(path):
    return list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))


def run(engine, cfg, ds, seed, args, fmt):
    texts = read(ROOT / "data" / f"{ds}_texts.jsonl")
    corpus = blocks(texts)
    names = {k: t["source_id"] for k,t in zip(corpus, texts)}
    raw = read(ROOT / "data" / f"{ds}_questions.jsonl")
    filename = f"{ds}-{seed}.jsonl"
    cached = read(args.replay / filename) if args.replay else None
    if cached is not None and len(cached) != len(raw):
        raise ValueError("Wrong number of replay records")
    rank_rng, single_rng, multi_rng = [random.Random(seed+i) for i in (0, 100000, 200000)]
    rows = []
    for i, item in enumerate(raw):
        q = {k: item[k] for k in ("id", "question", "options", "question_type")}
        old = cached[i] if cached is not None else None
        lists = old["lists"] if old is not None else rank(engine, q, corpus, rank_rng)
        state = zard(lists, cfg["alpha"], cfg["scale"])
        keys = state["selected"]
        ref = "\n".join(" ".join(corpus[k]) for k in keys)
        digest = hashlib.sha256(ref.encode()).hexdigest()
        q["options"] = {k:v for k,v in q["options"].items() if v.strip().lower() != "null"}
        if old is not None:
            if old["id"] != q["id"] or old["ref_sha256"] != digest:
                raise ValueError(f"Replay mismatch at {q['id']}")
            votes = old["votes"]
        elif q["question_type"] == "multiple_select":
            # Keep the historical single-choice random stream aligned across question types.
            for _ in range(5):
                single_rng.random()
            votes = answer(engine, q, keys, corpus, ref, fmt, multi_rng)
        else:
            votes = answer(engine, q, keys, corpus, ref, fmt, single_rng)
        result = aggregate(q, votes, state["context"], cfg["calibration"] if args.calibrated else None)
        rows.append(dict(id=q["id"], lists=lists, ref_sha256=digest, votes=votes,
                         selected=[names[k] for k in keys], context=state["context"], **result))
    (args.out / filename).write_text("".join(json.dumps(r)+"\n" for r in rows))
    return evaluate(rows, {x["id"]: x["answer_labels"] for x in raw})


def main(model="llama", cfg=None, fmt=AnswerFormat()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["TED", "GD", "both"], default="both")
    parser.add_argument("--out", required=True, type=Path, help="New results directory")
    parser.add_argument("--seed", type=int, help="Run only one seed")
    parser.add_argument("--calibrated", action="store_true", help="Apply exploratory benchmark calibration")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--weights", type=Path, help="Local checkpoint directory")
    source.add_argument("--replay", type=Path, help="Read rankings and votes from a previous run")
    args = parser.parse_args()
    if cfg is None:
        cfg = json.loads((ROOT / "configs" / "llama.json").read_text())
    seeds = cfg["seeds"] if args.seed is None else [args.seed]
    datasets = ["TED", "GD"] if args.dataset == "both" else [args.dataset]
    if args.replay and (args.replay / "metrics.json").exists():
        if json.loads((args.replay / "metrics.json").read_text())["model"] != model:
            parser.error("Replay requires the same model")
    args.out.mkdir(parents=True)
    engine = None if args.replay else Engine(args.weights or cfg["checkpoint"])
    report = dict(model=model, seeds=seeds, calibrated=args.calibrated, config=cfg)
    for ds in datasets:
        scores = [run(engine, cfg, ds, seed, args, fmt) for seed in seeds]
        avg = {k: mean(x[k] for x in scores) for k in scores[0]}
        report[ds] = dict(per_seed=scores, mean=avg)
        print(ds, {k:round(v, 3) for k,v in avg.items()})
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
