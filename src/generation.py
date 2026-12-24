"""Five-temperature constrained decoding for both ranking and answering."""
from typing import NamedTuple

from .retrieval import TEMPS, query


class AnswerFormat(NamedTuple):
    marker: str = "{}."
    cue: str = "The answer is:"
    spaced: bool = True


class Engine:
    def __init__(self, path):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.net = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa"
        ).eval()

    def encode(self, body, prefix, role=None):
        messages = [{"role": "user", "content": body}]
        if role:
            messages.insert(0, {"role": "system", "content": role})
        try:
            ids = self.tok.apply_chat_template(messages, add_generation_prompt=True)
        except Exception as exc:
            if not role or not any(s in str(exc).lower() for s in ("system", "alternate")):
                raise
            return self.encode(role + "\n" + body, prefix)
        return ids + self.tok.encode(prefix, add_special_tokens=False)

    def sample(self, prompts, labels, rng, rank=False, spaced=False, binary=False):
        """For binary prompts, draw five votes per option from one forward pass."""
        torch = self.torch
        width = max(map(len, prompts))
        if width + (40 if rank else 0) > self.net.config.max_position_embeddings:
            raise ValueError("Prompt exceeds the model context length")
        encode = lambda s: self.tok.encode(s, add_special_tokens=False)
        allowed = [encode("Answer: " + k)[-1] if spaced else self.tok.convert_tokens_to_ids(k)
                   for k in labels]
        if any(self.tok.decode([i]).strip() != k for i, k in zip(allowed, labels)):
            raise ValueError("Checkpoint tokenizer does not support these answer markers")
        allowed = torch.tensor(allowed, device="cuda")
        ids = torch.tensor([[self.tok.eos_token_id] * (width-len(p)) + p for p in prompts], device="cuda")
        mask = torch.tensor([[0] * (width-len(p)) + [1] * len(p) for p in prompts], device="cuda")
        temps = torch.tensor(TEMPS, device="cuda").repeat(len(prompts) if binary else 1)[:, None]
        draws, cache = [], None
        with torch.inference_mode():
            for step in range(5 if rank else 1):
                pos = (mask.cumsum(-1)-1).clamp_min(0)[:, -ids.shape[1]:]
                out = self.net(input_ids=ids, attention_mask=mask, position_ids=pos,
                               past_key_values=cache, use_cache=rank, logits_to_keep=1)
                cache = out.past_key_values
                logits = out.logits[:, -1, allowed].float()
                if binary:
                    logits = logits.repeat_interleave(5, dim=0)
                if draws:
                    logits.scatter_(1, torch.stack(draws, 1), -torch.inf)
                cdf = (logits / temps).softmax(-1).double().cumsum(-1)
                u = torch.tensor([rng.random() for _ in temps], device="cuda", dtype=torch.float64)
                draw = (cdf < (u * cdf[:, -1])[:, None]).sum(-1).clamp_max(len(labels)-1)
                draws.append(draw)
                if rank and step < 4:
                    tail = torch.tensor(encode('","k_'), device="cuda")
                    ids = torch.cat([allowed[draw, None], tail.expand(len(draw), -1)], 1)
                    mask = torch.cat([mask, torch.ones_like(ids)], 1)
        return [[labels[i] for i in row] for row in torch.stack(draws, 1).tolist()]


def orders_for(q):
    """Never move a position-dependent response such as 'none of the above'."""
    labels = list(q["options"])
    if any("of the above" in s.lower() for s in q["options"].values()):
        return [labels] * 5
    orders = [labels[i:]+labels[:i] for i in range(len(labels))]
    if len(orders)==2:
        return (orders*3)[:5]
    if len(orders)==4:
        orders.append(labels[::-1])
    assert len(orders)==5
    return orders


def answer(engine, q, keys, corpus, reference, fmt, rng):
    labels = list(q["options"])
    prompts = []
    if q["question_type"] == "multiple_select":
        context = "\n".join(f"[k_{k}] Keypoint: {corpus[k][0]}\nPassage: {corpus[k][1]}" for k in keys)
        for option in labels:
            prompt = (
                f"Guideline excerpts:\n{context}\n{query(q)}\n"
                "This is a select-all-that-apply question. Evaluate each alternative on its own merits. "
                "An option can be correct even if another is more typical, or if it describes only one aspect. "
                "Use standard medical knowledge for details missing from the excerpts. Respect negative wording. "
                f"Would an examiner accept the following response as one of the correct answers?\n"
                f"({option}) {q['options'][option]}\nY = correct response, N = incorrect response."
            )
            prompts.append(engine.encode(prompt, "Answer: ("))
        draws = engine.sample(prompts, "YN", rng, binary=True)
        return ["".join(k for j,k in enumerate(labels) if draws[5*j+i][0]=="Y") for i in range(5)]

    orders = orders_for(q)
    for order in orders:
        markers = [fmt.marker.format(k) for k in labels]
        choices = "\n".join(f"{m} {q['options'][k]}" for m,k in zip(markers, order))
        body = ("Medical board examination. Choose the single best response. Read the reference carefully, "
                "check for exceptions and use clinical knowledge if it is incomplete.\n\n"
                f"Reference: {reference}\nQuestion: {q['question']}\nOptions:\n{choices}\n")
        prompts.append(engine.encode(body, fmt.cue))
    draws = engine.sample(prompts, labels, rng, spaced=fmt.spaced)
    return [order[labels.index(x[0])] for order,x in zip(orders, draws)]
