"""Local retrieval over product names and specifications with source-linked answers."""
import re
from functools import lru_cache


@lru_cache
def encoder():
    from transformers import AutoModel, AutoTokenizer
    folder = "models/search"
    return AutoTokenizer.from_pretrained(folder), AutoModel.from_pretrained(folder).eval()


def embed(texts):
    import torch
    tokenizer, network = encoder()
    inputs = tokenizer(list(texts), padding=True, truncation=True, max_length=256, return_tensors="pt")
    with torch.inference_mode():
        hidden = network(**inputs).last_hidden_state
        mask = inputs.attention_mask.unsqueeze(-1)
        return torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1))


@lru_cache(maxsize=2)
def index(documents):
    return embed(documents)


def retrieve(rows, question):
    limit = re.search(r"(?:below|under|up to)\s*₹?([\d,]+)", question, re.I)
    if limit:
        ceiling = int(limit[1].replace(",", "") or 0)
        rows = [row for row in rows if row[2] <= ceiling]
    if not rows or not question:
        return rows
    documents = tuple(f"{name}. {spec or ''}" for _, name, _, spec in rows)
    scores = index(documents) @ embed([question])[0]
    return [rows[i] for i in scores.argsort(descending=True)[:3] if scores[i] >= 0.18]


def answer(rows, question):
    hits = retrieve(rows, question)
    lines = []
    for key, name, price, specs in hits:
        line = f"#{key}  {name} · ₹{price:g}"
        if question:
            line += f" — {specs or 'Specifications unavailable'}"
        lines.append(line)
    return "\n".join(lines) or "No matching products.", [row[0] for row in hits]
