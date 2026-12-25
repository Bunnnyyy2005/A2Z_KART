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


def grounded_summary(hits, question):
    """Let the local LM choose a supported answer, keeping all numbers tied to rows."""
    import torch
    from model import load_agent, tokenizer
    evidence = "\n".join(f"{name}: ₹{price:g} | {str(specs)[:250]}" for _, name, price, specs in hits)
    prompt = (f"Catalog evidence:\n{evidence}\nCustomer: {question}\n"
              "Which fact answers the request? A: lowest price. B: product features. Answer:")
    enc = tokenizer()
    choices = [enc.encode(label, add_special_tokens=False)[0] for label in (" A", " B")]
    with torch.inference_mode():
        generated = load_agent().generate(**enc(prompt, return_tensors="pt"), max_new_tokens=1,
                                          do_sample=False, prefix_allowed_tokens_fn=lambda *_: choices,
                                          pad_token_id=enc.eos_token_id)
    if generated[0, -1].item() == choices[0] or question.lower().startswith("compare"):
        cheapest = min(hits, key=lambda row: row[2])
        difference = max(row[2] for row in hits) - cheapest[2]
        return f"Lowest price among these matches: #{cheapest[0]} at ₹{cheapest[2]:g}. Price spread: ₹{difference:g}."
    return f"Specifications for {len(hits)} matching products"


def answer(rows, question):
    hits = retrieve(rows, question)
    lines = []
    if question and len(hits) > 1:
        lines.append(grounded_summary(hits, question))
    for key, name, price, specs in hits:
        line = f"#{key}  {name} · ₹{price:g}"
        if question:
            line += f" — {specs or 'Specifications unavailable'}"
        lines.append(line)
    return "\n".join(lines) or "No matching products.", [row[0] for row in hits]
