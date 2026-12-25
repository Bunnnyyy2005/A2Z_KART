"""Constrain the causal LM to one label, then parse identifiers separately."""
from functools import lru_cache
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

LABELS = ["catalog", "balance", "orders", "buy", "cancel", "clarify"]
PROMPT = "Choose one category: catalog, balance, orders, buy, cancel, clarify.\nRequest: {}\nCategory:"
BASE = Path("models/base")
ADAPTER = Path("models/lora")
torch.set_num_threads(4)


@lru_cache
def tokenizer():
    return AutoTokenizer.from_pretrained(BASE, local_files_only=True)


def load_base():
    return AutoModelForCausalLM.from_pretrained(BASE, local_files_only=True).float()


@lru_cache
def load_agent():
    model = load_base()
    if ADAPTER.exists():
        model = PeftModel.from_pretrained(model, str(ADAPTER))
    return model.eval()


def scores(model, texts):
    enc = tokenizer()
    enc.padding_side = "left"
    enc.pad_token = enc.eos_token
    inputs = enc([PROMPT.format(t) for t in texts], padding=True, return_tensors="pt")
    tokens = [enc.encode(" " + label, add_special_tokens=False)[0] for label in LABELS]
    assert len(set(tokens)) == len(tokens)
    positions = (inputs.attention_mask.cumsum(-1) - 1).clamp_min(0)
    output = model(**inputs, position_ids=positions, use_cache=False, logits_to_keep=1)
    return output.logits[:, -1, tokens]


@torch.inference_mode()
def predict(text):
    probabilities = scores(load_agent(), [text]).softmax(-1)[0]
    return LABELS[int(probabilities.argmax())], float(probabilities.max())
