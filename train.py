"""Small reproducible CPU LoRA experiment. Evaluation data lives in evaluate_agent.py."""
import random

import torch
from peft import LoraConfig, get_peft_model

from model import ADAPTER, LABELS, load_base, scores

EXAMPLES = {
    "catalog": ["show catalog", "what do you sell", "list products", "browse items", "show prices", "any keyboards", "available inventory", "find a monitor"],
    "balance": ["balance", "check funds", "how much money do I have", "show wallet", "vault total", "remaining credit", "what is my balance", "show my vault"],
    "orders": ["track ORD-F02002", "order history", "show purchases", "where is my order", "list my orders", "status of ORD-CCCCCC", "recent orders", "delivery updates"],
    "buy": ["buy item 1", "purchase item 5", "buy 3 of item 7", "order item 4", "buy 2 pieces of item ID 9", "purchase item 18", "get me item 6", "order 4 of item 2"],
    "cancel": ["cancel ORD-FFA110", "cancel my order", "void ORD-123456", "cancel order ORD-F02002", "stop delivery ORD-BEEF10", "cancel this", "please cancel ORD-222222", "cancel my last purchase"],
    "clarify": ["hi", "thanks", "weather", "help", "do it", "tell a joke", "write python", "who are you"],
}


def training_data():
    variants = ["{}", "please {}", "can you {} for me", "I need help with {} today"]
    return [(variant.format(text), LABELS.index(label))
            for label, texts in EXAMPLES.items() for text in texts for variant in variants]


def train():
    torch.manual_seed(42)
    rng = random.Random(42)
    config = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                        target_modules=["q_proj", "v_proj"], layers_to_transform=list(range(24, 30)))
    model = get_peft_model(load_base(), config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    data = training_data()
    model.train()
    for epoch in range(8):
        rng.shuffle(data)
        correct = 0
        for start in range(0, len(data), 8):
            texts, labels = zip(*data[start:start + 8])
            logits = scores(model, texts)
            targets = torch.tensor(labels)
            correct += int((logits.argmax(-1) == targets).sum())
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(logits, targets).backward()
            optimizer.step()
        print(epoch + 1, correct, "/", len(data), flush=True)
        if correct == len(data) and epoch >= 5:
            break
    model.save_pretrained(ADAPTER)


if __name__ == "__main__":
    train()
