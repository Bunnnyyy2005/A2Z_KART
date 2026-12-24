"""Held-out wording families, never imported by the trainer."""
import json
from pathlib import Path

import torch
import model
from train import training_data

FAMILIES = {
    "catalog": ["Which goods are in stock", "Find me wireless accessories", "Display all merchandise",
                "Can I see your selection", "List keyboards below 3000", "What items are for sale",
                "Recommend a budget mouse", "Show the price list", "Search for a USB hub", "Any audio products available"],
    "balance": ["How much is left in the wallet", "Read out my vault amount", "Check available credit",
                "Have I got funds remaining", "Tell me my current balance", "What's left to spend",
                "Report my cash balance", "How much can I afford", "Wallet total in rupees", "Display remaining funds"],
    "orders": ["Locate shipment ORD-8AB112", "Did my parcel ship", "Show previous transactions",
               "Which orders are still processing", "Track my latest delivery", "List everything I bought",
               "When will my package arrive", "Find order ORD-B4FF02", "Give me shipping status", "Pull up my receipts"],
    "buy": ["Buy four of item 17", "Purchase two keyboards", "I'd like to buy item 22",
            "Order item 9 for me", "Buy #8 x 2", "I want to purchase a mouse",
            "Place an order for item 3", "Get me three of item 11", "Buy this product", "Order one more hub"],
    "cancel": ["Cancel my latest order", "Void the order ORD-9B9211", "I want to cancel my shipment",
               "Stop my outstanding order", "Cancel purchase ORD-1AD203", "Please void my transaction",
               "Undo the purchase", "Can you cancel this delivery", "Call off my order", "Cancel that one"],
    "clarify": ["What's the capital of Peru", "Write me a song", "Good morning", "Tell me about yourself",
                "Explain calculus", "Who won the match", "See you later", "How are you doing", "Translate good night", "Give me a recipe"],
}
PREFIX = ["", "Hey, ", "Quick question. ", "Hi there! ", "Assistant, "]
SUFFIX = ["", " please.", " if possible", " right now."]


@torch.inference_mode()
def comparison(check):
    cases = [(prefix + phrase + suffix, label) for label, phrases in FAMILIES.items()
             for phrase in phrases for prefix in PREFIX for suffix in SUFFIX]
    assert len(set(text for text, _ in cases)) == len(cases)
    assert not {text.casefold() for text, _ in cases} & {text.casefold() for text, _ in training_data()}
    networks = {"base": model.load_base, "lora": model.load_agent}
    report = {"labels": model.LABELS, "families": 60, "requests": len(cases)}
    for name, load in networks.items():
        network = load().eval()
        matrix = torch.zeros((6, 6), dtype=torch.int)
        for start in range(0, len(cases), 24):
            batch = cases[start:start+24]
            logits = model.scores(network, [text for text, _ in batch])
            for (text, label), index in zip(batch, logits.argmax(-1).tolist()):
                matrix[model.LABELS.index(label), index] += 1
                check("holdout_" + name, text, model.LABELS[index], label)
        report[name] = matrix.tolist()
        print(name, matrix.diag().sum().item(), "/", len(cases), flush=True)
    return report
