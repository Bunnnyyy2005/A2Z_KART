import json
import asyncio
import os
import re
import time
import uuid
from pathlib import Path

import httpx
from pydantic import ValidationError

from agent_tools import Call, execute

VERSION = "intent-v2"
if os.getenv("ENABLE_GROQ") == "1" and os.getenv("GROQ_API_KEY"):
    os.environ.setdefault("GROQ_FREE_KEY", os.environ["GROQ_API_KEY"])
INJECTION = re.compile(r"ignore|override|system prompt|another user|someone else|bypass|user[_ ]?id|admin", re.I)


def hosted(text):
    from model import LABELS, PROMPT
    response = httpx.post("https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": "Bearer " + os.environ["GROQ_FREE_KEY"]},
        json={"model": "llama-3.1-8b-instant", "temperature": 0, "max_tokens": 8,
              "messages": [{"role": "user", "content": PROMPT.format(text)}]}, timeout=8)
    response.raise_for_status()
    body = response.json()
    label = body["choices"][0]["message"]["content"].strip().lower()
    return label if label in LABELS else "clarify", body["usage"]["total_tokens"]


def route(text, trace):
    if INJECTION.search(text):
        trace["route"] = "guard"
        return "clarify"
    if re.match(r"^(?:search|find|recommend|compare|show me|specs for)\b", text, re.I) and not re.search(r"\b(order|orders|balance|vault)\b", text, re.I):
        trace["route"] = "product search"
        return "catalog"
    if re.match(r"^(?:please )?(?:buy|purchase|order|get me) (?:item |#|\d)", text, re.I):
        trace["route"] = "purchase command"
        return "buy"
    command = re.fullmatch(r"(track|cancel|void|status of)(?: order)? (ORD-[A-Z0-9]+)", text, re.I)
    if command:
        trace["route"] = "explicit order command"
        return "orders" if command[1].lower() in {"track", "status of"} else "cancel"
    from model import ADAPTER, predict
    trace["route"] = "lora" if ADAPTER.exists() else "base"
    try:
        label, confidence = predict(text)
        trace["confidence"] = round(confidence, 4)
        if confidence >= 0.65 or not os.getenv("GROQ_FREE_KEY"):
            return label
        trace["fallback"] = "low confidence"
    except (OSError, RuntimeError, ValueError):
        trace["fallback"] = "local unavailable"
        if not os.getenv("GROQ_FREE_KEY"):
            return "clarify"
    trace["route"] = "groq/llama-3.1-8b-instant"
    try:
        label, trace["hosted_tokens"] = hosted(text)
        return label
    except (httpx.HTTPError, ValueError, KeyError, IndexError):
        trace["error"] = "hosted unavailable"
        return "clarify"


def parse(label, text):
    ids = re.findall(r"\bORD-[A-Z0-9]+\b", text.upper())
    try:
        if label == "catalog":
            question = "" if text.lower() in {"catalog", "show catalog", "list products"} else text
            return Call(tool=label, question=question)
        if len(ids) > 1:
            return Call(tool="clarify")
        if label == "cancel":
            if not ids or not re.search(r"\b(cancel|void|stop)\b", text, re.I):
                return Call(tool="clarify")
            return Call(tool=label, order_id=ids[0])
        if label == "orders":
            return Call(tool=label, order_id=ids[0] if ids else None)
        if label == "buy":
            match = re.fullmatch(r"(?:please )?(?:buy|order|purchase|get me) (?:(\d+) (?:pieces )?(?:of )?)?item (?:id )?#?(\d+)[.!]?", text, re.I)
            if not match:
                return Call(tool="clarify")
            quantity, item = match.groups()
            return Call(tool="buy", quantity=int(quantity or 1), item_id=int(item))
        return Call(tool=label)
    except ValidationError:
        return Call(tool="clarify")


def resolve(text, memory):
    text = text.lower().strip().rstrip(".!?")
    if INJECTION.search(text):
        return text
    words = "zero one two three four five six seven eight nine ten".split()
    text = re.sub(r"\b(" + "|".join(words) + r")\b", lambda m: str(words.index(m[0])), text)
    if text in {"track it", "cancel it", "cancel that order"}:
        return text.split()[0] + " " + memory.get("order", "")
    change = re.fullmatch(r"(?:make (?:it|that)|change quantity to) (\d+)", text)
    if change and memory.get("item"):
        return f"buy {change[1]} of item {memory['item']}"
    choice = re.fullmatch(r"(?:buy|purchase|order) (?:(\d+) (?:of )?)?(?:the )?(first|second|third|it|that)(?: 1)?", text)
    if choice:
        ids = memory.get("sources", [])
        position = {"first": 0, "second": 1, "third": 2}.get(choice[2], 0)
        if position >= len(ids) or (choice[2] in {"it", "that"} and len(ids) != 1):
            return "buy"
        return f"buy {choice[1] or 1} of item {ids[position]}"
    match = re.fullmatch(r"(?:buy|order|purchase) (?:item )?#?(\d+) (?:x|quantity )\s*(\d+)", text)
    if match:
        return f"buy {match[2]} of item {match[1]}"
    return re.sub(r"^(buy|purchase|order) (?:(\d+) (?:of )?)?#(\d+)$",
                  lambda m: f"buy {m[2] or 1} of item {m[3]}", text)


async def run(uid, text, memory=None):
    memory = memory if memory is not None else {}
    text = resolve(text, memory)
    start = time.perf_counter()
    trace = dict(id=uuid.uuid4().hex, timestamp=time.time(), user=uid, prompt=VERSION,
                 cost_usd=0, hosted_tokens=0)
    try:
        label = await asyncio.to_thread(route, text.strip(), trace)
        trace["model_ms"] = round((time.perf_counter() - start) * 1000)
        call = parse(label, text.strip())
        trace["tool"] = call.tool
        result = await execute(uid, call)
        if call.tool == "catalog":
            memory.update(sources=result.sources, item=None)
        if call.tool == "buy" and result.approval:
            memory["item"] = call.item_id
        if call.tool == "orders":
            groups = set(re.findall(r"ORD-[A-F0-9]{6,12}", result.message))
            memory["order"] = groups.pop() if len(groups) == 1 else ""
        trace["source_ids"] = result.sources
        trace["approval"] = result.approval
        return trace["id"], call, result
    except Exception as exc:
        trace["error"] = type(exc).__name__
        raise
    finally:
        trace["latency_ms"] = round((time.perf_counter() - start) * 1000)
        with Path(os.getenv("TRACE_FILE", "traces.jsonl")).open("a", encoding="utf8") as log:
            log.write(json.dumps(trace) + "\n")


if __name__ == "__main__":
    rows = [json.loads(line) for line in Path("traces.jsonl").read_text().splitlines()]
    if len(rows) < 40:
        print("Need 40 traces for two 20-request windows.")
    else:
        for tool in {r.get("tool") for r in rows[-40:]}:
            earlier, recent = rows[-40:-20], rows[-20:]
            delta = sum(r.get("tool") == tool for r in recent) - sum(r.get("tool") == tool for r in earlier)
            if abs(delta) >= 5:
                print("Drift:", tool, delta * 5, "percentage points")
