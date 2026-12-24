import json
import os
import secrets
import time
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from agent import run
from admin import router
from agent_tools import decide
from backend_logic import authenticate, initialize

sessions = {}


@asynccontextmanager
async def lifespan(app):
    initialize()
    yield


app = FastAPI(lifespan=lifespan)
app.include_router(router)


@app.get("/report")
def report():
    return FileResponse("report.json")


@app.get("/charts.js")
def charts():
    return FileResponse("charts.js", media_type="text/javascript")


@app.get("/")
def home():
    return FileResponse("index.html")


class Account(BaseModel):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+$", max_length=150)
    password: str = Field(min_length=8, max_length=128)
    create_account: bool = Field(alias="register")


@app.post("/account")
def account(data: Account, response: Response):
    user = authenticate(data.email, data.password, data.create_account)
    if not user:
        raise HTTPException(401, "Check credentials or try signing in.")
    token = secrets.token_urlsafe(32)
    for previous, state in list(sessions.items()):
        if state["expires"] < time.time():
            sessions.pop(previous, None)
    sessions[token] = {"uid": user[0], "expires": time.time() + 3600}
    response.set_cookie("kart", token, httponly=True, samesite="strict",
                        secure=os.getenv("HTTPS_ONLY") == "1", max_age=3600)
    return {"signed_in": True}


def session(request: Request):
    token = request.cookies.get("kart")
    current = sessions.get(token)
    if not current or current["expires"] < time.time():
        sessions.pop(token, None)
        raise HTTPException(401, "Sign in again.")
    return current


@app.post("/logout")
def logout(request: Request, response: Response):
    sessions.pop(request.cookies.get("kart"), None)
    response.delete_cookie("kart")


class Prompt(BaseModel):
    text: str = Field(min_length=1, max_length=300)


@app.post("/chat")
async def chat(prompt: Prompt, current=Depends(session)):
    current.pop("pending", None)
    key, call, quote = await run(current["uid"], prompt.text, current.setdefault("memory", {}))
    if quote.approval:
        current["pending"] = (key, call, quote, time.time() + 90)
    return {"message": quote.message, "approval": key if quote.approval else None}


class Decision(BaseModel):
    key: str
    approve: bool


@app.post("/decision")
def decision(data: Decision, current=Depends(session)):
    pending = current.get("pending")
    if not pending or pending[0] != data.key or pending[3] < time.time():
        raise HTTPException(409, "Preview expired. Ask again.")
    key, call, quote, _ = pending
    message = decide(current["uid"], key, call, quote, data.approve)
    if message.startswith("Placed "):
        current["memory"]["order"] = message.split()[1]
    current.pop("pending", None)
    return {"message": message}


@lru_cache
def speech_model():
    from vosk import Model
    return Model("models/vosk-model-small-en-us-0.15")


@app.post("/speech")
async def speech(request: Request, current=Depends(session)):
    from vosk import KaldiRecognizer
    audio = bytearray()
    async for chunk in request.stream():
        audio.extend(chunk)
        if len(audio) > 960000:
            raise HTTPException(413, "Limit recordings to 30 seconds.")
    recognizer = KaldiRecognizer(await run_in_threadpool(speech_model), 16000)
    await run_in_threadpool(recognizer.AcceptWaveform, bytes(audio))
    return json.loads(recognizer.FinalResult())
