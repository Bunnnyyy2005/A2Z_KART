# A2Z Kart

A FastAPI shopping assistant built on the original A2Z Kart order and vault schema. SmolLM2-135M-Instruct selects one of six intents using constrained next-token scores. A LoRA adapter trains the last six attention blocks on 48 examples. Python parses quantities and IDs. An in-process FastMCP server returns typed results. Each server instance captures the authenticated customer ID.

## Run locally

Python 3.13, one worker. In PowerShell from the project root:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt deepeval
.venv\Scripts\python download.py
.venv\Scripts\python train.py
.venv\Scripts\python evaluate_agent.py
.venv\Scripts\python -m uvicorn app:app
```

After setup only the last command is needed. Open http://127.0.0.1:8000 and create an account. Local SQLite includes three products and ₹10,000 in simulated funds. Try `Catalog`, `Buy 2 of item 1`, `My balance`, `My orders`, then `Cancel ORD-…` with the actual receipt ID within two minutes. A preview expires in 90 seconds. Each approved transaction records its decision and ledger changes together. Voice recording uses local English Vosk and displays a transcript for editing. Spoken replies use browser speech synthesis.

Set `DATABASE_URL` in an ignored .env file to use Neon with SSL. Startup creates missing tables including decisions. Successful legacy logins migrate plaintext passwords to salted hashes. Use a demo database because approvals change real records in that database. The UI covers customer ordering, one item type per purchase. The old admin and recharge pages are outside this build.

The default route uses local files only. Setting `GROQ_FREE_KEY` opts into sending the request text to Groq on low confidence or model failure. Use a free-only account. No payment integration exists. Cost in traces represents assumed incremental API spend on free plans, excluding hardware and hosting. The hosted route is simulated in tests.

## Evaluation and operations

`evaluate_agent.py` uses DeepEval LLMTestCase and a deterministic custom metric. It runs against temporary SQLite, disables real hosted calls and compares base and adapter on the same 18 requests. On the local CPU run the base scored 8/18, LoRA 18/18 and routing 18/18. All 31 component and pipeline checks passed. These are development cases used during iteration. Measure generalization on fresh examples before extrapolating from them.

Quality CI retrains on pushes and pull requests. The base is a reference. Any failed adapter, routing or component case fails the job. Require the `eval` check in the main branch ruleset to enforce the gate.

`traces.jsonl` records customer ID, request ID, route, fallback, confidence, prompt version, timing, estimated spend and tool. Join request ID to decisions.request_id for approvals. Run `python agent.py` after 40 requests to compare the latest two 20-request windows. A shift of 25 percentage points in tool frequency triggers a report. Review labeled cases to diagnose quality changes.

## Optional Azure deployment

Deployment is disabled by default. The workflow targets an existing Azure Container App with HTTPS, ingress port 8000, Neon DATABASE_URL secret and registry pull access. Set repository variables AZURE_GROUP, AZURE_APP, AZURE_REGISTRY (short name) and an AZURE_CREDENTIALS secret with clientId, clientSecret and tenantId. ENABLE_AZURE=true allows successful main pushes to update the app. Check available educational credits and quotas first. Registry, compute and logging can incur charges. One replica keeps sessions in memory. Scaling to zero clears sessions and local traces.
