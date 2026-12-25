# A2Z Kart

A FastAPI shopping assistant built on the original A2Z Kart order and vault schema. SmolLM2-135M-Instruct scores six intents. LoRA adapts the last six attention blocks on 192 examples from 48 seeds. Python parses quantities and IDs. Each FastMCP server instance captures the authenticated customer ID and can only propose purchases or cancellations. Approval rechecks eligibility in a single database transaction.

## Results

Open **Evaluation** to explore accuracy by intent, confusion matrices and DeepEval results. The [local report](report.json) covers 60 held-out synthetic requests with 20 greeting and suffix variations each. Variations within a family are correlated. These scores measure intent classification. Real customer success needs separate measurement.

| CPU run | Correct | Accuracy |
| --- | ---: | ---: |
| Base | 434 / 1,200 | 36.2% |
| LoRA | 1,034 / 1,200 | 86.2% |

The adapter classified 48 of 200 cancellation requests as order lookups. Explicit commands such as `cancel ORD-ABC123` use deterministic routing. Purchases had the lowest recall at 149/200.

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

Set `DATABASE_URL` in the ignored .env file to use Neon with SSL. Startup creates missing tables including decisions. Successful legacy logins migrate plaintext passwords to salted hashes. Approvals change records in the configured database. Set a random `KART_ADMIN_KEY` in .env for **Admin** access. The dashboard includes catalog editing, store totals, recent accounts and orders, the recharge link, audit events and model telemetry.

Try `Find wireless accessories`, `Buy two of the first one` and `Make it three`. Local MiniLM ranks names and specifications by cosine similarity. For multiple results, the local model reads up to three retrieved records and generates a constrained choice between a price summary and a specification list. Python fills the answer from the source rows and shows product IDs. `Compare laptops under 60000` explicitly selects the price summary. Follow-up references are session-scoped. Review the exact preview before approving.

Inference defaults to local files. On a free-only account, `ENABLE_GROQ=1` with `GROQ_API_KEY` opts into sending request text to Groq on low confidence or model failure. Traces assume zero API spend under free quotas. The hosted route is simulated in tests.

## Evaluation and operations

`evaluate_agent.py` uses DeepEval LLMTestCase and a deterministic custom metric against temporary SQLite. GitHub retrains on pull requests and main pushes. The required `eval` check gates on at least 85% held-out accuracy, improvement over the base, 18 development cases for both adapter and router, and all component and pipeline checks. CI uploads its report as a workflow artifact.

`traces.jsonl` records customer ID, request ID, route, fallback, confidence, prompt version, timing, estimated spend and tool. Join request ID to decisions.request_id for approvals. Run `python agent.py` after 40 requests to compare the latest two 20-request windows. A shift of 25 percentage points in tool frequency triggers a report. Review labeled cases to diagnose quality changes.

## Optional Azure deployment

Deployment is disabled by default. The workflow targets an existing Azure Container App with HTTPS, ingress port 8000, Neon DATABASE_URL secret and registry pull access. Set repository variables AZURE_GROUP, AZURE_APP, AZURE_REGISTRY (short name) and an AZURE_CREDENTIALS secret with clientId, clientSecret and tenantId. ENABLE_AZURE=true allows successful main pushes to update the app. Check available educational credits and quotas first. Registry, compute and logging can incur charges. One replica keeps sessions in memory. Scaling to zero clears sessions and local traces.
