# A2Z Kart

**A conversational storefront for a 120,000-product catalog.** Search by budget and brand, compare options side by side, or build a bundle. The assistant proposes cart changes and the shopper confirms them. All prices are in INR. Payments and fulfillment are simulated.

[Quick start](#quick-start) · [Demo conversation](#demo-conversation) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Troubleshooting](#troubleshooting)

![A shopper narrows the results to Dell laptops below ₹50,000. The chat and catalog show the same products.](static/storefront.png)

## Quick start

Use **Python 3.12**, Git and an empty PostgreSQL database. You can use local PostgreSQL or [Neon](https://neon.tech/). A [Groq API key](https://console.groq.com/keys) enables open-ended questions. Explicit catalog commands work without a key. No Azure account is required.

### 1. Clone the project

```sh
git clone https://github.com/Bunnnyyy2005/A2Z_KART.git
cd A2Z_KART
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
New-Item -ItemType Directory -Force data/catalog
```

**macOS or Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
cp .env.example .env
mkdir -p data/catalog
```

Run the remaining commands from the repository root with the environment active.

```sh
python -m pip install --upgrade pip
python -m pip install -r requirements-web.txt
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

The last command generates your private admin key. The web install skips the ML training libraries.

### 3. Configure the database and keys

Create an empty database in Neon and copy its connection string, or run `createdb a2zkart` with a local PostgreSQL account that can create databases. Edit the **.env** file you just created.

| Variable | What to enter |
| --- | --- |
| `DATABASE_URL` | Your PostgreSQL connection string, e.g. `postgresql://USER:PASSWORD@localhost:5432/a2zkart`. Keep the SSL parameters supplied by Neon. |
| `ADMIN_KEY` | The random value generated above. Used for admin and real analytics. |
| `GROQ_API_KEY` | Your own API key for AI planning. Leave blank for the local demo. |
| `GROQ_MODEL`, `GROQ_FALLBACK_MODELS` | Keep the defaults unless you need a different supported tool-calling model. |

Keep credentials out of commits and chat. Restart the server after changing `.env`.

### 4. Import the catalog once

Download the [Amazon Products Dataset by Lokesh Parab](https://www.kaggle.com/datasets/lokeshparab/amazon-products-dataset). Rename the downloaded ZIP to **products.zip** and place it at **data/catalog/products.zip**. The archive must contain **Amazon-Products.csv** at its root. Leave it zipped.

```sh
python -m zipfile -l data/catalog/products.zip
python -m pipelines.catalog --import-db --enrich
python main.py
```

The importer prepares 120,000 qualifying products, builds the category hierarchy, imports the catalog and derives attributes and product relationships. It creates the `kart_v2` schema and refuses to replace it. The database user needs permission to create schemas and tables. `python main.py` creates the commerce tables and exits after printing **V2 commerce tables ready**.

### 5. Start the app

```sh
python -m uvicorn main:app --reload
```

Open [the storefront](http://127.0.0.1:8000). Select **Shopper sign in → Create a free account**. Use a demo password. Admin and real analytics use your `ADMIN_KEY`.

Check [API health](http://127.0.0.1:8000/health), [one catalog result](http://127.0.0.1:8000/products?limit=1) and [interactive API docs](http://127.0.0.1:8000/docs). Health checks the server. The product request also verifies database access.

**Next time**, activate the virtual environment and run only the Uvicorn command. Press **Ctrl+C** to stop.

## Demo conversation

Send each line separately in the same chat.

| Message | Expected behavior |
| --- | --- |
| Find laptops under 60000 | Search the catalog within budget |
| Only Dell ones | Retain the budget and filter by brand |
| Below 50k | Keep Dell and lower the price ceiling |
| Compare the first two | Compare products from the current results |
| Add the second one | Show a confirmation button |
| Show my cart | Show confirmed items only |

With Groq configured, start a new chat and ask **Which laptop would suit a college student under 60000 rupees?** The app sends your request and previous search context to Groq for tool selection. Product details and prices come from PostgreSQL.

## Architecture

```mermaid
flowchart LR
    UI[HTML / CSS / JavaScript] --> API[FastAPI]
    API --> Agent[Shopping assistant]
    Agent -->|Explicit request| Plan[Validated plan]
    Agent -->|Open-ended request| Groq[Groq tool selection]
    Groq --> Plan
    Plan --> Search[Search and ranking]
    Search --> DB[(PostgreSQL)]
    API -->|Confirmed cart and order actions| DB
    Training[Offline ML pipelines] --> Ranker[Optional LightGBM ranker]
    Ranker --> Search
    API --> Events[(SQLite counters)]
    Events --> Dashboard[Analytics]
    Reports[Offline reports] --> Dashboard
```

| Path | Responsibility |
| --- | --- |
| [main.py](main.py) | Authentication, catalog, wallet, cart, orders and administration |
| [backend/agent.py](backend/agent.py) | Tool validation, provider fallback, product matching and bundles |
| [backend/insights.py](backend/insights.py) | Monitoring and analytics |
| [static/](static/) | Shopper, admin and analytics screens |
| [pipelines/](pipelines/) | Catalog ingestion, synthetic shopping journeys, training and evaluation |
| [tests/test_api.py](tests/test_api.py) | API, cart, order, agent and guardrail tests |
| [legacy/](legacy/) | Earlier Streamlit version with separate dependencies |

## Evaluation

These are historical results from saved project reports. They do not describe current live traffic.

| Measure | Result |
| --- | ---: |
| Scenarios passed across all routes | 231 / 238 |
| Groq scenarios passed | 28 / 35 |
| Synthetic hit rate at 10 | 61.38% |
| Synthetic recall at 10 | 46.36% |
| Synthetic discovery recall at 10 | 28.72% |

The overall result includes locally handled commands. The Groq subset is small. The recommender performed better on repeat purchases than on unseen products. Synthetic scores do not establish real customer impact.

### Tests and optional ML features

The basic install uses catalog ranking. The Git repository excludes raw datasets, private monitoring records, trained models and generated reports. The synthetic dashboard needs report snapshots. Personalized ML ranking needs `data/models/live.npz`.

For a quick routing check in the web environment, run the following command.

```sh
python -c "from backend.agent import Message, interpret; p=interpret(Message(text='Find laptops under 60000')); assert p.action=='search' and p.max_price==60000; print('Catalog routing OK')"
```

Run the same offline assistant checks as GitHub Actions without database credentials or a Groq key.

```sh
python -m pip install pytest
python -m pytest tests/test_api.py -q -k "catalog_conversation or groq_routing or tool_recovery or block_before_planning or missing_item_clarifies or catalog_synonyms or clothing_chat or groq_key_config or provider_outage or budget_and_comparison or available_cart_tools"
```

For the full research environment, install the pinned dependencies in a separate Python 3.12 virtual environment. Use a dedicated test database with the imported catalog. The complete suite expects the generated ranker and reports from the research runs. Commerce tests roll back database writes.

```sh
python -m pip install -r requirements.txt
python -m pytest tests -q -k "catalog_conversation or groq_routing or tool_recovery"
```

| Optional command | Purpose |
| --- | --- |
| `python -m pipelines.synthetic --journeys` | Generate the shopping simulation once from the prepared catalog |
| `python -m pipelines.synthetic --journeys --check` | Audit generated shopping journeys |
| `python -m backend.insights` | Refresh dashboard snapshots from prepared datasets |
| `python -m pytest tests -q` | Run the full suite with project assets in place |

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| PowerShell blocks activation | Use `.\.venv\Scripts\python.exe` in place of `python` for each command. |
| Import cannot find the CSV | Check ZIP filename, exact capitalization and nested directories. |
| Schema already exists | Do not repeat the import. If import succeeded but enrichment failed, run `python -m pipelines.catalog --enrich`, then `python main.py`. |
| Missing tables or empty catalog | Confirm the server and setup commands use the same database. Verify step 4 completed. |
| AI rate limit | Respect the retry window. Try the explicit demo commands while waiting. Only authentication failures switch keys. |
| No exact match | Check the interpreted brand and budget, then remove a filter or raise the price limit. |
| Missing synthetic charts | The web install does not include the offline reports. Real analytics collects activity as you use the app. |

The earlier Azure deployment has been retired. The optional [deployment helper](deploy.py) contains project-specific resource names and expects prebuilt assets. Running locally does not publish anything.
