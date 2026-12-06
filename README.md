# NOT-BUG-AGENT

Give it a Customer Success Jira ticket ID (`CS-1234`) and it returns the **most similar past tickets**,
with their status and RCA (root cause analysis), so you can see how the same problem was handled before.

- **One command starts everything:** `docker compose up -d` runs the database, the HTTP API and a nightly sync job.
- **Fetches the ticket itself:** you send only the ID. The service reads the summary and description from Jira.
- **Read-only Jira:** it never creates, edits, comments on, transitions or deletes anything.
- **Local embeddings:** BGE-M3, baked into the Docker image. No paid APIs, no LLM, no cloud, no model download at start.
- **Only good matches, with their RCA:** up to 3 past tickets **that have an RCA**, with similarity ≥ **0.73**
  (BGE-M3's threshold from manual verification).
- **Grows every night:** CS tickets whose RCA was filled that day are added to the searchable history.

---

## Contents

1. [Quick start (Docker)](#1-quick-start-docker): setup, loading data, checking a ticket, backups
2. [Using the API](#2-using-the-api)
3. [The nightly sync](#3-the-nightly-sync)
4. [How it works](#4-how-it-works)
5. [Results behind the defaults](#5-results-behind-the-defaults)
6. [Configuration (.env)](#6-configuration-env)
7. [Command-line tools](#7-command-line-tools)
8. [Embedding model comparison (POC)](#8-embedding-model-comparison-poc)
9. [Project structure](#9-project-structure)
10. [Technical details](#10-technical-details)
11. [Local development and tests](#11-local-development-and-tests)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Quick start (Docker)

**You need:** Docker with Compose v2, about 8 GB of free disk (image ~4 GB + database), 4 GB+ RAM, and a Jira API token
from an account that can browse the `CS` project.

> **The database starts empty.** Ticket data is not in this repository (it's real customer-ticket text). After cloning,
> load it once: from Jira with `ingest` (step 4, option A), or from a database copy someone gives you (option B).

### Step 1: get the code and configure

```bash
git clone <this repo> && cd NOT-BUG-AGENT
cp .env.example .env
```

Edit `.env` and set at least:

```bash
JIRA_BASE_URL=https://yourcompany.atlassian.net
JIRA_EMAIL=your.name@company.com
JIRA_API_TOKEN=...        # create at https://id.atlassian.com/manage-profile/security/api-tokens
API_KEY=                  # set a secret if other machines will call the API
```

### Step 2: build and start everything

```bash
docker compose up -d --build     # first build downloads PyTorch + BGE-M3 once (~10-20 min)
docker compose ps                # wait until notbug-api shows "(healthy)", ~30 s after start
```

| Service | Container | What it does | Port |
|---|---|---|---|
| `db` | `notbug-pgvector` | PostgreSQL 16 + pgvector: tickets, RCA, embeddings | `127.0.0.1:5433` |
| `api` | `notbug-api` | HTTP API; model loaded once at start | `127.0.0.1:8000` |
| `scheduler` | `notbug-scheduler` | Nightly sync at 23:30 Asia/Kolkata | none |

### Step 3: check Jira access

```bash
docker compose run --rm api check
```

You should see `[ok]` lines for Jira auth, the Product field, the JQL search and the database. A `401` means the token is
wrong or expired: fix `.env`, then run `docker compose up -d` again (a plain `restart` doesn't re-read `.env`).
If the RCA field isn't found, look it up with `docker compose run --rm api fields --search rca` and set `JIRA_RCA_FIELD`.

### Step 4: load the ticket history into the database (once)

**Option A: fetch from Jira and embed** (anyone with a Jira token)

```bash
docker compose run --rm api ingest --dry-run    # optional preview: how the first 10 tickets are read; stores nothing
docker compose run --rm api ingest              # the real load (~25 min on CPU for ~2,800 tickets)
```

What `ingest` does (`run --rm api` starts a temporary container from the app image and deletes it afterwards; the data
stays in the database):

1. It checks Jira access (read-only) and finds the Product and RCA fields.
2. It searches Jira, 100 tickets per page, for
   `project = "CS" AND status IN (Closed, Done, Not a bug, Permanent Fix Needed, Permanent Fix Not Required) AND created < "2026-10-01"`.
   The statuses and date come from `JIRA_STATUSES` and `JIRA_CREATED_ON_OR_BEFORE`.
3. For each ticket it reads summary, description, status, product, created date and RCA. It cleans the text (removes
   emails, slugs, names, URLs, IDs) and embeds summary + cleaned description with BGE-M3. RCA is stored but not embedded.
4. It saves each page in one transaction: text and RCA in `historical_issues`, vector in `issue_embeddings`, plus a
   checkpoint.

It never changes anything in Jira. If interrupted, run it again and it resumes from the last saved page. Re-running later
only refreshes status, product and RCA for unchanged tickets (no re-embedding), so it's quick and safe.

**Option B: restore a database copy** (no Jira calls, nothing re-embedded, ~1 minute)

On the machine that already has the data:

```bash
docker exec notbug-pgvector pg_dump -U notbug -d notbug -Fc > notbug_data.dump
```

On the new machine, after step 2:

```bash
docker exec -i notbug-pgvector pg_restore -U notbug -d notbug --clean --if-exists < notbug_data.dump
docker compose up -d
```

Share the dump file privately (it contains ticket text), never in the repository.

### Step 5: check what is stored

```bash
docker compose run --rm api stats       # tickets by status/product, embeddings per model, last runs
curl http://127.0.0.1:8000/health       # e.g. "historical_tickets": 2780, "embedded": 2780
```

### Step 6: check a ticket's similar past tickets

**By ticket ID**: the service fetches the ticket from Jira itself:

```bash
docker compose exec api python -m notbug search CS-1234              # readable output
docker compose exec api python -m notbug search CS-1234 --format json
curl http://127.0.0.1:8000/api/v1/similar/CS-1234                     # API (add -H "X-API-Key: ..." if API_KEY is set)
```

**By text**: no Jira call. Paste the ticket's summary and description:

```bash
docker compose exec api python -m notbug search \
  --jira-id CS-1234 \
  --summary "Invitation email not received" \
  --description "Candidate says the invitation email for the test never arrived."

docker compose exec -it api python -m notbug search      # interactive: asks for ID, summary, description (end with END)

curl -s -X POST http://127.0.0.1:8000/api/v1/similar -H "Content-Type: application/json" \
  -d '{"jira_id": "CS-1234", "summary": "Invitation email not received", "description": "Candidate says the email never arrived."}'
```

In the browser: open **http://127.0.0.1:8000/docs**, pick an endpoint, click **Try it out**.

The result is up to 3 past tickets **that have an RCA**, with similarity ≥ 0.73, best first, each with its Jira ID,
status, RCA and link (`STRONG MATCH` = 0.80 or above). If none qualify, it names the closest ticket and its score.
Options: `--threshold 0` shows the top 3 regardless of score, `--threshold 0.80` shows only strong matches, and
`--all-tickets` also includes past tickets without an RCA.

### Step 7: keep it up to date (automatic)

Nothing to do: the `scheduler` container adds every CS ticket whose RCA was filled that day, each night at 23:30
([section 3](#3-the-nightly-sync)). To run it now: `docker compose run --rm api sync`.

### Where the data is stored, and backups

The database lives in the Docker volume `not-bug-agent_notbug_pgdata` on the machine running the app. It survives
`docker compose down`, restarts and image rebuilds. Only `docker compose down -v` (or deleting the volume) erases it.

```bash
docker exec notbug-pgvector pg_dump -U notbug -d notbug -Fc > backup_$(date +%F).dump                          # backup
docker exec -i notbug-pgvector pg_restore -U notbug -d notbug --clean --if-exists < backup_2026-12-04.dump    # restore
```

### Everyday commands

```bash
docker compose up -d                      # start (also: after changing .env, recreates containers with new values)
docker compose ps                         # status
docker compose logs -f api scheduler      # logs
docker compose up -d --build              # after pulling new code (only the small code layer rebuilds)
docker compose down                       # stop (data is kept)
docker compose run --rm api stats         # what is stored
docker compose run --rm api sync          # nightly sync now
docker compose run --rm api ingest        # refresh the history (resumable, no re-embedding of unchanged tickets)
```

## 2. Using the API

Interactive docs with every field: **http://127.0.0.1:8000/docs**

### `GET /api/v1/similar/{jira_id}`: search by ticket ID

The service fetches the ticket from Jira (read-only), embeds its summary and cleaned description, and returns up to
3 past tickets **that have an RCA**, with similarity ≥ 0.73, best first.

```bash
curl -s http://127.0.0.1:8000/api/v1/similar/CS-1234 -H "X-API-Key: $API_KEY"
```

```json
{
  "query":   { "jira_id": "CS-1234", "summary": "Invitation email not received", "status": "Open",
               "product": "Assessment - Candidate", "created_at": "2026-12-04T10:12:00+05:30", "source": "jira" },
  "model": "bge-m3", "threshold": 0.73, "strong_threshold": 0.80, "top_k": 3,
  "matches": [
    { "rank": 1, "jira_id": "CS-3830", "similarity": 0.8882, "strong": true, "status": "Done",
      "product": "Assessment - Candidate", "summary": "...", "rca": "...",
      "url": "https://<your-jira>/browse/CS-3830" }
  ],
  "closest": null,
  "took_ms": 412
}
```

- `matches` holds only tickets with similarity ≥ `threshold`, at most `top_k`. `strong: true` means ≥ 0.80.
- When nothing reaches the threshold, `matches` is `[]` and `closest` names the best candidate and its score.
- The ticket itself is never returned as its own match.
- Only past tickets **with an RCA filled** are searched, so every match has its `rca`. With `?rca_only=false`, tickets
  without an RCA are searched too. The default comes from `REQUIRE_RCA`.
- Optional query parameters: `?threshold=0.80` (0–1), `?top_k=5` (1–10) and `?rca_only=false` override the defaults
  for one call.

### `POST /api/v1/similar`: search by text

Use this for text that isn't in Jira (yet):

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/similar -H "Content-Type: application/json" -H "X-API-Key: $API_KEY" \
     -d '{"summary": "Invitation email not received", "description": "Candidate says the email never arrived."}'
```

### `GET /health`

Reports status, model, threshold, how many tickets are stored and embedded, and the last successful nightly sync.
It needs no API key, so load balancers and Docker can probe it.

### Status codes

| Code | Meaning |
|---|---|
| 200 | OK (`matches` may be empty) |
| 400 | Not a valid ticket key (expected e.g. `CS-1234`) |
| 401 | `API_KEY` is set and the `X-API-Key` header is missing or wrong |
| 404 | Ticket doesn't exist in Jira or isn't visible to the configured account |
| 422 | Ticket has no summary or description, or a parameter is out of range |
| 502 / 503 | Jira refused (e.g. expired token) or is unreachable |

**Security:** the API listens on `127.0.0.1` only. To let other machines call it, set `API_KEY` in `.env` and change
the port in `docker-compose.yml` to `"0.0.0.0:${API_HOST_PORT:-8000}:8000"` (or put it behind your reverse proxy).

## 3. The nightly sync

The `scheduler` container runs once a day at **23:30 Asia/Kolkata** (`SYNC_TIME`, `SYNC_TIMEZONE`):

1. It fetches, read-only, every `CS` ticket **updated since the last successful run** whose **RCA field is filled**.
2. It stores each ticket's text, product, status and RCA in `historical_issues`.
3. It embeds only tickets that are new or whose summary or description changed. If only the RCA changed, it updates
   the RCA without re-embedding.
4. It records the run in `sync_state`.

Details:
- **Why "updated" and not "created":** Jira can't filter on "RCA changed today", so the job takes tickets updated in the
  window that have an RCA. This catches tickets created earlier whose RCA was written today.
- **No gaps:** the window starts at the last successful run (with a 1-hour overlap). If the container was down for days,
  the next run covers the whole gap. A missed run is caught up as soon as the scheduler starts.
- **Failures:** a failed run is retried after 15 and 60 minutes. The scheduler itself never stops.
- **First run** (no history in `sync_state`): it covers tickets updated since `SYNC_INITIAL_SINCE` (default: the day after
  `JIRA_CREATED_ON_OR_BEFORE`), which closes the gap after the initial `ingest`.
- **RCA is stored and returned, not embedded.** A new ticket has no RCA yet, so embedding it would make past tickets look
  less similar and would change the verified 0.73 threshold.

Run a sync by hand, or a backfill from a date:

```bash
docker compose run --rm api sync                       # same as tonight's run, now
docker compose run --rm api sync --since 2026-11-01    # tickets updated on/after a date
docker compose logs scheduler                          # what the nightly runs did
```

## 4. How it works

```
          other service ──GET /api/v1/similar/CS-1234──┐
                                                       v
 ┌──────────────────────────── api container ────────────────────────────┐
 │ 1. validate key → fetch CS-1234 from Jira (read-only GET /search/jql)  │
 │ 2. clean summary + description (emails, slugs, names, URLs removed)    │
 │ 3. embed with BGE-M3 (in the image, loaded once)                       │
 │ 4. exact cosine search over BGE-M3 vectors in Postgres (~13 ms)        │
 │ 5. keep matches ≥ 0.73, top 3 → JSON with status + RCA                 │
 └────────────────────────────────────────────────────────────────────────┘
                                                       ^
 scheduler container, nightly: Jira (updated + RCA filled) → clean → embed → store

 db container: historical_issues (text, status, RCA) + issue_embeddings (one vector per ticket per model)
```

**History:** every `CS` ticket in Closed, Done, Not a bug, Permanent Fix Needed or Permanent Fix Not Required, created on
or before 30 Sep 2026 (2,780 tickets, loaded by `ingest`). After that it grows every night through the sync.

**A match is not a verdict.** The same symptom ("invitation email not received") was Not a bug once (mailbox full) and a
real bug another time. Use the matched ticket's status and RCA to decide, not the similarity alone.

## 5. Results behind the defaults

Four embedding models were compared on 61 new tickets (Oct–Dec 2026). For each model, its own top 3 was checked by hand.
"Similar" means at least one of the 3 is the same issue. N/A tickets were skipped.

| Model | Checked | Similar | Not Similar | Best threshold | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|
| **BGE-M3** (used) | 48 | **29** | 19 | **0.73** | 72% | **97%** | **0.82** | 75% |
| Snowflake Arctic Embed L v2.0 | 48 | 27 | 21 | 0.60 | 66% | 93% | 0.77 | 69% |
| Qwen3-Embedding-0.6B | 48 | 24 | 24 | 0.76 | 73% | 79% | 0.76 | 75% |
| GTE-Large-EN-v1.5 | not checked by hand | | | 0.83 (provisional) | | | | |

- **Precision** = correct ÷ flagged. **Recall** = correct ÷ all Similar.
- Other BGE-M3 cut-offs: 0.775 gives 84% precision and 72% recall; 0.80 gives 88% and 52%; 0.82 gives 92% and 38%.
- Full numbers and per-ticket data are in `reports/final_reports/`, which stays local (git-ignored, contains ticket text).

## 6. Configuration (.env)

`docker compose` reads `.env`; [.env.example](.env.example) documents every setting.

| Variable | Default | Meaning |
|---|---|---|
| `JIRA_BASE_URL`, `JIRA_EMAIL`, `JIRA_API_TOKEN` | | Jira site and read-only account. **Never commit `.env`** |
| `JIRA_PROJECT_KEY` | `CS` | Project to read |
| `JIRA_STATUSES` | `Closed,Done,Not a bug,Permanent Fix Needed,Permanent Fix Not Required` | Statuses loaded by `ingest` |
| `JIRA_CREATED_ON_OR_BEFORE` | `2026-09-30` | History cutoff for `ingest` |
| `JIRA_PRODUCT_FIELD` | `Product` | Field name or id holding the product |
| `JIRA_RCA_FIELD` | `customfield_10066` | Field holding the RCA. Use the id: three Jira fields are named "RCA" |
| `SIMILARITY_THRESHOLD` | blank = model's own (0.73) | Minimum similarity for a match |
| `TOP_K` | `3` | Maximum matches returned |
| `REQUIRE_RCA` | `true` | Search only past tickets whose RCA is filled (per call: `?rca_only=false`, `--all-tickets`) |
| `API_KEY` | blank = no auth | Required `X-API-Key` header value |
| `API_HOST_PORT` | `8000` | Host port of the API container |
| `SYNC_TIME`, `SYNC_TIMEZONE` | `23:30`, `Asia/Kolkata` | When the nightly sync runs |
| `SYNC_CATCH_UP_ON_START` | `true` | Run at start if the last success is more than a day old |
| `SYNC_INITIAL_SINCE` | day after the cutoff | Window of the very first sync |
| `EMBEDDING_MODEL` | `bge-m3` | Model for the CLI. The Docker image is pinned to the model baked into it |
| `EMBEDDING_MODEL_PATH` | blank (image: `/opt/models/model`) | Load the model from this local folder instead of the Hugging Face cache |
| `DATABASE_URL` | `postgresql://notbug:notbug@localhost:5433/notbug` | For the CLI on the host. Compose overrides it |

**Another model in Docker:** set the three build args (`EMBEDDING_MODEL`, `MODEL_HF_ID`, `MODEL_TRUST_REMOTE_CODE`) and
the `EMBEDDING_MODEL` environment value in `docker-compose.yml`. Then run `docker compose up -d --build` and
`docker compose run --rm api reembed`. Available presets: `bge-m3`, `qwen3-0.6b`, `arctic-l-v2`, `gte-large-v1.5`
(`python -m notbug models`). Each has its own tuned threshold.

## 7. Command-line tools

The same image runs every command: `docker compose run --rm api <command>`. On the host (with the Python setup from
[section 11](#11-local-development-and-tests)) it's `.venv/bin/python -m notbug <command>`.

| Command | What it does | Jira |
|---|---|---|
| `search CS-1234` | Fetch the ticket and print similar past tickets with RCA (`--format json`, `--threshold`, `--top-k`) | read |
| `search --summary ... --description ...` | Same for text; no arguments = interactive | none |
| `ingest` | Load or refresh the history (resumable; `--dry-run` previews; `--prune-stale` drops tickets that no longer match) | read |
| `sync [--since DATE]` | One nightly sync now | read |
| `reembed [--model KEY]` | Build or refresh a model's vectors from stored text | none |
| `evaluate` | Run all tickets created after the cutoff and write a review Excel to `reports/` | read |
| `check` / `fields --search rca` | Verify Jira access and the database / find field ids | read |
| `models` / `stats` | Models and thresholds / what is stored | none |
| `api` / `scheduler` | What the two containers run | read |

`evaluate` writes an Excel file to `reports/`, so run it on the host with the development setup
(`.venv/bin/python -m notbug evaluate`). It uses the same database through `127.0.0.1:5433`.

## 8. Embedding model comparison (POC)

`poc/` holds the scripts that produced the model comparison. They aren't part of the Docker image and run on the host
with the development setup. They use local data only (no Jira) and the history created on or before 30 Sep 2026, so the
results stay reproducible while the nightly sync keeps adding tickets.

```bash
.venv/bin/python -m poc.compare_models embed --models gte-large-v1.5         # embed with a model (cached, resumable)
.venv/bin/python -m poc.compare_models verify-sheet --models gte-large-v1.5  # sheet to check its top 3 by hand
.venv/bin/python -m poc.final_reports                                        # final reports for every verified model
.venv/bin/python -m poc.compare_models to-db --models gte-large-v1.5         # copy its vectors into the app database
```

Manual labels live in `reports/final_reports/manual_labels/` (inputs; keep them). `poc.final_reports` rebuilds
everything else in `reports/final_reports/` from them.

## 9. Project structure

```
NOT-BUG-AGENT/
├── docker-compose.yml       # the whole app: db + api + scheduler
├── Dockerfile               # API/scheduler image with BGE-M3 baked in
├── docker/download_model.py # build step: downloads the model into the image
├── notbug/                  # the application
│   ├── api.py               # FastAPI app: /api/v1/similar, /health
│   ├── service.py           # search logic: fetch ticket → clean → embed → query → threshold/top-k
│   ├── sync.py              # nightly RCA sync + scheduler loop
│   ├── ingest.py            # history load (paging, resume, dedup) + shared page store
│   ├── evaluate.py, report.py  # batch review of new tickets → Excel
│   ├── jira_client.py       # read-only Jira client (GET only, endpoint allow-list, key validation)
│   ├── db.py                # PostgreSQL + pgvector schema, migrations, queries
│   ├── embedder.py          # sentence-transformers wrapper (any preset)
│   ├── clean.py, text.py    # text cleaning; Jira rich text → plain text
│   ├── config.py            # settings from .env, model presets + thresholds
│   ├── factory.py           # builds Jira client / DB / embedder for CLI, API, scheduler
│   └── cli.py               # `python -m notbug ...`
├── poc/                     # model comparison scripts (not in the image)
├── tests/                   # pytest: fake Jira + fake embedder + test database
├── requirements.txt         # runtime (pinned); requirements-dev.txt adds pytest/httpx
├── .env.example             # copy to .env
└── reports/                 # local results, git-ignored
```

## 10. Technical details

### Read-only Jira

| Guard | Effect |
|---|---|
| `ReadOnlySession` | Any HTTP method other than `GET` raises `ReadOnlyViolation` before a request is sent |
| Endpoint allow-list | Only `/rest/api/3/myself`, `/rest/api/3/field` and `/rest/api/3/search/jql` |
| Ticket key validation | `CS-1234` must match `^[A-Z][A-Z0-9_]*-[1-9][0-9]*$` before it is put in a query |
| Tests | [tests/test_readonly.py](tests/test_readonly.py) checks all of the above and scans the source for outgoing write calls |

A single ticket is fetched with the same allow-listed search (`key = "CS-1234"`), not a separate endpoint.

### What gets embedded

Summary followed by the cleaned description ([notbug/clean.py](notbug/clean.py)). It removes identity and noise (emails,
`email || account || slug` rows, slugs and IDs, names, company lines, URLs, UUIDs, dates, phone numbers, greetings,
long log or JSON blocks) and keeps the problem signal (what the user saw, log observations, error codes). The original
description and the cleaned `embedded_text` are both stored. RCA is stored separately and not embedded. If the cleaning
rules change, bump `CLEANING_VERSION` and run `reembed`.

### Database

| Table | Contents |
|---|---|
| `historical_issues` | `jira_id`, summary, original description, cleaned `embedded_text`, product, status, **`rca`**, dates, `content_hash` |
| `issue_embeddings` | `(model, jira_id)` → `embedding`, `text_hash`: one vector per ticket per model |
| `sync_state` | Nightly sync runs: last success (start of the next window), status, error, counts |
| `ingest_state`, `ingest_skipped` | `ingest` checkpoints, and tickets with nothing to embed |
| `new_issues`, `new_issue_embeddings`, `new_matches` | Batch evaluation (`evaluate`) |

**Performance:**
- Search is **exact** cosine similarity (`1 - (embedding <=> query)`), so no neighbour is ever missed. It measures about
  13 ms for 2,780 tickets, and the vectors table (61 MB for four models) stays in memory.
- At this size an approximate index (HNSW) adds nothing and can miss matches. Add a per-model partial HNSW index only past
  roughly 100k tickets.
- Lookups use the primary keys `(model, jira_id)` and `jira_id`.
- An embedding is up to date when its `text_hash` equals the ticket's `content_hash`, so re-runs embed only changed text.

**Schema changes are automatic:** older databases (one embedding column per table) are migrated in place on start,
without re-embedding.

### Ingestion

JQL: `project = "CS" AND status IN (...) AND created < "2026-10-01" ORDER BY created ASC, key ASC`, paged with
`nextPageToken`. Each page's data and checkpoint commit together, so a crash resumes at the first unsaved page (and an
expired page token restarts without re-embedding). `jira_id` is the primary key (upserts). 429/5xx responses and network
errors are retried with backoff; 400/401/403 give clear messages.

## 11. Local development and tests

```bash
docker compose up -d db                                   # database only
python3 -m venv .venv
.venv/bin/pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements-dev.txt
cp .env.example .env                                      # DATABASE_URL already points at 127.0.0.1:5433
.venv/bin/python -m pytest -q                             # uses a separate notbug_test database
.venv/bin/python -m notbug api                            # API on http://127.0.0.1:8000 without Docker
```

The tests use a fake Jira and a fake embedder (no network, no model download). They cover:
- **Safety:** the read-only guards and ticket-key validation.
- **Ingest:** paging, resume, dedup, change detection, and RCA storage.
- **Models:** several models side by side, and database migration.
- **Search:** threshold and top-k filtering, fetch by ID, and the nightly sync window, retries and catch-up.
- **API:** responses, status codes and the API key.

## 12. Troubleshooting

| Problem | Fix |
|---|---|
| `api` stays `starting` for a minute | Normal: the model loads at start (`docker compose logs api`) |
| 502 `Jira rejected the credentials (401)` | Token expired: create a new one, update `.env`, run `docker compose up -d` (a plain `restart` does not re-read `.env`) |
| `No bge-m3 embeddings stored yet` | Run `docker compose run --rm api ingest` (history) |
| Matches come back with `"rca": null` | Tickets loaded before RCA support: run `docker compose run --rm api ingest` once more. It only refreshes metadata and RCA, with no re-embedding |
| Search finds nothing new from today | The nightly sync adds tickets once their RCA is filled; run `docker compose run --rm api sync` to do it now |
| `RCA field: No Jira field named 'RCA'` | Find it with `docker compose run --rm api fields --search rca` and set `JIRA_RCA_FIELD` |
| Port 8000 or 5433 in use | Set `API_HOST_PORT` in `.env`, or change the db port in `docker-compose.yml` |
