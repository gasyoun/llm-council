# LLM Council

![llmcouncil](header.jpg)

The idea of this repo is that instead of asking a question to your favorite LLM provider (e.g. OpenAI GPT 5.1, Google Gemini 3.0 Pro, Anthropic Claude Sonnet 4.5, xAI Grok 4, eg.c), you can group them into your "LLM Council". This repo is a simple, local web app that essentially looks like ChatGPT except it uses OpenRouter to send your query to multiple LLMs, it then asks them to review and rank each other's work, and finally a Chairman LLM produces the final response.

In a bit more detail, here is what happens when you submit a query:

1. **Stage 1: First opinions**. The user query is given to all LLMs individually, and the responses are collected. The individual responses are shown in a "tab view", so that the user can inspect them all one by one.
2. **Stage 2: Review**. Each individual LLM is given the responses of the other LLMs. Under the hood, the LLM identities are anonymized so that the LLM can't play favorites when judging their outputs. The LLM is asked to rank them in accuracy and insight.
3. **Stage 3: Final response**. The designated Chairman of the LLM Council takes all of the model's responses and compiles them into a single final answer that is presented to the user.

## Vibe Code Alert

This project was 99% vibe coded as a fun Saturday hack because I wanted to explore and evaluate a number of LLMs side by side in the process of [reading books together with LLMs](https://x.com/karpathy/status/1990577951671509438). It's nice and useful to see multiple responses side by side, and also the cross-opinions of all LLMs on each other's outputs. I'm not going to support it in any way, it's provided here as is for other people's inspiration and I don't intend to improve it. Code is ephemeral now and libraries are over, ask your LLM to change it in whatever way you like.

## Setup

### 1. Install Dependencies

The project uses [uv](https://docs.astral.sh/uv/) for project management.

**Backend:**
```bash
uv sync
```

**Frontend:**
```bash
cd frontend
npm install
cd ..
```

### 2. Configure API Key

Create a `.env` file in the project root:

```bash
OPENROUTER_API_KEY=sk-or-v1-...
```

Get your API key at [openrouter.ai](https://openrouter.ai/). Make sure to purchase the credits you need, or sign up for automatic top up.

### 3. Configure Models (Optional)

Edit `backend/config.py` to customize the council:

```python
COUNCIL_MODELS = [
    "openai/gpt-5.1",
    "google/gemini-3-pro-preview",
    "anthropic/claude-sonnet-4.5",
    "x-ai/grok-4",
]

CHAIRMAN_MODEL = "google/gemini-3-pro-preview"
```

## Running the Application

**Option 1: Use the start script**
```bash
./start.sh
```

**Option 2: Run manually**

Terminal 1 (Backend):
```bash
uv run python -m backend.main
```

Terminal 2 (Frontend):
```bash
cd frontend
npm run dev
```

Then open http://localhost:5173 in your browser.

## Tech Stack

- **Backend:** FastAPI (Python 3.10+), async httpx, OpenRouter API
- **Frontend:** React + Vite, react-markdown for rendering
- **Storage:** JSON files in `data/conversations/`
- **Package Management:** uv for Python, npm for JavaScript

## Offline asynchronous review helpers (opt-in)

[backend/council_packets.py](backend/council_packets.py) exposes a pure API for caller-supplied reviews. It performs no model calls; the existing synchronous app is unchanged and has no asynchronous consumer wired to this API.

1. `build_async_review_snapshot(question, stage1_results, expected_reviewers)` returns an immutable versioned snapshot. Its digest binds the exact question, 2–26 ordered `{"model": str, "response": str}` records with unique model labels, and a nonempty unique roster of safe reviewer IDs. Changing any of these requires a new snapshot.
2. `build_async_review_messages(snapshot)` reuses the original review prompt; keep its label-to-model mapping coordinator-side. Labeling is not text redaction.
3. Pass cumulative receipts to `project_async_reviews(snapshot, receipts)`. A receipt for two responses and a declared reviewer looks like:

   ```python
   receipt = {
       "version": snapshot.version,
       "snapshot_sha256": snapshot.snapshot_sha256,
       "event_id": "event-a",
       "reviewer_id": "reviewer-a",
       "ranking": "FINAL RANKING:\n1. Response B\n2. Response A",
   }
   projection = project_async_reviews(snapshot, [receipt])
   ```

   Exactly these fields and a complete numbered ranking are required. Stale, malformed and unknown-reviewer receipts are rejected; exact event replay is idempotent. Conflicting bound event payloads or multiple valid events for one reviewer produce `HOLD`; missing reviewers mean `PENDING`. `COMPLETE` means only structural coverage of the declared roster.
4. Only `COMPLETE` exposes an aggregate and permits preparation of the original chairman messages via `build_async_synthesis_messages(snapshot, receipts)`. These messages contain supplied identities and review text.

Structural completion does not authenticate reviewers, prove served-model identity, certify consent or timeliness, or grant operational authority. The caller owns permissions and receipt retention.

### Storage limits

[Conversation storage](backend/storage.py) syncs a temporary JSON file in the destination directory before atomic replacement. A failed write or replacement preserves the previous file; directory metadata is not explicitly synced. This is a **single-writer** contract, not a lock, compare-and-swap or power-loss durability guarantee. The async helpers neither persist receipts nor coordinate concurrent admission; multi-writer serialization and durable receipt handling are not implemented here.

Provider-free fixtures: [packet helpers](tests/test_council_packets.py), [atomic storage](tests/test_storage_atomic.py).
