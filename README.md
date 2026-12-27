# PDF Chat: AI Chatbot for Your PDF Documents

Upload PDFs, ask questions in plain language, and get answers drawn from your documents, with the source file and page numbers under each one.

## Project overview

PDF Chat is a Retrieval-Augmented Generation (RAG) application. A FastAPI backend extracts text from each PDF, splits it into chunks, embeds them locally with a HuggingFace model and stores them in a FAISS index. For each question it retrieves the most relevant chunks and asks a Google Gemini model to answer using only those passages. The frontend is plain HTML, CSS and JavaScript with no build step.

## Features

- Drag-and-drop or file-picker upload of one or more PDFs, with status per file
- Answers limited to your documents; says so when the information isn't there
- Source filename and page numbers under each answer
- Follow-up questions that understand the earlier conversation
- ChatGPT-style responsive interface with dark mode and a mobile document drawer
- Loading animation, error notifications, retry and clear chat
- A private workspace per browser session: separate index, files and history
- Embeddings computed locally; only your question, recent history and retrieved passages go to Google's Gemini API
- Production mode with rate limits, quotas, security headers, health checks and a Docker image

## Technology stack

| Layer | Technology |
|---|---|
| Backend | Python 3.10+, FastAPI, Uvicorn, Pydantic |
| Orchestration | LangChain |
| Embeddings | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` |
| Vector search | FAISS (CPU) |
| LLM | Google Gemini (`gemini-3.8-flash` by default) |
| PDF parsing | pypdf |
| Frontend | HTML, CSS, vanilla JavaScript (Fetch API) |
| Tests | pytest |

## Architecture and workflow

```mermaid
flowchart TD
    UI[Browser UI] -->|X-Session-ID| API[FastAPI]
    subgraph Indexing
        API -->|POST /upload| EX[Extract text per page]
        EX --> CH[Split into chunks]
        CH --> EM[Embed locally]
        EM --> FA[(FAISS index per session)]
    end
    subgraph Answering
        API -->|POST /chat| RW[Rewrite follow-up using history]
        RW --> SE[Semantic search]
        FA --> SE
        SE --> LLM[Gemini]
        LLM --> ANS[Answer + file and pages]
    end
    ANS --> UI
```

1. **Upload:** the file is validated (PDF header, size, encryption) and stored under a generated name.
2. **Extraction:** text is read page by page. Pages without text are reported.
3. **Chunking:** text is split into overlapping chunks (1000 characters, 200 overlap) that keep their filename and page number.
4. **Indexing:** chunks are embedded in batches and saved to the session's FAISS index.
5. **Question:** a follow-up is first rewritten as a standalone question.
6. **Search:** the 4 closest chunks are retrieved.
7. **Answer:** the LLM answers from those chunks only and reports which it used; those become the sources.

## Project folder structure

```
pdf-chatbot/
├── app/
│   ├── main.py            # App factory, error handling, serves the frontend
│   ├── config.py          # Settings from .env
│   ├── container.py       # Wires services together
│   ├── dependencies.py    # Session header and workspace
│   ├── schemas.py         # Request and response models
│   ├── routes/            # upload, documents, chat, session, health
│   ├── services/          # PDF, chunking, embeddings, FAISS, RAG, memory
│   └── utils/             # Errors, logging, file validation
├── frontend/              # index.html, style.css, script.js, config.js
├── scripts/smoke_test.py  # Checks a running deployment
├── tests/                 # Test suite (no network or API key needed)
├── docs/screenshots/
├── uploads/               # Your PDFs (ignored by Git)
├── vectorstore/           # FAISS indexes (ignored by Git)
├── .env.example
├── Dockerfile, start.sh   # Production image
├── render.yaml            # Render Blueprint (free plan)
├── render.paid.yaml       # Render Blueprint (paid, saved uploads)
├── requirements-free.txt  # Dependencies for free hosting
├── requirements.txt       # Version ranges, for development
├── requirements-prod.txt  # Exact versions, for the image
└── requirements-dev.txt
```

## Installation

You need Python 3.10 or newer, Git, and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/<your-username>/pdf-chatbot.git
cd pdf-chatbot
```

## Virtual environment setup

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Then install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first install is large because it includes PyTorch. On Linux without an NVIDIA GPU, run this **before** the command above to get the much smaller CPU build:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Environment variables

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

Open `.env` and set `GEMINI_API_KEY`. Never commit this file.

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | none | **Required** for answering |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Gemini model ID; models get retired, so check Google's list |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | If changed, clear `uploads/` and `vectorstore/` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1000 / 200 | Characters |
| `RETRIEVAL_K` | 4 | Chunks sent to the LLM |
| `MEMORY_MAX_TURNS` / `MEMORY_MAX_CHARS` | 6 / 6000 | Conversation memory limits |
| `MAX_UPLOAD_MB` | 20 | Per file |
| `CORS_ORIGINS` | `*` in development, none in production | Comma-separated origins of a separate frontend |
| `ENVIRONMENT` | `development` | `production` turns off API docs and refuses `*` origins |

All options are listed in `.env.example`.

## Running the backend

```bash
uvicorn app.main:app --reload
```

The API runs at http://127.0.0.1:8000, with interactive docs at http://127.0.0.1:8000/docs. The embedding model (about 90 MB) downloads on first start.

## Running the frontend

The backend serves the frontend, so just open **http://127.0.0.1:8000**. There is nothing else to build or start.

You can also open `frontend/index.html` directly from disk; it then calls `http://127.0.0.1:8000`, so the backend must be running. To host the frontend separately, see [Deployment](#separate-frontend-optional).

## API endpoints

Every endpoint except `/health` needs an `X-Session-ID` header: a random string of 32-64 letters, digits, `-` or `_`.

| Method | Path | Purpose |
|---|---|---|
| POST | `/upload` | Upload and process one PDF (multipart field `file`) |
| GET | `/documents` | List your documents |
| DELETE | `/documents/{document_id}` | Delete a document and its index data |
| POST | `/chat` | `{"question": "..."}` returns `{answer, sources, found}` |
| GET | `/chat/history` | Remembered conversation |
| DELETE | `/chat/{session_id}` | Clear your chat history |
| DELETE | `/session` | Delete everything stored for your session |
| GET | `/health` | Health check |

Example:

```bash
SESSION=$(python3 -c "import uuid; print(uuid.uuid4())")
curl -H "X-Session-ID: $SESSION" -F "file=@manual.pdf" http://127.0.0.1:8000/upload
curl -H "X-Session-ID: $SESSION" -H "Content-Type: application/json" \
     -d '{"question": "What is the warranty period?"}' http://127.0.0.1:8000/chat
```

Errors share one shape: `{"error": {"code": "...", "message": "..."}}`.

| Status | Meaning |
|---|---|
| 400 | Missing session header, or an invalid or password-protected PDF |
| 403 / 404 | Another session's history / unknown document |
| 409 | Duplicate upload, or the embedding model changed |
| 403 (`quota_exceeded`) / 507 | Too many documents / server storage full |
| 411 | POST without `Content-Length` |
| 413 / 415 | File or request too large / not a PDF |
| 422 | Invalid request, or a scanned or blank PDF |
| 429 | App or Gemini rate limit (see `Retry-After`) |
| 502 / 503 / 504 | Gemini error / not configured or index unavailable / timeout |

## Screenshots

*Captured from the app with a scripted stand-in for the language model and a sample document.*

| Desktop | Dark mode |
|---|---|
| ![Desktop chat view](docs/screenshots/desktop-chat.png) | ![Dark mode](docs/screenshots/dark-mode.png) |

<img src="docs/screenshots/mobile-chat.png" alt="Mobile view" width="300">

## Deployment

One service serves both the API and the frontend.

### Free hosting (Render free plan)

`render.yaml` deploys for free. Gemini creates the embeddings (`EMBEDDING_PROVIDER=gemini`), so there is no PyTorch and the app used about 250 MB in a local test.

1. Push the project to a GitHub repository.
2. Create a Render account, choose **New > Blueprint** and select the repository.
3. Enter `GEMINI_API_KEY` when asked, then apply. Check that the plan shown is **Free**.

Limits of the free setup:

- The server sleeps after 15 minutes without traffic, and the next visit takes about a minute.
- Uploaded files and chat history are erased whenever it sleeps, restarts or redeploys.
- PDFs are limited to 5 MB and 100 text passages, and 3 per browser.
- The whole document text is sent to Google for embedding, not just the passages used in an answer.

The sections below describe paid hosting with local embeddings and saved uploads, using the `Dockerfile`.

**Before you start (paid hosting)**

- **Memory:** plan for at least 1 GB, preferably 2 GB, for PyTorch and the embedding model.
- **Storage:** attach a disk or volume at `/app/data`. Without one, uploaded documents disappear on every redeploy.
- **One instance only:** chat memory and rate limits live in the server process.
- **Secrets:** enter `GEMINI_API_KEY` in the host's dashboard. Never put it in the repository.
- **Public access:** there is no login, so anyone with the URL can use your Gemini quota, within the rate limits.

### Render

1. Push the repository to GitHub.
2. In Render, choose **New > Blueprint** and select the repository. Set the Blueprint path to `render.paid.yaml`.
3. Enter `GEMINI_API_KEY` when asked, then apply.

That Blueprint creates a paid web service (`1c-2g`, 2 GB) with a 1 GB disk, so check the price before applying. Deploys of a service with a disk have a few seconds of downtime.

### Railway

1. In Railway, create a project with **Deploy from GitHub repo** and select the repository. It builds the `Dockerfile`.
2. Under **Variables**, add `GEMINI_API_KEY`.
3. Add a **Volume** to the service, mounted at `/app/data`.
4. In the service settings, set the **Healthcheck Path** to `/health/ready`.
5. Under **Networking**, generate a public domain.

### Separate frontend (optional)

Only needed if you don't want FastAPI to serve the pages. On Render, create a **Static Site** from the same repository:

- Publish directory: `frontend`
- Environment variable: `API_URL` = your backend URL
- Build command: `printf 'window.PDFCHAT_CONFIG={apiBase:"%s"};' "$API_URL" > frontend/config.js`

Then set `CORS_ORIGINS` on the backend to the static site's URL, for example `https://my-frontend.onrender.com`. Everything in `frontend/` is public, so never put keys there.

### Health checks

| Path | Use |
|---|---|
| `/health/live` | The process is running |
| `/health/ready` | Returns 200 only when storage is writable, the Gemini key is set and the model has loaded |
| `/health` | Details: version, model names, status |

Readiness doesn't call Gemini, so a wrong key only shows up when you ask a question.

### Verify the deployment

```bash
python scripts/smoke_test.py https://your-app.onrender.com
```

It uploads a tiny test PDF, asks Gemini about it, checks citations and session isolation, confirms private files aren't served, then deletes its data.

### Production settings

The image sets these; override any of them in the dashboard (`0` turns a limit off).

| Variable | Image default | Purpose |
|---|---|---|
| `RATE_LIMIT_CHAT_PER_MINUTE` | 20 | Questions per client IP |
| `RATE_LIMIT_UPLOAD_PER_MINUTE` | 10 | Uploads per client IP |
| `RATE_LIMIT_GLOBAL_PER_MINUTE` | 60 | Both together, all users |
| `TRUSTED_PROXY_HOPS` | 1 | Proxies in front of the app. If different users share one limit, try 2 |
| `MAX_DOCUMENTS_PER_SESSION` | 20 | Documents per browser |
| `MAX_STORAGE_MB` | 500 | All stored documents and indexes |

Keep `MAX_STORAGE_MB` below the disk size.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use a fake embedder and a stub LLM, so they run offline without an API key.

## Privacy and limitations

- **Free Gemini keys:** Google may use what you send on the unpaid tier to improve its products, and human reviewers may read it. Don't upload confidential documents unless your project has billing enabled. See the [Gemini API terms](https://ai.google.dev/gemini-api/terms).
- Session isolation is **not authentication**. Anyone who has a session ID can use that workspace. Add real logins before handling sensitive documents on a public server.
- Documents are stored unencrypted in `uploads/` and `vectorstore/`.
- Run a single server process: conversation memory lives in RAM and resets on restart.
- Scanned (image-only) PDFs aren't supported.

## Future improvements

- OCR for scanned PDFs
- Streaming answers
- User accounts and per-user storage quotas
- Persistent conversation history and multiple chats
- Click a source to preview the cited page
- Better retrieval (hybrid search and re-ranking)
- Replace the `langchain-community` FAISS wrapper, which is being retired
- Continuous integration
- Automatic deletion of old sessions' documents
- Shared storage and rate limiting, to run more than one instance
