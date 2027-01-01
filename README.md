# LLM Router

A small, production-oriented OpenAI-compatible LLM router and proxy built with FastAPI and httpx. It routes each request across multiple providers, rotates comma-separated API keys per provider, cools down rate-limited keys, and falls back automatically.

State is in memory only: no database, no Redis, and no SDKs for individual providers. One shared `httpx.AsyncClient` and a single Uvicorn worker keep the footprint low (typically about 30–60 MB RSS depending on Python version and load).

## Files

| File | Purpose |
| --- | --- |
| `router.py` | FastAPI application: auth, routing, rotation, fallback, streaming, models, health |
| `requirements.txt` | Python dependencies |
| `.env.example` | Template for every environment variable (no real keys) |
| `.gitignore` | Keeps `.env`, virtual environments, and bytecode out of Git |
| `README.md` | Setup, API usage, Git workflow, and VPS deployment |

## Requirements

- Python 3.10 or newer
- At least one provider API key
- A strong `ROUTER_API_KEY` for clients of this router

## 1. Local Setup

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env`:

```dotenv
ROUTER_API_KEY=replace-with-a-long-random-secret
GROQ_API_KEYS=gsk_key_one,gsk_key_two
GEMINI_API_KEYS=gemini_key_one
```

Generate a router key with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Start the server from the directory containing `router.py`:

```bash
uvicorn router:app --host 0.0.0.0 --port 4000 --workers 1
```

Keep `--workers 1`. Key rotation, cooldowns, and the shared HTTP client are per process, so multiple workers would give each client a different view of router state.

The server refuses to start if `ROUTER_API_KEY` is empty. If no provider keys are set, it starts with `"status": "degraded"` on `/health` and returns HTTP 503 for chat completions.

## 2. API Usage

Point any OpenAI-compatible client at `http://localhost:4000/v1` and use `ROUTER_API_KEY` as its API key.

```bash
# Public liveness and provider summary
curl http://127.0.0.1:4000/health

# Authenticated model list
curl http://127.0.0.1:4000/v1/models \
  -H "Authorization: Bearer $ROUTER_API_KEY"

# Non-streaming chat
curl http://127.0.0.1:4000/v1/chat/completions \
  -H "Authorization: Bearer $ROUTER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Say hello in five words."}]}'

# Streaming chat (SSE)
curl -N http://127.0.0.1:4000/v1/chat/completions \
  -H "Authorization: Bearer $ROUTER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","stream":true,"messages":[{"role":"user","content":"Count to five."}]}'
```

Endpoints:

| Method | Path | Auth | Notes |
| --- | --- | --- | --- |
| `GET` | `/health` | Public | `status`, `active_providers`, `key_counts`, `cooldown_count` |
| `GET` | `/v1/models` | Bearer | `auto` plus `<provider>/<default_model>` for each active provider |
| `POST` | `/v1/chat/completions` | Bearer | Streaming, non-streaming, and tool calling |

Successful responses include `X-Router-Provider: <provider>`. It is exposed through CORS for browser clients. Request bodies are limited to 32 MiB.

### Routing rules

- `model: "auto"` (also the default if `model` is omitted) tries active providers in priority order and uses each provider's default model.
- `model: "<provider>/<model_name>"` tries that provider with that exact model first, then falls back through the other active providers using their defaults. Only the first `/` separates provider from model, so IDs such as `openrouter/meta-llama/llama-3.3-70b-instruct:free` work.
- Any other unprefixed model string is treated like `auto`.
- All other payload fields (`messages`, `tools`, `tool_choice`, `temperature`, `max_tokens`, `response_format`, etc.) are forwarded unchanged, except `model`.

Provider names and defaults, in priority order:

| Provider name | Key variable | Default model | Chat endpoint |
| --- | --- | --- | --- |
| `groq` | `GROQ_API_KEYS` | `llama-3.3-70b-versatile` | `https://api.groq.com/openai/v1/chat/completions` |
| `cerebras` | `CEREBRAS_API_KEYS` | `llama-3.3-70b` | `https://api.cerebras.ai/v1/chat/completions` |
| `gemini` | `GEMINI_API_KEYS` | `gemini-2.5-flash` | `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions` |
| `sambanova` | `SAMBANOVA_API_KEYS` | `Meta-Llama-3.3-70B-Instruct` | `https://api.sambanova.ai/v1/chat/completions` |
| `openrouter` | `OPENROUTER_API_KEYS` | `meta-llama/llama-3.3-70b-instruct:free` | `https://openrouter.ai/api/v1/chat/completions` |
| `github` | `GITHUB_API_KEYS` | `gpt-4o-mini` | `https://models.inference.ai.azure.com/chat/completions` |
| `mistral` | `MISTRAL_API_KEYS` | `mistral-small-latest` | `https://api.mistral.ai/v1/chat/completions` |
| `nvidia` | `NVIDIA_API_KEYS` | `meta/llama-3.3-70b-instruct` | `https://integrate.api.nvidia.com/v1/chat/completions` |
| `tokenharbor` | `TOKENHARBOR_API_KEYS` | `deepseek-v4.1-flash:free` | `TOKENHARBOR_BASE_URL` (default `https://tokenharbor.ai/v1`) |
| `clod` | `CLOD_API_KEYS` | `clod/gemma-4-31b-it` | `CLOD_BASE_URL` (default `https://api.clod.io/v1`) |
| `pollinations` | `POLLINATIONS_API_KEYS` | `openai` | `POLLINATIONS_BASE_URL` (default `https://gen.pollinations.ai/v1`) |

For the last three providers, a base URL has `/chat/completions` appended when needed. To use another model, request it explicitly, for example `pollinations/openai/gpt-5.4-nano`. `/v1/models` returns `clod/clod/gemma-4-31b-it` and `tokenharbor/deepseek-v4.1-flash:free`; the first segment is always the router's provider name and the rest is the exact upstream model ID.

### Rotation, cooldowns, and fallback

- Each provider gets one `itertools.cycle` over its keys. A request starts at the next key in that cycle and tries each remaining key at most once.
- HTTP `429`, `401`, `403`, `5xx`, timeouts, and connection errors move to the next key, then to the next provider.
- Other `4xx` responses skip the rest of that provider's keys but still allow fallback to another provider. If every provider rejects the request, the last rejection is returned in OpenAI error format.
- After a `429`, the key is skipped for `KEY_COOLDOWN_SECONDS` (default 60). A valid positive `Retry-After` overrides that duration, capped at 900 seconds. Set `KEY_COOLDOWN_SECONDS=0` to disable cooldowns.
- If all keys are cooling down, the router returns HTTP 429 with `Retry-After`. If providers fail upstream, the router returns 502 (or 504 for a timeout) rather than forwarding an upstream 401 that could be mistaken for an invalid router key.
- Streaming begins only after a provider returns a 2xx response. A mid-stream network failure emits an SSE error event and ends the stream; the upstream connection is always closed in a `finally` block.

## 3. Git Workflow

`.env` is ignored by Git. Only `.env.example` belongs in the repository.

```bash
git init
git add .
git status                 # confirm .env is not listed
git commit -m "Initial LLM router"
git branch -M main
git remote add origin git@github.com:<your-user>/llm-router.git
git push -u origin main
```

After changing code or `.env.example`, run `git status`, commit the intended files, and push. Rotate any key immediately if it is ever committed or pasted into a shared log.

## 4. Ubuntu VPS Deployment with systemd

These steps assume a fresh Ubuntu 22.04/24.04 server and the project copied or cloned to `/opt/llm-router`.

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git

# Dedicated, unprivileged service account
sudo useradd --system --create-home --home-dir /opt/llm-router --shell /usr/sbin/nologin llmrouter
sudo mkdir -p /opt/llm-router
sudo chown -R llmrouter:llmrouter /opt/llm-router

# Put router.py, requirements.txt, and .env.example in /opt/llm-router as llmrouter
sudo -u llmrouter git clone <your-repository-url> /opt/llm-router

sudo -u llmrouter python3 -m venv /opt/llm-router/venv
sudo -u llmrouter /opt/llm-router/venv/bin/pip install --upgrade pip
sudo -u llmrouter /opt/llm-router/venv/bin/pip install -r /opt/llm-router/requirements.txt
sudo -u llmrouter cp /opt/llm-router/.env.example /opt/llm-router/.env
sudo -u llmrouter nano /opt/llm-router/.env
sudo chmod 600 /opt/llm-router/.env
```

If the clone destination is not empty because `/opt/llm-router` already exists, clone into a temporary directory and copy the files instead.

Create `/etc/systemd/system/llm-router.service`:

```ini
[Unit]
Description=OpenAI-compatible LLM Router
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=llmrouter
Group=llmrouter
WorkingDirectory=/opt/llm-router
EnvironmentFile=/opt/llm-router/.env
ExecStart=/opt/llm-router/venv/bin/uvicorn router:app --host 0.0.0.0 --port 4000 --workers 1
Restart=on-failure
RestartSec=3
TimeoutStopSec=20
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true

[Install]
WantedBy=multi-user.target
```

Enable and check it:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now llm-router
sudo systemctl status llm-router
curl http://127.0.0.1:4000/health
journalctl -u llm-router -f
```

Open the port only as widely as needed:

```bash
sudo ufw allow OpenSSH
sudo ufw allow 4000/tcp
sudo ufw enable
```

On Oracle Cloud, also add an ingress rule for TCP port 4000 to the instance's VCN security list or network security group. Provider keys stay on the server and are sent only to upstream providers over HTTPS, but clients send `ROUTER_API_KEY` and prompts to this port. For internet-facing use, put the router behind an HTTPS reverse proxy (for example Nginx or Caddy) on 443 and restrict direct access to 4000.

Redeploy after a code change:

```bash
sudo -u llmrouter git -C /opt/llm-router pull
sudo -u llmrouter /opt/llm-router/venv/bin/pip install -r /opt/llm-router/requirements.txt
sudo systemctl restart llm-router
```
