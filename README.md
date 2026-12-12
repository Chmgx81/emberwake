# emberwake — HN Tech Digest

A one-shot [Mistral Workflow](https://docs.mistral.ai/studio/workflows) that turns the
Hacker News front page into a personal tech-news digest: a curated email in your Gmail inbox
with a 1–2 minute podcast-style audio briefing attached.

Built for a solo student targeting a career in **AI / agent security**: the filter keeps only
tech-industry news — cybersecurity, AI & agent security, startups & funding, developer
tools, industry moves, and career opportunities (jobs, internships, gigs, hackathons,
especially remote-friendly ones) — and drops personal blogs, opinion essays, and politics.

## How it works

```
news.ycombinator.com front page (HTML)
        │  fetch-hn-front-page        (stdlib HTML parse, 30 stories)
        ▼
build-tech-digest               (mistral-large-latest, structured JSON,
        │                        categories + 1-2 sentence summaries)
        ▼
write-podcast-script            (200-260 word spoken script, ~1-2 min)
        │
        ▼
synthesize-podcast-audio        (voxtral-mini-tts-3-0 → MP3)
        │
        ▼
send-digest-email               (gmail connector, MP3 attached, sent from
                                  your own account — on_behalf_of run)
```

The workflow is **one-shot**: it has no schedule and no trigger. You start it manually in
Studio (or via the API) and it runs once.

## Run it

Managed deployment: **`hn-tech-digest-worker`** (hardened, on Mistral Cloud), serving this
repository's `vibe/hn-tech-digest-45fe05` branch (see [PR #1](pull/1)).

- **Studio**: [Workflows → hn-tech-digest → Start workflow](https://console.mistral.ai/build/workflows),
  input `{"recipient": "you@gmail.com"}`
- **API**: `POST /v1/workflows/hn-tech-digest/execute`

### Input

| Field       | Default                | Meaning                                  |
| ----------- | ---------------------- | ---------------------------------------- |
| `recipient` | `rootmaze0x@gmail.com` | Where the digest email is sent          |
| `max_items` | `30`                   | Front-page stories to consider          |
| `voice_id`  | `gb_jane_neutral`      | Voxtral TTS preset voice for the audio   |
| `model`     | `mistral-large-latest` | LLM for filtering and script writing     |

Because the workflow is `on_behalf_of=True` on a hardened deployment, the Gmail send uses
**your** connector credentials — the digest arrives from your own address.

## Develop locally

```bash
uv sync --all-packages --group dev
cd apps/worker && uv run --all-packages pytest tests -q   # 8 tests
cd ../.. && bunx nx run worker:semgrep                    # workflow lint rules
```

Stack: `mistralai-workflows` (Temporal-based durable execution), `mistralai` plugin
(chat + TTS + connectors), httpx for the front-page fetch. The OTel family is pinned to
1.45.x/0.66b3 in the root `pyproject.toml` because `mistralai-workflows` imports
`LoggingHandler` from `opentelemetry.sdk._logs`, removed in otel-sdk 1.46.0.

## Deploy

Managed deployments build from this repo (Mistral GitHub App must be installed on it):

```python
client.workflows.deployments.create_deployment(
    name="hn-tech-digest-worker",
    spec={
        "github_url": "https://github.com/Chmgx81/emberwake",
        "revision": "<pushed-commit-sha>",
        "backend_spec": {"type": "mistral_cloud", "dockerfile_path": "deploy/docker/Dockerfile.worker"},
    },
)
```

`hardened=True` is required for the on-behalf-of Gmail credentials.

## Notes

- Managed-worker egress blocks `hacker-news.firebaseio.com` and `hn.algolia.com`, so the
  front page is read from `news.ycombinator.com` HTML directly.
- The email activity runs with `retry_policy_max_attempts=1` so a retry can never send a
  duplicate digest.
