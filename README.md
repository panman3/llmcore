# llmcore

Minimal LLM proxy for fast first-token UX using a small-model prefix and a large-model completion.

## Layout

```
.
├─ README.md
├─ LICENSE
├─ requirements.txt
├─ .env.example
├─ src/
│  └─ api.py
├─ examples/
│  └─ demo_client.py
└─ docs/
   └─ notes.md
```

## Quickstart

```bash
python -m venv .venv
. .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

cp .env.example .env
# Fill in API keys and base URLs in .env

python src/api.py
```

## Example client

```bash
python examples/demo_client.py
```

## Metrics

```bash
curl http://localhost:8000/metrics
```

## Configuration

All runtime settings are via environment variables (see `.env.example`).

## Notes

Design notes live at `docs/notes.md`.

## Git workflow

- Keep commits small and scoped; one intent per commit.
- Use descriptive subjects: `feat:`, `fix:`, `docs:`, `refactor:`.
- Prefer `main` as a protected branch; work on topic branches and merge via PR.
- Tag releases only after running the example client end-to-end.
