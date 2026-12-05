# AI API Testing Agent

An agent that reads an OpenAPI spec, picks an endpoint, and uses an LLM with a guarded
`call_api` tool to design, run and report on test scenarios.

**Status:** Phase 1 (spec parsing, tool-calling loop, console report).

## Setup
```
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # fill in one provider (Gemini, Groq, GitHub Models or Ollama)
```

## Run
```
python agent.py --spec https://petstore3.swagger.io/api/v3/openapi.json \
  --base-url https://petstore3.swagger.io/api/v3 \
  --method GET --path "/pet/{petId}" --out report.json
```

## Design
- The LLM proposes scenarios; deterministic code executes calls and checks documented status codes.
- `call_api` only accepts paths that exist in the spec, with a hard cap on calls per run.
- Any OpenAI-compatible provider works via `.env` (hosted free tiers or local Ollama).

## Limitations
LLM verdicts can be wrong; Phase 2 adds schema validation, and Phase 3 measures accuracy against seeded bugs.
