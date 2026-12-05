"""
Phase 1: AI API testing agent.

Reads an OpenAPI spec, picks one endpoint, and lets an LLM design and run
test scenarios through a guarded `call_api` tool. Prints a console report.

Usage:
  python agent.py --spec https://petstore3.swagger.io/api/v3/openapi.json \
                  --base-url https://petstore3.swagger.io/api/v3 \
                  --method GET --path "/pet/{petId}" --out report.json
"""
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field

import httpx
import yaml
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MAX_CALLS = 15  # hard cap on HTTP calls per run
MAX_TURNS = 14  # hard cap on LLM round trips
HTTP_METHODS = {"get", "post", "put", "delete", "patch"}


# ----------------------------------------------------------------- spec parsing
def load_spec(source: str) -> dict:
    if source.startswith(("http://", "https://")):
        text = httpx.get(source, timeout=30, follow_redirects=True).text
    else:
        with open(source, encoding="utf-8") as f:
            text = f.read()
    return yaml.safe_load(text)  # YAML is a superset of JSON


def resolve(spec: dict, node, depth: int = 0):
    """Inline $ref pointers so the LLM sees full schemas. Depth-limited for cycles."""
    if isinstance(node, dict):
        if "$ref" in node:
            if depth > 6:
                return {"note": "schema nesting too deep, truncated"}
            target = spec
            for part in node["$ref"].lstrip("#/").split("/"):
                target = target[part]
            return resolve(spec, target, depth + 1)
        return {k: resolve(spec, v, depth) for k, v in node.items()}
    if isinstance(node, list):
        return [resolve(spec, v, depth) for v in node]
    return node


def _segments(path: str) -> list[str]:
    return [s for s in path.split("/") if s != ""]


def find_operation(spec: dict, method: str, path: str):
    """Match a concrete path (e.g. /pet/1) to a spec template (/pet/{petId}).
    Prefers the template with the fewest parameter segments."""
    want = _segments(path)
    candidates = []
    for template, item in spec.get("paths", {}).items():
        op = item.get(method.lower())
        if not op:
            continue
        have = _segments(template)
        if len(have) != len(want):
            continue
        params = 0
        ok = True
        for h, w in zip(have, want):
            if h.startswith("{") and h.endswith("}"):
                params += 1  # any non-empty segment matches
            elif h != w:
                ok = False
                break
        if ok:
            candidates.append((params, template, op))
    if not candidates:
        return None
    candidates.sort(key=lambda c: c[0])
    return candidates[0][1], candidates[0][2]


def list_endpoints(spec: dict) -> list[str]:
    out = []
    for path, item in spec.get("paths", {}).items():
        for m in item:
            if m in HTTP_METHODS:
                out.append(f"{m.upper()} {path}")
    return out


# ------------------------------------------------------------------ tool: call_api
@dataclass
class Ctx:
    spec: dict
    base_url: str
    calls: int = 0
    log: list = field(default_factory=list)


def execute_call(ctx: Ctx, method: str, path: str, query=None, body=None) -> dict:
    """Guarded HTTP executor. The LLM never talks to the network directly."""
    if ctx.calls >= MAX_CALLS:
        return {"error": f"call limit of {MAX_CALLS} reached; write your final report now"}
    method = (method or "").upper()
    if not path or not path.startswith("/") or "?" in path:
        return {"error": "path must start with '/' and must not contain '?'; use the query argument"}
    match = find_operation(ctx.spec, method, path)
    if not match:
        return {"error": f"{method} {path} does not match any operation in the spec"}
    template, op = match
    ctx.calls += 1
    start = time.time()
    try:
        r = httpx.request(
            method,
            ctx.base_url.rstrip("/") + path,
            params=query or None,
            json=body if body is not None else None,
            timeout=20,
        )
        documented = list(op.get("responses", {}).keys())
        status_documented = str(r.status_code) in documented or "default" in documented
        text = r.text
        result = {
            "status": r.status_code,
            "documented_status": status_documented,
            "documented_statuses": documented,
            "elapsed_ms": int((time.time() - start) * 1000),
            "body": text[:1500] + ("...[truncated]" if len(text) > 1500 else ""),
        }
    except httpx.HTTPError as e:
        result = {"error": f"network error: {e}"}
    ctx.log.append(
        {"method": method, "path": path, "template": template, "query": query, "body": body, "result": result}
    )
    return result


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "call_api",
            "description": "Send one HTTP request to the API under test. Path must match an operation in the spec.",
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE", "PATCH"]},
                    "path": {"type": "string", "description": "Concrete path, e.g. /pet/1 (no query string)"},
                    "query": {"type": "object", "description": "Query parameters"},
                    "body": {"type": "object", "description": "JSON request body"},
                },
                "required": ["method", "path"],
            },
        },
    }
]

SYSTEM = """You are an API testing agent. You get ONE target endpoint from an OpenAPI spec.
Design 4-6 test scenarios (happy path, invalid input, missing required field, boundary value,
not-found or unauthorized where relevant) and execute each with the call_api tool.

Rules:
- Use only call_api. Never invent endpoints; only paths in the spec work.
- If the target needs data that may not exist, create it first using one of the related endpoints listed.
- After each call, compare the result with the spec: is the status documented? does the body match the schema?
- Do not repeat equivalent scenarios. Keep the total number of calls small.
- Finish with a plain-text report, one line per scenario:
  PASS|FAIL|SUSPECT | METHOD path | status | one-sentence reason."""


# ----------------------------------------------------------------------- LLM loop
def chat_with_retry(client: OpenAI, **kwargs):
    for attempt in range(4):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as e:  # free tiers rate-limit; back off and retry
            if attempt == 3 or "429" not in str(e):
                raise
            wait = 5 * (attempt + 1)
            print(f"  rate limited, waiting {wait}s...", file=sys.stderr)
            time.sleep(wait)


def run_agent(client, model: str, spec: dict, base_url: str, method: str, path: str):
    match = find_operation(spec, method, path)
    if not match:
        sys.exit(f"{method} {path} not found in spec. Available:\n  " + "\n  ".join(list_endpoints(spec)))
    template, op = match
    target = resolve(spec, {"method": method.upper(), "path": template, **op})
    related = [e for e in list_endpoints(spec) if e != f"{method.upper()} {template}"]

    messages = [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": "Target endpoint (resolved spec):\n"
            + json.dumps(target, indent=2)[:6000]
            + "\n\nRelated endpoints you may call to set up data:\n"
            + "\n".join(related[:30]),
        },
    ]
    ctx = Ctx(spec=spec, base_url=base_url)
    final_text = ""

    for _ in range(MAX_TURNS):
        resp = chat_with_retry(client, model=model, messages=messages, tools=TOOLS)
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            final_text = msg.content or ""
            break
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
                result = execute_call(ctx, **args) if tc.function.name == "call_api" else {"error": "unknown tool"}
            except TypeError as e:
                result = {"error": f"bad arguments: {e}"}
            except json.JSONDecodeError:
                result = {"error": "arguments were not valid JSON"}
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})
    else:
        final_text = "(stopped: turn limit reached)"
    return ctx, final_text


def print_report(ctx: Ctx, final_text: str):
    print("\n=== Calls made ===")
    for i, c in enumerate(ctx.log, 1):
        r = c["result"]
        status = r.get("status", "ERR")
        flag = "" if r.get("documented_status", True) else "  <-- status not documented in spec"
        print(f"{i:>2}. {c['method']} {c['path']}  ->  {status}{flag}")
    print("\n=== Agent report ===")
    print(final_text)


def main():
    p = argparse.ArgumentParser(description="AI API testing agent (Phase 1)")
    p.add_argument("--spec", required=True, help="OpenAPI URL or file path")
    p.add_argument("--base-url", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--path", required=True, help="Spec path template, e.g. /pet/{petId}")
    p.add_argument("--out", help="Write JSON report to this file")
    a = p.parse_args()

    for var in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        if not os.getenv(var):
            sys.exit(f"Missing {var}. Copy .env.example to .env and fill it in.")
    client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ["LLM_BASE_URL"])

    spec = load_spec(a.spec)
    ctx, final_text = run_agent(client, os.environ["LLM_MODEL"], spec, a.base_url, a.method, a.path)
    print_report(ctx, final_text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"calls": ctx.log, "report": final_text}, f, indent=2)
        print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
