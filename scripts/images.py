#!/usr/bin/env python3
"""Generate an image with a campaign media model, through the GoModel gateway.

Why passthrough and not /v1/images/generations: GoModel's image endpoints speak
OpenAI's request shape, and GMI's media API does not (it wraps the model's own
arguments in a "payload" object and answers with its own job envelope). GoModel
documents that such providers are reached through /p/{provider}/{endpoint},
which appends everything after the provider name onto that provider's base_url.
The gateway still authenticates, rate-limits, meters and audits the call, so the
one place that knows your keys stays the gateway.

Everything here is read out of sync_config.py: the provider's base_url, its key
env var, its hardcoded model list and its campaign expiry. Add a media entry
there and this command can use it without a code change.

Examples:
  uv run llmfisher image --list
  uv run llmfisher image "a lighthouse at dawn, watercolour"
  uv run llmfisher image --size 1920x1080 --out sea.png "..."
  uv run llmfisher image --reference https://example.com/ref.png "..."
  uv run llmfisher image --direct "..."      # skip the gateway, call GMI itself
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import requests

# Domain modules use flat imports (see cli.py); make that work when run directly.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from providers import (  # noqa: E402
    campaign_days_left,
    get_hardcoded_models,
    resolve_provider,
    resolve_all_providers,
)
from sync_config import PROVIDERS  # noqa: E402

# GMI's requestqueue reports these; anything else is treated as still running.
TERMINAL_OK = "success"
TERMINAL_BAD = {"failed", "cancelled"}

DEFAULT_GATEWAY = os.environ.get("GOMODEL_BASE_URL", "http://localhost:8080")


def media_providers() -> Dict[str, Dict[str, Any]]:
    """sync_config.py entries marked "media", still inside their campaign window.

    Uses the same resolver as the sync, so an expired campaign is invisible here
    too — one source of truth for what is on offer right now.
    """
    resolved = resolve_all_providers()
    return {name: resolved[name] for name in resolved if resolved[name].get("is_media")}


def build_request(model_id: str, prompt: str, size: Optional[str] = None,
                  seed: Optional[int] = None,
                  references: Optional[List[str]] = None) -> Dict[str, Any]:
    """GMI's native body: the model's own arguments live under "payload"."""
    payload: Dict[str, Any] = {"prompt": prompt}
    if size:
        payload["size"] = size
    if references:
        # The API accepts up to 5 reference image URLs; a single one may be a
        # bare string, several must be a list — keep that shape explicit.
        payload["image"] = references[0] if len(references) == 1 else references
    if seed:
        payload["seed"] = seed
    return {"model": model_id, "payload": payload}


def endpoint_for(prov: Dict[str, Any], gateway: Optional[str],
                 direct: bool, suffix: str) -> str:
    """Where a request goes: gateway passthrough, or the provider itself.

    The passthrough form is what makes this work at all: GoModel puts
    {gateway}/p/{provider}/{suffix} onto the provider's configured base_url.
    """
    base = str(prov["probe_url"]).rstrip("/")
    if direct:
        return f"{base}/{suffix}"
    return f"{gateway.rstrip('/')}/p/{prov['name']}/{suffix}"


def headers_for(prov: Dict[str, Any], gateway: Optional[str], direct: bool) -> Dict[str, str]:
    """The gateway wants its own master key; --direct wants the provider key."""
    if direct:
        key = os.getenv(prov["key_env"], "")
        missing = f"{prov['key_env']} is not set"
    else:
        key = os.getenv("GOMODEL_MASTER_KEY", "")
        missing = "GOMODEL_MASTER_KEY is not set"
    if not key:
        raise SystemExit(f"error: {missing}")
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def outcome_url(reply: Dict[str, Any]) -> Optional[str]:
    """First image URL in a GMI reply, or None."""
    for media in (reply.get("outcome") or {}).get("media_urls") or []:
        if media.get("url"):
            return media["url"]
    return None


def generate(prov: Dict[str, Any], model_id: str, prompt: str, *,
             size: Optional[str], seed: Optional[int],
             references: List[str], gateway: Optional[str], direct: bool,
             timeout: int, poll_interval: int = 5) -> Dict[str, Any]:
    """Submit, wait out the generation, return the terminal reply.

    GMI's image calls block until the picture is ready (10-60s), so the submit
    usually returns a terminal status outright. Polling is kept because the same
    API is documented as async for other models, and a queued answer here would
    otherwise be reported as a failure.
    """
    body = build_request(model_id, prompt, size=size, seed=seed, references=references)
    hdrs = headers_for(prov, gateway, direct)
    url = endpoint_for(prov, gateway, direct, "requests")

    deadline = time.monotonic() + timeout
    r = requests.post(url, headers=hdrs, data=json.dumps(body), timeout=timeout)
    if r.status_code >= 400:
        raise SystemExit(f"error: {r.status_code} from {url}\n{r.text.strip()[:500]}")
    reply = r.json()

    while reply.get("status") not in (TERMINAL_OK, *TERMINAL_BAD):
        request_id = reply.get("request_id")
        if not request_id:
            raise SystemExit(f"error: no request_id in reply: {reply}")
        remaining = int(deadline - time.monotonic())
        if remaining <= 0:
            raise SystemExit(f"error: still {reply.get('status')} after {timeout}s")
        time.sleep(min(poll_interval, remaining))
        pr = requests.get(endpoint_for(prov, gateway, direct, f"requests/{request_id}"),
                          headers=hdrs, timeout=min(30, remaining))
        reply = pr.json()
    return reply


def save(url: str, dest: str, timeout: int = 60) -> str:
    """Download the generated image to dest (expanded, parent created)."""
    dest = os.path.expanduser(dest)
    os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
    r = requests.get(url, timeout=timeout, stream=True)
    r.raise_for_status()
    with open(dest, "wb") as fh:
        for chunk in r.iter_content(1 << 14):
            fh.write(chunk)
    return dest


def choose(args: argparse.Namespace, available: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if not available:
        raise SystemExit('error: no live media providers. Add one to '
                         'sync_config.py with "media": True (see the campaign block).')
    if args.provider:
        if args.provider not in available:
            raise SystemExit(f"error: '{args.provider}' is not a live media provider "
                             f"(have: {', '.join(sorted(available))})")
        return available[args.provider]
    return available[sorted(available)[0]]


def pick_model(prov: Dict[str, Any], args: argparse.Namespace) -> str:
    models = get_hardcoded_models(prov["name"]) or []
    ids = [m["id"] for m in models]
    if args.model:
        if ids and args.model not in ids:
            raise SystemExit(f"error: {prov['name']} declares {ids}, not '{args.model}'")
        return args.model
    if not ids:
        raise SystemExit(f"error: {prov['name']} has no hardcoded models to pick from")
    return ids[0]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="llmfisher image",
        description=__doc__.splitlines()[0],
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("prompt", nargs="?", help="text description of the image")
    p.add_argument("--list", action="store_true", help="show live media providers and exit")
    p.add_argument("--provider", help="media provider name (default: the only/first one)")
    p.add_argument("--model", help="model id (default: the provider's first model)")
    p.add_argument("--size", help="exact output size, e.g. 1920x1080 (default: model's Auto)")
    p.add_argument("--seed", type=int, help="reproduce a result with the same prompt+size")
    p.add_argument("--reference", action="append", default=[], metavar="URL",
                   help="reference image URL, repeatable (up to 5)")
    p.add_argument("--out", help="output file (default: hy-image-<timestamp>.png)")
    p.add_argument("--gateway", default=DEFAULT_GATEWAY,
                   help=f"GoModel base URL (default: $GOMODEL_BASE_URL or {DEFAULT_GATEWAY})")
    p.add_argument("--direct", action="store_true",
                   help="call the provider straight instead of through the gateway")
    p.add_argument("--timeout", type=int, default=180,
                   help="seconds to wait for the generation (default: 180)")
    p.add_argument("--json", action="store_true", help="print the raw provider reply too")
    args = p.parse_args(argv)
    if not args.list and not args.prompt:
        p.error("a prompt is required (or use --list)")
    return args


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    available = media_providers()

    if args.list:
        if not available:
            print("No live media providers (every campaign has expired or none is configured).")
            return
        for name, prov in sorted(available.items()):
            left = campaign_days_left(prov)
            until = f"expires {prov['expires']}" + (f" ({left} day(s) left)" if left is not None else "")
            print(f"{name}  {prov.get('campaign') or 'media'}")
            print(f"  {until}; key from ${prov['key_env']}")
            for model in get_hardcoded_models(name) or []:
                print(f"  model {model['id']}: {model.get('description', '')[:100]}")
        return

    prov = choose(args, available)
    model_id = pick_model(prov, args)
    dest = args.out or f"hy-image-{int(time.time())}.png"

    where = prov["probe_url"] if args.direct else f"{args.gateway} → /p/{prov['name']}/"
    print(f"{prov['name']}/{model_id} via {where}")
    reply = generate(prov, model_id, args.prompt, size=args.size, seed=args.seed,
                     references=args.reference, gateway=args.gateway,
                     direct=args.direct, timeout=args.timeout)

    if args.json:
        print(json.dumps(reply, indent=2))
    if reply.get("status") != TERMINAL_OK:
        raise SystemExit(f"error: {reply.get('status')}: "
                         f"{json.dumps(reply.get('logs') or reply)[:400]}")

    url = outcome_url(reply)
    if not url:
        raise SystemExit(f"error: reply had no image url: {json.dumps(reply)[:400]}")
    path = save(url, dest)
    print(f"saved {path}  ({os.path.getsize(path)} bytes)")
    print(f"hosted  {url}")


if __name__ == "__main__":
    main()
