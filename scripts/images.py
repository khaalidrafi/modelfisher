#!/usr/bin/env python3
"""Draw an image — on the gateway's image endpoint, or through a passthrough.

Two routes, and the CLI picks by what the target *is*:

- A model the sync caught from a provider listing, or any `-image` virtual
  model, goes to `POST {gateway}/v1/images/generations` (GoModel docs,
  advanced/images-api). That is the documented image route: it routes by model
  through the same registry as chat, so virtual models, per-key access, budgets
  and rate limits all apply. It has no failover, guardrails or caching, and
  `stream: true` answers 400.
- A provider declared `"media": True` in sync_config.py — GMI's campaign — is
  reached through `{gateway}/p/{provider}/{suffix}` instead. Its own API does
  not speak OpenAI's request shape (it wraps the model's arguments in a
  "payload" object and answers with a job envelope), and the image endpoints
  forward OpenAI's body verbatim, so the passthrough is the only way in. GoModel
  still authenticates, rate-limits, meters and audits that call.

Everything is read out of the two files that already hold the truth:
`config/config.yaml` for the caught generators and their pools, and
`sync_config.py` for the media providers, their base_url, key env and campaign
expiry. Nothing here has to change when a new free image model is caught.

Examples:
  uv run modelfisher image --list
  uv run modelfisher image "a lighthouse at dawn, watercolour"
  uv run modelfisher image --target free-image "..."
  uv run modelfisher image --target gemini --size 1024x1536 "..."
  uv run modelfisher image --target gmi-image "..."             # the passthrough
  uv run modelfisher image --direct --target gmi-image "..."    # skip the gateway
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

# Domain modules use flat imports (see cli.py); make that work when run directly.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from providers import (  # noqa: E402
    IMAGE_SUFFIX,
    campaign_days_left,
    declared_image_models,
    get_hardcoded_models,
    image_drew,
    image_verdict,
    is_vm_excluded,
    load_cache,
    poolable_image_models,
    reply_image_url,
    resolve_all_providers,
    verdict_message,
)
from sync import (DEFAULT_CACHE, DEFAULT_CONFIG, load_config, gateway_root,  # noqa: E402
                  container_aware_gateway_url)

# GMI's requestqueue reports these; anything else is treated as still running.
TERMINAL_OK = "success"
TERMINAL_BAD = {"failed", "cancelled"}


def media_providers() -> Dict[str, Dict[str, Any]]:
    """sync_config.py entries marked "media", still inside their campaign window.

    Uses the same resolver as the sync, so an expired campaign is invisible here
    too — one source of truth for what is on offer right now.
    """
    resolved = resolve_all_providers()
    return {name: resolved[name] for name in resolved if resolved[name].get("is_media")}


# --------------------------------------------------------------------------- #
# The gateway route: /v1/images/generations
# --------------------------------------------------------------------------- #

def gateway_config() -> Dict[str, Any]:
    """config.yaml as written by the last sync — the list of what can draw."""
    return load_config(DEFAULT_CONFIG)


def gateway_targets(config: Dict[str, Any], cache: dict) -> Dict[str, str]:
    """{name: kind} for everything the image endpoint can serve, as a person
    would type it: `free-image`, `gemini-image`, `gemini/gemini-3-pro-image`.

    Two exclusions, and they answer different questions:

    - a media provider is absent because its `base_url` is its own job queue and
      /v1/images/generations forwards OpenAI's body verbatim, so naming it here
      would offer a route that cannot serve it (that one, and the client-only
      one, live in `providers.poolable_image_models`);
    - a generator with no draw on record is absent as a *model* name. The pools
      need no check: `build_image_vms` only ever writes a proven generator into
      one, so a pool's own targets are already the evidence.
    """
    images = poolable_image_models(config, cache)
    targets: Dict[str, str] = {}
    for vm in config.get("virtual_models") or []:
        source = str(vm.get("source", "")) if isinstance(vm, dict) else ""
        if source.endswith(IMAGE_SUFFIX) and (vm.get("targets") or []):
            targets[source] = "pool"
    for name in sorted(images):
        for mid in images[name]:
            targets[f"{name}/{mid}"] = "model"
    return targets


def unproven_reasons(config: Dict[str, Any], cache: dict) -> Dict[str, str]:
    """{`provider/model`: why this generator is in no pool} — the middle case
    between a typo and a working model.

    An empty image menu needs an explanation, not "run the sync": these models ARE
    caught and declared. What is missing is a picture. So each one carries what the
    gateway actually answered, in its own words, or the fact that nothing has asked
    yet. `providers.verify_image_models` is what asks (`--probe-images`).
    """
    reasons: Dict[str, str] = {}
    for name, mids in declared_image_models(config).items():
        if is_vm_excluded(name):
            continue                       # a passthrough media provider, not this route
        for mid in mids:
            if image_drew(cache, name, mid):
                continue
            verdict = image_verdict(cache, name, mid)
            reasons[f"{name}/{mid}"] = (
                "never drawn through this gateway" if verdict is None else
                f"HTTP {verdict.get('status')}: "
                f"{verdict_message(verdict.get('reason') or '')}")
    return reasons


def unproven_hint(config: Dict[str, Any], cache: dict, name: str) -> str:
    """A refusal that names the reason, or "" when the name really is a typo.

    `--target gemini/gemini-3-pro-image` answered "not a model the gateway offers"
    while the model sat declared in config.yaml — a false statement about the user's
    own config. The distinction matters: one needs a different command, the other a
    flag (`--probe-images`, which draws once and pools it if a picture comes back).
    """
    reason = unproven_reasons(config, cache).get(name)
    return "" if reason is None else f"\n  {name} — {reason}. Re-ask with " \
                                     f"`modelfisher sync --probe-images --ignore-cache`."


def choose_target(args: argparse.Namespace, config: Dict[str, Any],
                  media: Dict[str, Dict[str, Any]], cache: dict) -> Tuple[str, str]:
    """Decide what to draw with and by which route: (kind, name).

    Kinds are `pool` (an `-image` virtual model), `model` (`provider/id`) and
    `media` (a passthrough provider). With nothing named, an `-image` pool wins
    over a media provider: the documented endpoint, with the gateway's own
    allowlist, budgets and rate limits on it, beats a beta passthrough. With a
    name NAMED, a media provider wins its own name: see the comment below.
    """
    targets = gateway_targets(config, cache)
    pools = [name for name, kind in targets.items() if kind == "pool"]
    wanted = getattr(args, "target", None) or getattr(args, "provider", None)
    model = getattr(args, "model", None)

    if not wanted:
        if model:
            # A bare model id means nothing without its provider: naming one and
            # drawing from `free-image` anyway would be a command that lied.
            raise SystemExit(
                f"error: --model {model} needs the provider too. Use "
                f"--target <provider>/{model}, or --target <provider> for its "
                f"-image pool.")
        if "free" + IMAGE_SUFFIX in targets:
            return "pool", "free" + IMAGE_SUFFIX
        if pools:
            return "pool", sorted(pools)[0]
        if targets:
            name, _kind = sorted(targets.items())[0]
            return "model", name
        if media:
            return "media", sorted(media)[0]
        raise SystemExit('error: nothing to draw with. Run `modelfisher sync` to catch '
                         'image models, or add a media provider to sync_config.py '
                         'with "media": True.')

    # A declared media provider wins its own name before any pool can take it:
    # the pool would be sent to /v1/images/generations, which cannot serve that
    # provider at all (its base_url is its own job queue), so the name a person
    # types must keep meaning the route that actually works. `build_image_vms`
    # already refuses to name a pool after a provider; this is the same rule read
    # from the other side.
    if wanted in media:
        return "media", wanted
    # `--target gemini --model gemini-3-pro-image` names one model, and that
    # reading has to come before the bare-name ones below: a provider's name also
    # resolves (to its pool), so checking it first would silently ignore the
    # --model and draw from the whole pool.
    if model and wanted not in targets:
        composed = f"{wanted}/{model}"
        if composed in targets:
            return "model", composed
        raise SystemExit(
            f"error: '{composed}' is not a model the gateway offers for a "
            f"draw.{unproven_hint(config, cache, composed)} "
            f"{wanted} serves: "
            f"{', '.join(sorted(n for n in targets if n.startswith(wanted + '/'))) or 'nothing caught'}")
    if wanted in targets:
        return targets[wanted], wanted
    # A provider's own name means its image pool — the pool is exactly "the
    # generators of that provider", and it is the name to type.
    if wanted in (config.get("providers") or {}) and wanted + IMAGE_SUFFIX in targets:
        return "pool", wanted + IMAGE_SUFFIX
    unproven = unproven_reasons(config, cache)
    raise SystemExit(f"error: '{wanted}' cannot draw. Image pools: "
                     f"{', '.join(sorted(pools)) or 'none'}; models: "
                     f"{', '.join(sorted(n for n, k in targets.items() if k == 'model')) or 'none'}; "
                     f"media providers: {', '.join(sorted(media)) or 'none'}."
                     + (f"\n  {len(unproven)} declared generator(s) hold no pool because "
                        f"none of them drew a picture through this gateway — "
                        f"`modelfisher image --list` prints what each one answered."
                        if unproven else ""))


def generations_url(gateway: str) -> str:
    """The documented route — the gateway knows every provider's own URL."""
    return f"{str(gateway).rstrip('/')}/v1/images/generations"


def build_gateway_request(model: str, prompt: str, size: Optional[str] = None,
                          seed: Optional[int] = None,
                          references: Optional[List[str]] = None) -> Dict[str, Any]:
    """OpenAI's image body: `model` and `prompt` required, everything else the
    provider's own fields, forwarded verbatim by GoModel.

    An option that was not given is not sent at all — a null would reach the
    provider as a request to size or seed to nothing. No `stream`: the image
    endpoints answer 400 for it (docs, advanced/images-api).
    """
    body: Dict[str, Any] = {"model": model, "prompt": prompt}
    if size:
        body["size"] = size
    if seed is not None:
        body["seed"] = seed
    if references:
        # One reference may be a bare string, several must be a list — the same
        # shape rule the passthrough body keeps.
        body["image"] = references[0] if len(references) == 1 else references
    return body


def reply_json(resp: Any) -> Dict[str, Any]:
    """A response's JSON, or a named error instead of a traceback.

    A gateway behind a proxy answers a 200 with an HTML page often enough (a
    captive login, a bad-gateway splash that still returns 200) that
    `JSONDecodeError` is a report a user cannot act on.
    """
    try:
        return resp.json()
    except ValueError:
        raise SystemExit(f"error: {resp.status_code} from {resp.url} was not JSON: "
                         f"{resp.text.strip()[:300]}")


def send(method: str, url: str, **kwargs) -> Any:
    """One requests call, with a transport failure turned into a sentence.

    `--gateway` aimed at a port nothing listens on (the usual mistake inside
    `docker compose run`, where the host is `gomodel`, not `localhost`) is a
    report a person can act on, not a requests traceback.
    """
    try:
        return getattr(requests, method)(url, **kwargs)
    except requests.exceptions.RequestException as exc:
        report = " ".join(str(exc).splitlines())[:200]
        raise SystemExit(f"error: {method.upper()} {url} failed: "
                         f"{exc.__class__.__name__}: {report}")


def post_json(url: str, headers: Dict[str, str], body: Dict[str, Any],
              timeout: int) -> Dict[str, Any]:
    """One POST of JSON, answered as JSON, with the provider's error printed."""
    r = send("post", url, headers=headers, data=json.dumps(body), timeout=timeout)
    if r.status_code >= 400:
        raise SystemExit(f"error: {r.status_code} from {url}\n{r.text.strip()[:500]}")
    return reply_json(r)


def bearer_headers(api_key: str) -> Dict[str, str]:
    """Both routes are the same request contract: a Bearer key and JSON."""
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def target_path(dest: str) -> str:
    """Expand `dest` and make its parent, so a write never dies on a missing dir.

    `--out` is typed by a person, so the two shapes that used to raise a raw
    OSError are named instead: a directory (`~/Pictures/`) and a parent that is
    itself a file (`--out fox/out.png` after `--out fox` wrote a file there).
    """
    dest = os.path.expanduser(dest)
    if os.path.isdir(dest):
        raise SystemExit(f"error: --out '{dest}' is a directory; name a file inside it")
    parent = os.path.dirname(os.path.abspath(dest)) or "."
    if os.path.exists(parent) and not os.path.isdir(parent):
        raise SystemExit(f"error: --out '{dest}': '{parent}' is not a directory")
    os.makedirs(parent, exist_ok=True)
    return dest


def check_references(references: Optional[List[str]]) -> None:
    """A reference has to be a URL, on either route.

    Both bodies send the string to the provider, which fetches it; a local path
    is a file the provider cannot see, and GMI's passthrough used to accept one
    silently and answer with its own opaque failure days later.
    """
    for reference in references or []:
        if not str(reference).startswith(("http://", "https://")):
            raise SystemExit(
                f"error: '{reference}' is a local file. A picture that lives on this "
                f"disk goes to /v1/images/edits (multipart); both routes here send the "
                f"provider a URL it fetches itself.")


def draw_through_gateway(target: str, prompt: str, *, gateway: str, timeout: int,
                         out: Optional[str] = None, key: Optional[str] = None,
                         size: Optional[str] = None, seed: Optional[int] = None,
                         references: Optional[List[str]] = None,
                         show_reply: bool = False,
                         post: Optional[Any] = None) -> str:
    """Draw on /v1/images/generations and save it; returns the file path.

    `post` is injectable so the request shape can be tested without a gateway —
    the same reason `save` is separate.
    """
    send = post or post_json
    api_key = key if key is not None else os.getenv("GOMODEL_MASTER_KEY", "")
    if not api_key:
        raise SystemExit("error: GOMODEL_MASTER_KEY is not set")
    check_references(references)
    body = build_gateway_request(target, prompt, size=size, seed=seed,
                                 references=references or None)
    reply = send(generations_url(gateway), headers=bearer_headers(api_key),
                 body=body, timeout=timeout)

    if show_reply:
        print(json.dumps(reply, indent=2))
    url, b64 = reply_image_url(reply or {})
    if not url and not b64:
        raise SystemExit(f"error: reply had no image: {json.dumps(reply)[:400]}")
    dest = target_path(out or f"modelfisher-image-{int(time.time())}.png")
    if b64:
        # Inline bytes are written straight out: a gateway may hand back a
        # data URL that is only valid for this response.
        with open(dest, "wb") as fh:
            fh.write(base64.b64decode(b64))
    else:
        save(url, dest)
    return dest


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
    if seed is not None:
        # 0 is a seed: `if seed:` would drop exactly the value a person types to
        # ask for the default-free reproducible run, silently drawing instead.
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
    return bearer_headers(key)


def outcome_url(reply: Dict[str, Any]) -> Optional[str]:
    """First image URL in a GMI reply, or None."""
    return reply_image_url(reply)[0]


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
    check_references(references)
    body = build_request(model_id, prompt, size=size, seed=seed, references=references)
    hdrs = headers_for(prov, gateway, direct)
    url = endpoint_for(prov, gateway, direct, "requests")

    started = time.monotonic()
    deadline = started + timeout
    reply = post_json(url, hdrs, body, timeout)

    while reply.get("status") not in (TERMINAL_OK, *TERMINAL_BAD):
        request_id = reply.get("request_id")
        if not request_id:
            raise SystemExit(f"error: no request_id in reply: {reply}")
        remaining = int(deadline - time.monotonic())
        if remaining <= 0:
            # The submit is inside this budget, so saying "{timeout}s" here would
            # blame the polling for time the POST already spent.
            raise SystemExit(f"error: still {reply.get('status')} after "
                             f"{int(time.monotonic() - started)}s of the "
                             f"{timeout}s --timeout budget")
        time.sleep(min(poll_interval, remaining))
        pr = send("get", endpoint_for(prov, gateway, direct, f"requests/{request_id}"),
                  headers=hdrs, timeout=min(30, remaining))
        if pr.status_code >= 400:
            raise SystemExit(f"error: {pr.status_code} polling request {request_id}\n"
                             f"{pr.text.strip()[:500]}")
        reply = reply_json(pr)
    return reply


def save(url: str, dest: str, timeout: int = 60) -> str:
    """Download the generated image to dest (expanded, parent created)."""
    dest = target_path(dest)
    r = send("get", url, timeout=timeout, stream=True)
    if r.status_code >= 400:
        raise SystemExit(f"error: {r.status_code} downloading {url}\n"
                         f"{r.text.strip()[:300]}")
    try:
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(1 << 14):
                fh.write(chunk)
    except (OSError, requests.exceptions.RequestException) as exc:
        # A draw costs quota and takes a minute, so a failed write must hand back
        # the hosted URL rather than lose the picture in a traceback.
        raise SystemExit(f"error: '{dest}' could not be written "
                         f"({exc.__class__.__name__}) — the picture is still at {url}")
    return dest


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
        prog="modelfisher image",
        description=__doc__.splitlines()[0],
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("prompt", nargs="?", help="text description of the image")
    p.add_argument("--list", action="store_true",
                   help="show what can draw right now, and how, then exit")
    p.add_argument("--target",
                   help="an `-image` pool (free-image), a provider (gemini), or "
                        "one model (gemini/gemini-3-pro-image); default: free-image")
    p.add_argument("--provider",
                   help="an alias for --target, for a media provider "
                        "(gmi-image) or anything else --list prints)")
    p.add_argument("--model", help="model id, with --target/--provider")
    p.add_argument("--size", help="exact output size, e.g. 1024x1536 (default: provider's own)")
    p.add_argument("--seed", type=int, help="reproduce a result with the same prompt+size")
    p.add_argument("--reference", action="append", default=[], metavar="URL",
                   help="reference image URL, repeatable; both routes send a URL "
                        "the provider fetches (a local file needs /v1/images/edits)")
    p.add_argument("--out", help="output file (default: <target>-<timestamp>.png)")
    p.add_argument("--gateway", default=None,
                   help="GoModel base URL. Default: $GOMODEL_BASE_URL, else "
                        "http://localhost:8080 on the host and http://gomodel:8080 "
                        "inside `docker compose run`, where localhost is refused")
    p.add_argument("--direct", action="store_true",
                   help="call a media provider straight instead of through the gateway")
    p.add_argument("--timeout", type=int, default=180,
                   help="seconds to wait for the generation (default: 180)")
    p.add_argument("--json", action="store_true", help="print the raw reply too")
    args = p.parse_args(argv)
    # Resolved at parse time, not at import: which root is reachable depends on
    # the environment the command runs in, and a hand-typed
    # `--gateway http://localhost:8080` inside a container means the gateway on
    # this machine, so it gets the same treatment as the default rather than a
    # refused connection.
    args.gateway = container_aware_gateway_url(args.gateway or gateway_root())
    if not args.list and not args.prompt:
        p.error("a prompt is required (or use --list)")
    return args


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    media = media_providers()
    config = gateway_config()
    cache = load_cache(DEFAULT_CACHE)

    if args.list:
        print("On the gateway's /v1/images/generations:")
        targets = gateway_targets(config, cache)
        unproven = unproven_reasons(config, cache)
        pools = sorted(n for n, kind in targets.items() if kind == "pool")
        models = sorted(n for n, kind in targets.items() if kind == "model")
        if not pools and not models:
            print(f"  nothing pooled" if unproven else
                  "  nothing yet — run `modelfisher sync` to catch image models")
        for name in pools:
            print(f"  pool  {name}")
        for name in models:
            print(f"  model {name}")
        if unproven:
            print(f"\n  Declared by their providers, in no pool "
                  f"({len(unproven)}) — what the gateway answered when asked to draw:")
            for name in sorted(unproven):
                print(f"  {name} — {unproven[name]}")
            print("  `modelfisher sync --probe-images` asks once per model and pools the "
                  "ones that answer with a picture (add --ignore-cache to re-ask one "
                  "that already refused).")
        if media:
            print("\nThrough GoModel's /p/<provider>/… passthrough (media providers):")
            for name, prov in sorted(media.items()):
                left = campaign_days_left(prov)
                until = f"expires {prov['expires']}" + (
                    f" ({left} day(s) left)" if left is not None else "")
                print(f"  {name}  {prov.get('campaign') or 'media'}")
                print(f"    {until}; key from ${prov['key_env']}")
                for model in get_hardcoded_models(name) or []:
                    print(f"    model {model['id']}: {model.get('description', '')[:100]}")
        return

    kind, name = choose_target(args, config, media, cache)
    dest = args.out or f"{name.replace('/', '-').replace(':', '-')}-" \
                       f"{int(time.time())}.png"

    if kind == "media":
        prov = media[name]
        model_id = pick_model(prov, args)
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
        return

    # A generator the sync caught: the documented image endpoint, and the model
    # name goes out exactly as config.yaml declares it — a pool name included,
    # since virtual models route on this endpoint too.
    if args.direct:
        raise SystemExit("error: --direct is for a media provider, whose own URL "
                         "this tool knows. A caught model is reached through the "
                         "gateway, which is where its provider's URL lives.")
    print(f"{name} via {args.gateway}/v1/images/generations")
    path = draw_through_gateway(name, args.prompt, gateway=args.gateway,
                                timeout=args.timeout, out=dest, size=args.size,
                                seed=args.seed, references=args.reference or None,
                                show_reply=args.json)
    print(f"saved {path}  ({os.path.getsize(path)} bytes)")


if __name__ == "__main__":
    main()
