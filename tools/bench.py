#!/usr/bin/env python3
"""The one streamed request, the prose generator and the stat names tools/bench_streams.py builds its numbers on
(Python standard library only, OpenAI-compatible chat completions).

tools/bench_streams.py sets API_URL and URL, then calls:
  run(prompt, tokens, temperature=0.0)  one streamed chat completion -> {"prompt_tokens", "completion_tokens", "cached",
                                        "ttft", "prefill_s", "decode_s", "decode_tps"}
  prose(words, seed)                    that many words of generated English prose, the same text for the same seed
  check_fresh(rows)                     warns when a prefill row resumed its prompt from the server's cache
  prefilled(row)                        the prompt tokens the server actually prefilled (prompt tokens minus cached)
  API_URL, URL                          the server base and the chat endpoint (API_URL / PORT / MODEL / API_KEY as in
                                        tools/client.py; a trailing /v1 is accepted)

Every token count comes from the server's usage block (stream_options {"include_usage": true}), never from counting
chunks: prompt_tokens, completion_tokens, and usage.prompt_tokens_details.cached_tokens (the server's other spellings
are accepted). decode_tps is the server's own tensorfold.tokens_per_second when it reports one, else
completion_tokens / decode_s, and decode_s is the wall time from the first streamed token to the last event.
prefill_s is the server's tensorfold.prefill_seconds (or prefill_s), else TTFT; TTFT is the wall time from the request
to the first streamed content/reasoning/tool delta, because the engine reports no TTFT of its own (tools/client.py
measures the same first-token time as first_token_s).

Run the benchmark with tools/bench_streams.py URL; this module answers one request at a time.
"""
import http.client
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request


def _base_url() -> str:
    url = (os.environ.get("API_URL") or "http://127.0.0.1:" + os.environ.get("PORT", "8888")).rstrip("/")
    return url[:-3] if url.endswith("/v1") else url


API_URL = _base_url()
URL = API_URL + "/v1/chat/completions"


class RequestError(RuntimeError):
    """A request that did not give a usable reply; the message is one line."""


def _headers() -> dict:
    h = {"Content-Type": "application/json", "Accept": "application/json"}
    key = os.environ.get("API_KEY")
    if key:
        h["Authorization"] = "Bearer " + key
    return h


def _one_line(text, limit: int = 300) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "..."


def _error_text(raw: bytes) -> str:
    try:
        body = json.loads(raw)
        err = body.get("error", body) if isinstance(body, dict) else body
        if isinstance(err, dict):
            return err.get("message") or json.dumps(err)
        return str(err)
    except ValueError:
        return raw.decode(errors="replace")


def _open(url: str, body=None, timeout: float = 7200):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data, _headers(), method="GET" if body is None else "POST")
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise RequestError(f"{url} answered HTTP {exc.code}: {_one_line(_error_text(exc.read()))}") from None
    except urllib.error.URLError as exc:
        raise RequestError(f"cannot reach the server at {url} ({_one_line(exc.reason)}): is it running? (./start.sh)") from None
    except (OSError, http.client.HTTPException) as exc:
        raise RequestError(f"{url}: {_one_line(exc) or type(exc).__name__}") from None


def _get_json(path: str, timeout: float = 30):
    with _open(API_URL + path, None, timeout) as resp:
        try:
            raw = resp.read()
        except (OSError, http.client.HTTPException) as exc:
            raise RequestError(f"{path}: {_one_line(exc) or type(exc).__name__} while reading the reply") from None
    try:
        return json.loads(raw)
    except ValueError:
        raise RequestError(f"{path} did not answer JSON: {_one_line(raw.decode(errors='replace'))}") from None


_MODEL = None


def model_id() -> str:
    """MODEL, else the first id the server lists at /v1/models."""
    global _MODEL
    if _MODEL is None:
        _MODEL = os.environ.get("MODEL")
        if not _MODEL:
            listing = _get_json("/v1/models")
            try:
                _MODEL = listing["data"][0]["id"]
            except (KeyError, IndexError, TypeError):
                raise RequestError(f"/v1/models lists no model: {_one_line(json.dumps(listing))}") from None
    return _MODEL


def _cached_tokens(usage: dict):
    """usage.prompt_tokens_details.cached_tokens, or the server's other spelling; None when it reports none."""
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
        return details["cached_tokens"]
    for k in ("cached_tokens", "prompt_cache_hit_tokens", "cache_read_input_tokens"):
        if isinstance(usage.get(k), int):
            return usage[k]
    return None


def run(prompt: str, tokens: int, temperature: float = 0.0, timeout: float = 7200) -> dict:
    """One streamed chat completion (temperature 0 unless the caller asks otherwise, which tools/bench_streams.py does
    not), in the shapes that tool prints."""
    body = {"model": model_id(), "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens,
            "temperature": temperature, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.time()
    first = None                       # wall time of the first content/reasoning/tool delta
    usage, tensorfold, events = {}, {}, 0
    try:
        with _open(URL, body, timeout) as resp:
            for line in resp:
                line = line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    raise RequestError(f"a stream event is not JSON: {_one_line(data)}") from None
                events += 1
                if chunk.get("error"):
                    raise RequestError(f"the stream reported an error: {_one_line(_error_text(data.encode()))}")
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                if isinstance(chunk.get("tensorfold"), dict):
                    tensorfold = chunk["tensorfold"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    got = (delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                           or delta.get("tool_calls"))
                    if got and first is None:
                        first = time.time()
    except (OSError, http.client.HTTPException) as exc:
        raise RequestError(f"the stream from {URL} broke ({_one_line(exc) or type(exc).__name__})") from None
    t_end = time.time()
    if events == 0:
        raise RequestError(f"{URL} carried no stream events (the request asked for a stream)")
    prompt_tokens, completion_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if not isinstance(prompt_tokens, int) or not isinstance(completion_tokens, int):
        raise RequestError(f"the reply carried no usage block (prompt_tokens/completion_tokens): the server must honour "
                           f"stream_options include_usage, or every count here would be counted from chunks")
    reported_tps = tensorfold.get("tokens_per_second")
    decode_tps = float(reported_tps) if isinstance(reported_tps, (int, float)) and reported_tps > 0 else None
    ttft = first - t0 if first is not None else t_end - t0
    prefill_s = tensorfold.get("prefill_seconds")
    if not isinstance(prefill_s, (int, float)):
        prefill_s = tensorfold.get("prefill_s")
    if not isinstance(prefill_s, (int, float)) or prefill_s <= 0:
        prefill_s = ttft              # the fallback tools/client.py and needle.py use when the server says nothing
    return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "cached": _cached_tokens(usage), "ttft": ttft, "prefill_s": float(prefill_s),
            "decode_s": t_end - first if first is not None else 0.0, "decode_tps": decode_tps}


def prefilled(row: dict) -> int:
    """The prompt tokens the server actually prefilled: its prompt_tokens minus the cached tokens it reports."""
    return row["prompt_tokens"] - (row["cached"] or 0)


def check_fresh(rows: list) -> None:
    """Warn when a prefill row resumed a large part of its prompt from the server's cache: its prefill_seconds then
    times only the uncached rest. A few dozen cached tokens (the chat template's opening) are expected and silent."""
    for row in rows:
        cached = row["cached"]
        if cached is None:
            print(f"  note: the server reports no cached-token count, so these {len(rows)} rows are not checked for a "
                  f"cache hit", file=sys.stderr, flush=True)
            return
        if cached > max(256, 0.05 * row["prompt_tokens"]):
            print(f"  WARN: {cached} of {row['prompt_tokens']:,} prompt tokens came from the server's cache: the prompt "
                  f"was not fresh, so this row's prefill time is not a cold prefill", file=sys.stderr, flush=True)
            return


# ---- deterministic filler text (generated; no outside text) ----

_NOUNS = ("river mountain lantern harbor meadow orchard village bridge window garden engine letter signal market "
          "teacher farmer sailor painter traveler merchant scholar shepherd weaver miller baker child neighbor "
          "forest valley island road kitchen library tower field winter summer morning evening storm cloud "
          "candle basket wagon ladder kettle quilt fence stream pebble feather shadow chapel tavern mill").split()
_ADJS = ("quiet old narrow bright gray patient distant gentle crooked steady golden cold warm early late "
         "small wide heavy simple careful humble faded green silver hollow").split()
_VERBS = ("watched carried followed remembered crossed repaired described opened gathered visited painted "
          "mended counted studied lifted wrapped measured noticed planted guarded").split()
_ENDS = ("before the rain came", "after the long harvest", "while the bells rang", "at the edge of the town",
         "under a pale sky", "beside the slow water", "as the lamps were lit", "for the rest of the season",
         "without a single word", "near the end of the road", "when the frost had gone", "in the usual way")


def _sentence(rng: random.Random) -> str:
    """One sentence of plain generated prose: words only, no digits (so a caller's own question cannot be confused
    with the text)."""
    a, b = rng.choice(_NOUNS), rng.choice(_NOUNS)
    pick = rng.random()
    if pick < 0.4:
        s = f"the {rng.choice(_ADJS)} {a} {rng.choice(_VERBS)} the {b} {rng.choice(_ENDS)}"
    elif pick < 0.7:
        s = f"a {a} and a {rng.choice(_ADJS)} {b} were {rng.choice(_ADJS)} {rng.choice(_ENDS)}"
    else:
        s = (f"in the {rng.choice(_ADJS)} {a} someone {rng.choice(_VERBS)} every {b}, "
             f"and the {rng.choice(_NOUNS)} {rng.choice(_VERBS)} it {rng.choice(_ENDS)}")
    return s[0].upper() + s[1:] + "."


def prose(words: int, seed: int) -> str:
    """`words` words of generated English prose from `seed` (the same seed gives the same text). The prompt length in
    tokens is whatever the server counts for it and prints on the row; nothing here is sized in tokens."""
    rng = random.Random(seed)
    out, have = [], 0
    while have < words:
        sentence = _sentence(rng)
        out.append(sentence)
        have += len(sentence.split())
    return " ".join(" ".join(out).split()[:words])


if __name__ == "__main__":
    sys.exit("bench.py is the request and stats module of tools/bench_streams.py: run "
             "python3 tools/bench_streams.py URL [--decode-only] [--prefill-only] [--sizes ...]")
