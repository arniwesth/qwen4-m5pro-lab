#!/usr/bin/env python3
"""
Apples-to-apples SSE streaming benchmark harness for OpenAI-compatible local LLM servers.

Measures wall-clock TTFT, decode tok/s, prefill tok/s, total latency, prompt-cache hits,
tool-call validity, and process RSS memory across 7 coding / long-context / tool workloads.
Uses a unique per-run salt so cold prompts cannot accidentally hit persistent SSD/RAM caches.
"""
import glob
import json
import os
import subprocess
import sys
import time
import urllib.request

CODE_SAMPLE = '''
import asyncio
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import time

@dataclass
class CacheEntry:
    key: str
    value: Any
    expires_at: float
    hits: int = 0
    size_bytes: int = 0

class AsyncLRUCache:
    def __init__(self, max_bytes: int = 64 * 1024 * 1024, default_ttl: float = 300.0):
        self.max_bytes = max_bytes
        self.default_ttl = default_ttl
        self._entries: Dict[str, CacheEntry] = {}
        self._order: List[str] = []
        self._lock = asyncio.Lock()
        self._current_bytes = 0

    async def get(self, key: str) -> Optional[Any]:
        async with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if time.monotonic() > entry.expires_at:
                self._remove_locked(key)
                return None
            entry.hits += 1
            self._order.remove(key)
            self._order.append(key)
            return entry.value

    async def set(self, key: str, value: Any, size_bytes: int, ttl: Optional[float] = None) -> None:
        async with self._lock:
            if key in self._entries:
                self._remove_locked(key)
            while self._current_bytes + size_bytes > self.max_bytes and self._order:
                oldest = self._order[0]
                self._remove_locked(oldest)
            entry = CacheEntry(
                key=key,
                value=value,
                expires_at=time.monotonic() + (ttl if ttl is not None else self.default_ttl),
                size_bytes=size_bytes,
            )
            self._entries[key] = entry
            self._order.append(key)
            self._current_bytes += size_bytes

    def _remove_locked(self, key: str) -> None:
        entry = self._entries.pop(key, None)
        if entry is not None:
            self._current_bytes -= entry.size_bytes
            try:
                self._order.remove(key)
            except ValueError:
                pass
'''


def load_diverse_code(target_chars: int = 52000) -> str:
    """Build a ~14K-token realistic Python stdlib corpus from local Python installation."""
    stdlib_dir = os.path.dirname(os.__file__)
    patterns = [
        "/opt/homebrew/Cellar/python@*/**/lib/python*/asyncio/*.py",
        "/opt/homebrew/Cellar/python@*/**/lib/python*/http/*.py",
        "/opt/homebrew/Cellar/python@*/**/lib/python*/json/*.py",
        os.path.join(stdlib_dir, "asyncio", "*.py"),
        os.path.join(stdlib_dir, "http", "*.py"),
        os.path.join(stdlib_dir, "json", "*.py"),
    ]
    paths = []
    seen_names = set()
    for pat in patterns:
        for p in sorted(glob.glob(pat, recursive=True)):
            base = os.path.basename(p)
            if base not in seen_names:
                seen_names.add(base)
                paths.append(p)

    chunks, total = [], 0
    for path in paths:
        try:
            txt = open(path, errors="ignore").read()
            if len(txt) < 1500:
                continue
            chunks.append(f"# === {os.path.basename(path)} ===\n{txt[:6000]}")
            total += len(chunks[-1])
            if total >= target_chars:
                break
        except Exception:
            pass
    return "\n\n".join(chunks)


DIVERSE_14K = load_diverse_code(52000)


def get_listener_rss_gib(port: int) -> float:
    try:
        pids = (
            subprocess.check_output(
                ["lsof", "-tiTCP:" + str(port), "-sTCP:LISTEN"], text=True
            )
            .strip()
            .splitlines()
        )
        total_kb = 0
        seen = set()
        for p in pids:
            if p and p not in seen:
                seen.add(p)
                rss = subprocess.check_output(["ps", "-o", "rss=", "-p", p], text=True).strip()
                total_kb += int(rss)
        return total_kb / (1024 * 1024)
    except Exception:
        return 0.0


def stream_chat(base_url, model, messages, max_tokens, temp, top_p=0.95, top_k=20, extra=None):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_k is not None:
        payload["top_k"] = top_k
    if extra:
        payload.update(extra)

    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    content_parts = []
    reasoning_parts = []
    tool_calls_by_idx = {}
    usage = {}
    timings = {}
    chunk_tokens = 0

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except Exception:
                continue
            if evt.get("usage"):
                usage = evt["usage"]
            if evt.get("timings"):
                timings = evt["timings"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                r = delta.get("reasoning_content") or delta.get("reasoning")
                tc = delta.get("tool_calls")
                if c or r or tc:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunk_tokens += 1
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)
                    if tc:
                        for item in tc:
                            idx = item.get("index", 0)
                            cur = tool_calls_by_idx.setdefault(idx, {"name": "", "arguments": ""})
                            fn = item.get("function") or {}
                            if fn.get("name"):
                                cur["name"] += fn["name"]
                            if fn.get("arguments"):
                                cur["arguments"] += fn["arguments"]

    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first else (t_end - t0)
    gen_time = (t_end - t_first) if t_first else 0.0
    total_time = t_end - t0

    prompt_toks = usage.get("prompt_tokens") or timings.get("prompt_n") or 0
    comp_toks = usage.get("completion_tokens") or timings.get("predicted_n") or chunk_tokens
    cached_toks = (
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        or timings.get("cache_n")
        or 0
    )

    decode_tps = ((comp_toks - 1) / gen_time) if (gen_time > 0.05 and comp_toks > 1) else 0.0
    uncached_prompt = max(1, prompt_toks - cached_toks)
    prefill_tps = uncached_prompt / ttft if ttft > 0 else 0.0

    return {
        "ttft": ttft,
        "gen_time": gen_time,
        "total_time": total_time,
        "prompt_toks": prompt_toks,
        "cached_toks": cached_toks,
        "comp_toks": comp_toks,
        "decode_tps": decode_tps,
        "prefill_tps": prefill_tps,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": list(tool_calls_by_idx.values()),
        "timings": timings,
    }


def run_suite(label: str, port: int, model: str, disable_cache_on_cold: bool = False) -> None:
    base_url = f"http://127.0.0.1:{port}"
    print(f"\n================ SUITE: {label} ({base_url}, model={model}) ================", flush=True)

    stream_chat(base_url, model, [{"role": "user", "content": "Say hello in 3 words."}], 16, 0.0)
    rss0 = get_listener_rss_gib(port)

    salt = f"[run-id:{int(time.time())}] "
    cold_extra = {"cache_prompt": False} if disable_cache_on_cold else {}

    # 1. Pure code refactoring (non-thinking)
    r_code = stream_chat(
        base_url,
        model,
        [
            {
                "role": "user",
                "content": salt
                + "Refactor the following AsyncLRUCache to use collections.OrderedDict for O(1) LRU promotion, "
                "add a stats() method returning hits/misses/evictions, and add graceful shutdown. "
                "Output ONLY the complete Python code:\n\n```python\n"
                + CODE_SAMPLE
                + "\n```",
            }
        ],
        512,
        0.7,
        top_p=0.8,
        top_k=20,
        extra={**cold_extra, "chat_template_kwargs": {"enable_thinking": False}},
    )

    # 2. Fresh code generation (thinking ON)
    r_gen = stream_chat(
        base_url,
        model,
        [
            {
                "role": "user",
                "content": salt
                + "Write a clean, high-performance Python implementation of a thread-safe token bucket "
                "rate limiter and a Fenwick tree with full type hints and unit tests.",
            }
        ],
        512,
        1.0,
        top_p=0.95,
        top_k=20,
        extra=cold_extra,
    )

    # 3. Full thinking + code refactoring turn (1024 tok)
    r_think = stream_chat(
        base_url,
        model,
        [
            {
                "role": "user",
                "content": salt
                + "Refactor AsyncLRUCache to use OrderedDict and add stats(). "
                "Keep reasoning concise and output the full refactored Python class.\n\n```python\n"
                + CODE_SAMPLE
                + "\n```",
            }
        ],
        1024,
        1.0,
        top_p=0.95,
        top_k=20,
        extra=cold_extra,
    )

    # 4. 14K diverse real Python stdlib codebase (cold prefill + 384 tok decode)
    cold_prompt = (
        salt
        + "Audit these Python stdlib files for concurrency edge cases and summarize the top 5 architectural patterns:\n\n"
        + DIVERSE_14K
    )
    r_div_cold = stream_chat(
        base_url,
        model,
        [{"role": "user", "content": cold_prompt}],
        384,
        1.0,
        top_p=0.95,
        top_k=20,
    )

    # 5. Side-request (short title generation) between turn 1 and turn 2
    r_title = stream_chat(
        base_url,
        model,
        [{"role": "user", "content": "Generate a 4-word title for: auditing Python asyncio concurrency patterns."}],
        32,
        0.7,
        top_p=0.8,
        top_k=20,
        extra={"chat_template_kwargs": {"enable_thinking": False}},
    )

    # 6. Warm Turn 2 on 14K codebase (multi-turn cache hit)
    r_div_warm = stream_chat(
        base_url,
        model,
        [
            {"role": "user", "content": cold_prompt},
            {"role": "assistant", "content": r_div_cold["content"] or "Summary of the top 5 concurrency patterns."},
            {"role": "user", "content": "Now write a concise cancellation-safe async task supervisor inspired by those files."},
        ],
        384,
        1.0,
        top_p=0.95,
        top_k=20,
    )

    # 7. Tool calling (bash tool)
    r_tool = stream_chat(
        base_url,
        model,
        [{"role": "user", "content": salt + "Check disk space and git status in /tmp."}],
        256,
        1.0,
        top_p=0.95,
        top_k=20,
        extra={
            **cold_extra,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "description": "Run a shell command",
                        "parameters": {
                            "type": "object",
                            "properties": {"command": {"type": "string"}},
                            "required": ["command"],
                        },
                    },
                }
            ],
            "tool_choice": "auto",
        },
    )

    rss1 = get_listener_rss_gib(port)
    rows = [
        ("code-pure", r_code),
        ("code-gen", r_gen),
        ("think+code", r_think),
        ("div14k-cold", r_div_cold),
        ("omp-title", r_title),
        ("div14k-warm", r_div_warm),
        ("tool-call", r_tool),
    ]
    print(f"RSS: {rss0:.2f} -> {rss1:.2f} GiB", flush=True)
    for name, r in rows:
        print(
            f"  {name:11s} | prompt={r['prompt_toks']:5d} (cached={r['cached_toks']:5d}) | "
            f"TTFT={r['ttft']:5.2f}s (pp={r['prefill_tps']:7.1f} t/s) | "
            f"gen={r['comp_toks']:4d} @ {r['decode_tps']:6.1f} t/s | total={r['total_time']:5.2f}s",
            flush=True,
        )
    print(f"  tool_calls: {len(r_tool['tool_calls'])} -> {r_tool['tool_calls'][:2]}", flush=True)
    avg_decode = sum(r["decode_tps"] for n, r in rows if n not in ("omp-title", "tool-call")) / 5.0
    print(
        f"--> SUMMARY [{label}]: avg_decode={avg_decode:.1f} t/s | "
        f"code-pure={r_code['decode_tps']:.1f} | code-gen={r_gen['decode_tps']:.1f} | think+code={r_think['decode_tps']:.1f} | "
        f"div14k_pp={r_div_cold['prefill_tps']:.1f} (TTFT {r_div_cold['ttft']:.2f}s) | div14k_tg={r_div_cold['decode_tps']:.1f} | "
        f"warm_TTFT={r_div_warm['ttft']:.2f}s (cached={r_div_warm['cached_toks']}) | RSS={rss1:.2f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: bench_sse.py <label> <port> <model_id> [--no-cache-cold]", file=sys.stderr)
        sys.exit(2)
    label = sys.argv[1]
    port = int(sys.argv[2])
    model = sys.argv[3]
    no_cache = "--no-cache-cold" in sys.argv
    run_suite(label, port, model, disable_cache_on_cold=no_cache)
