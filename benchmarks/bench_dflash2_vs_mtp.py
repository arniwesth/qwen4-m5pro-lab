#!/usr/bin/env python3
"""Controlled head-to-head benchmark: DFlash2 (Q4, Q8, BF16, adaptive/fixed, affine8 KV) vs Lightning MTP."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
OMLX_DIR = Path(os.environ.get("OMLX_DIR", str(HOME / ".omlx")))
SETTINGS_PATH = OMLX_DIR / "settings.json"
MODEL_SETTINGS_PATH = OMLX_DIR / "model_settings.json"
DRAFTER_PATH = os.environ.get(
    "QWEN4_DRAFTER_PATH", str(OMLX_DIR / "drafters" / "Qwen4-35B-A3B-Dflash2")
)
CUSTOM_SRC = Path(os.environ.get("QWEN4_OMLX_SRC", str(HOME / "src" / "omlx")))
APP_RES = Path("/Applications/oMLX.app/Contents/Resources")
PYROOT = APP_RES / "Python"
CPYTHON = PYROOT / "cpython-3.11"
MLX_SITE = PYROOT / "framework-mlx-base" / "lib" / "python3.11" / "site-packages"
BENCH_SCRIPT = Path(__file__).parent / "bench_sse.py"
PORT = int(os.environ.get("BENCH_PORT", "19936"))
MODEL_ID = os.environ.get("BENCH_MODEL_ID", "qwen4-35b-a3b")

BASE_MODEL_CFG = {
    "trust_remote_code": True,
    "model_alias": MODEL_ID,
    "display_name": "Qwen4-35B-A3B (oQ4e)",
    "is_default": True,
    "is_pinned": True,
    "max_context_window": 262144,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "preserve_thinking": True,
    "cache_reasoning_output": True,
    "qwen4_ple_ssd_offload": True,
    "a8_prefill_enabled": True,
    "a8_prefill_min_tokens": 128,
    "activation_fp16_enabled": False,
}

CONFIGS = [
    (
        "dflash2-q4-nativekv",
        {
            **BASE_MODEL_CFG,
            "mtp_enabled": False,
            "dflash_enabled": True,
            "dflash_draft_model": DRAFTER_PATH,
            "dflash_draft_quant_enabled": True,
            "dflash_draft_quant_weight_bits": 4,
            "dflash_draft_quant_group_size": 64,
            "dflash_block_size": 8,
            "dflash_verify_mode": "adaptive",
            "turboquant_kv_enabled": False,
        },
    ),
    (
        "dflash2-bf16-nativekv",
        {
            **BASE_MODEL_CFG,
            "mtp_enabled": False,
            "dflash_enabled": True,
            "dflash_draft_model": DRAFTER_PATH,
            "dflash_draft_quant_enabled": False,
            "dflash_verify_mode": "adaptive",
            "turboquant_kv_enabled": False,
        },
    ),
    (
        "dflash2-q4-affine8kv",
        {
            **BASE_MODEL_CFG,
            "mtp_enabled": False,
            "dflash_enabled": True,
            "dflash_draft_model": DRAFTER_PATH,
            "dflash_draft_quant_enabled": True,
            "dflash_draft_quant_weight_bits": 4,
            "dflash_draft_quant_group_size": 64,
            "dflash_verify_mode": "adaptive",
            "turboquant_kv_enabled": True,
            "turboquant_kv_scheme": "affine8",
            "turboquant_kv_bits": 8,
        },
    ),
    (
        "dflash2-bf16-fixed8",
        {
            **BASE_MODEL_CFG,
            "mtp_enabled": False,
            "dflash_enabled": True,
            "dflash_draft_model": DRAFTER_PATH,
            "dflash_draft_quant_enabled": False,
            "dflash_verify_mode": "dflash",
            "turboquant_kv_enabled": False,
        },
    ),
    (
        "dflash2-q8-fixed8",
        {
            **BASE_MODEL_CFG,
            "mtp_enabled": False,
            "dflash_enabled": True,
            "dflash_draft_model": DRAFTER_PATH,
            "dflash_draft_quant_enabled": True,
            "dflash_draft_quant_weight_bits": 8,
            "dflash_draft_quant_group_size": 64,
            "dflash_verify_mode": "dflash",
            "turboquant_kv_enabled": False,
        },
    ),
    (
        "dflash2-q4-fixed8",
        {
            **BASE_MODEL_CFG,
            "mtp_enabled": False,
            "dflash_enabled": True,
            "dflash_draft_model": DRAFTER_PATH,
            "dflash_draft_quant_enabled": True,
            "dflash_draft_quant_weight_bits": 4,
            "dflash_draft_quant_group_size": 64,
            "dflash_block_size": 8,
            "dflash_verify_mode": "dflash",
            "turboquant_kv_enabled": False,
        },
    ),
    (
        "dflash2-q4-fixed6",
        {
            **BASE_MODEL_CFG,
            "mtp_enabled": False,
            "dflash_enabled": True,
            "dflash_draft_model": DRAFTER_PATH,
            "dflash_draft_quant_enabled": True,
            "dflash_draft_quant_weight_bits": 4,
            "dflash_draft_quant_group_size": 64,
            "dflash_block_size": 6,
            "dflash_verify_mode": "dflash",
            "turboquant_kv_enabled": False,
        },
    ),
    (
        "dflash2-bf16-fixed6",
        {
            **BASE_MODEL_CFG,
            "mtp_enabled": False,
            "dflash_enabled": True,
            "dflash_draft_model": DRAFTER_PATH,
            "dflash_draft_quant_enabled": False,
            "dflash_block_size": 6,
            "dflash_verify_mode": "dflash",
            "turboquant_kv_enabled": False,
        },
    ),
    (
        "mtp-max5-tuned",
        {
            **BASE_MODEL_CFG,
            "mtp_enabled": True,
            "mtp_adaptive_max_depth": 5,
            "dflash_enabled": False,
            "turboquant_kv_enabled": False,
        },
    ),
]

PARITY_PROMPT = (
    "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
    "that merges overlapping closed intervals and returns them sorted. "
    "Reply with ONLY the Python code block and no explanation."
)


def write_model_settings(cfg: dict) -> None:
    payload = {"version": 3, "models": {"Qwen4-35B-A3B-oQ4e-mtp": cfg}}
    MODEL_SETTINGS_PATH.write_text(json.dumps(payload, indent=2) + "\n")


def wait_for_server(port: int, timeout: float = 90.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def chat_once(port: int, content: str, max_tokens: int, temp: float = 0.0, enable_thinking: bool = False) -> dict:
    payload = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 1.0 if temp == 0.0 else 0.95,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode())
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    return {
        "content": msg.get("content") or "",
        "usage": data.get("usage", {}),
        "elapsed": dt,
    }


def start_omlx(cache_dir: Path, log_path: Path) -> subprocess.Popen:
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONHOME"] = str(CPYTHON)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = f"{CUSTOM_SRC}:{APP_RES}:{MLX_SITE}"
    cmd = [
        str(CPYTHON / "bin" / "python3"),
        "-m",
        "omlx.cli",
        "serve",
        "--model-dir",
        str(OMLX_DIR / "models"),
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--paged-ssd-cache-dir",
        str(cache_dir),
        "--paged-ssd-cache-max-size",
        "10GB",
        "--hot-cache-max-size",
        "8GB",
        "--hot-cache-write-through",
        "--memory-guard",
        "balanced",
        "--no-hf-cache",
        "--headless",
    ]
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    proc._log_f = log_f
    return proc


def stop_omlx(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    try:
        proc._log_f.close()
    except Exception:
        pass
    time.sleep(2.0)


def inspect_log(log_path: Path) -> None:
    txt = log_path.read_text(errors="ignore")
    patterns = [
        r"DFlash.*|dflash.*",
        r"Lightning MTP.*|qwen4.*fused.*",
        r"affine8.*|PLE.*evict.*",
        r"ERROR.*|Traceback.*|ValueError.*|RuntimeError.*",
    ]
    print("  [Log highlights]", flush=True)
    shown = 0
    for line in txt.splitlines():
        if any(re.search(p, line) for p in patterns) and "DEBUG" not in line:
            print("   ", line[:220], flush=True)
            shown += 1
            if shown >= 20:
                break


def main() -> None:
    orig_model_settings = MODEL_SETTINGS_PATH.read_text()
    orig_settings = SETTINGS_PATH.read_text()
    parity_outputs: dict[str, str] = {}
    selected = sys.argv[1:] if len(sys.argv) > 1 else [name for name, _ in CONFIGS]
    try:
        for name, cfg in CONFIGS:
            if name not in selected:
                continue
            print(f"\n{'='*76}\nCONFIG: {name}\n{'='*76}", flush=True)
            write_model_settings(cfg)
            cache_dir = Path(f"/tmp/omlx_bench_cache_{name}")
            log_path = Path(f"/tmp/omlx_bench_{name}.log")
            proc = start_omlx(cache_dir, log_path)
            try:
                if not wait_for_server(PORT, timeout=90):
                    print(f"ERROR: server failed to start for {name}", flush=True)
                    inspect_log(log_path)
                    continue
                t0 = time.perf_counter()
                w = chat_once(PORT, "Write a 3-line Python function to add two numbers.", max_tokens=48, temp=0.0)
                print(f"  Warmup ({time.perf_counter()-t0:.1f}s): {w['content'][:40]!r}", flush=True)
                p = chat_once(PORT, PARITY_PROMPT, max_tokens=180, temp=0.0, enable_thinking=False)
                parity_outputs[name] = p["content"].strip()
                comp = p["usage"].get("completion_tokens", 0)
                print(f"  Greedy parity ({p['elapsed']:.2f}s, {comp} tok)", flush=True)
                res = subprocess.run([sys.executable, str(BENCH_SCRIPT), name, str(PORT), MODEL_ID], text=True)
                if res.returncode != 0:
                    print(f"  BENCH FAILED rc={res.returncode}", flush=True)
                inspect_log(log_path)
            finally:
                stop_omlx(proc)
                shutil.rmtree(cache_dir, ignore_errors=True)

        print(f"\n{'='*76}\nGREEDY PARITY COMPARISON\n{'='*76}", flush=True)
        names = list(parity_outputs.keys())
        if names:
            ref_name = "mtp-max5-tuned" if "mtp-max5-tuned" in parity_outputs else names[0]
            ref = parity_outputs[ref_name]
            for n in names:
                if n != ref_name:
                    print(f"  {n} vs {ref_name}: EXACT_MATCH={parity_outputs[n] == ref}", flush=True)
    finally:
        MODEL_SETTINGS_PATH.write_text(orig_model_settings)
        SETTINGS_PATH.write_text(orig_settings)


if __name__ == "__main__":
    main()
