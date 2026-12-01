#!/usr/bin/env python3
"""Calibrate DFLASH natural acceptance length on SPEED-Bench coding (70 prompts, concurrency=1).

Sends prompts sequentially with temperature=1.0, top_p=0.95 (no output length cap) against
a natural-acceptance stack (ACC=nat), then parses decode logs to compute exact
accepted_tokens / verify_steps (reference on ft-ctl-r8 block 6: 4.20).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
import urllib.request


def run_sequential_prompts(
    url: str, prompts_jsonl: Path, model: str, api_key: str
) -> None:
    rows = [
        json.loads(line)
        for line in prompts_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    t0 = time.perf_counter()
    for idx, item in enumerate(rows, 1):
        messages = item.get("messages") or [{"role": "user", "content": item["prompt"]}]
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "temperature": 1.0,
                "top_p": 0.95,
                "max_tokens": item.get("max_tokens", 4096),
                "stream": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{url.rstrip('/')}/v1/chat/completions", data=payload, headers=headers
        )
        with urllib.request.urlopen(req, timeout=1800) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        comp_toks = body.get("usage", {}).get("completion_tokens", 0)
        print(
            f"[{idx:02d}/{len(rows):02d}] completion_tokens={comp_toks} elapsed={time.perf_counter() - t0:.1f}s"
        )


def summarize_decode_logs(log_paths: list[Path]) -> None:
    pat = re.compile(r"#running-req:\s*(\d+).*?spec_accept_length:\s*([0-9.]+)")
    weighted_tokens = 0.0
    verify_steps = 0
    for path in log_paths:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = pat.search(line)
            if not m:
                continue
            running = int(m.group(1))
            acc = float(m.group(2))
            if running > 0 and acc > 0:
                weighted_tokens += running * acc
                verify_steps += running
    if verify_steps == 0:
        raise SystemExit(
            "No speculative decode log lines with spec_accept_length found."
        )
    print(f"Total verify req-steps: {verify_steps}")
    print(f"Golden acceptance len:  {weighted_tokens / verify_steps:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate SPEED-Bench coding acceptance length"
    )
    parser.add_argument(
        "--url", default="http://127.0.0.1:29000", help="Router or server base URL"
    )
    parser.add_argument(
        "--prompts", type=Path, help="Path to SPEED-Bench coding JSONL (70 items)"
    )
    parser.add_argument("--model", default="/root/models/GLM-5.3-Flash-NVFP4")
    parser.add_argument(
        "--decode-log",
        type=Path,
        action="append",
        default=[],
        help="Decode node0 log(s) to parse",
    )
    args = parser.parse_args()

    api_key = __import__("os").environ.get("ADMIN_KEY", "")
    if args.prompts:
        run_sequential_prompts(args.url, args.prompts, args.model, api_key)
    if args.decode_log:
        summarize_decode_logs(args.decode_log)


if __name__ == "__main__":
    main()
