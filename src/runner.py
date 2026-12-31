"""Send every item x condition to one model and save the responses (PREREG.md §2, §3, §8).

Each run gets its own folder under results/:
    raw.jsonl           model responses, exactly as received
    evaluated.jsonl     + extracted answer and correctness (evaluate.py)
    analysis_ready.csv  + compliance checks (compliance.py); opens in Excel
    last_query.json     the last request sent to the model, also if the run stopped

Usage:  python src/runner.py --provider groq --model <name> --split train --limit 20
        To continue a run that stopped: the same command with --resume
.env:   GROQ_API_KEY, CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID
        Spare keys: the same names with _2, _3, ... When a key hits its quota
        (429) or is rejected (401/403), the next one is used.
"""
import argparse
import glob
import json
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
import yaml
from dotenv import load_dotenv

import compliance
import evaluate

ROOT = Path(__file__).resolve().parent.parent
MAX_TOKENS = 2048
RETRIES = 3
QUOTA_STATUSES = (401, 403, 429)
COOLDOWN_SEC = 60  # one wait when every key fails, in case it is a per-minute limit

key_index = 0  # current key; stays there for the following requests


def build_messages(cfg, cond, question):
    system = cfg["system_template"].replace("{instruction}", cond["instruction"])
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": cfg["example_question"]},
        {"role": "assistant", "content": cond["example_answer"]},
        {"role": "user", "content": question},
    ]
    if cond["prefill"] is not None:
        messages.append({"role": "assistant", "content": cond["prefill"]})
    return messages


def endpoints(provider):
    """Return [(url, key), ...] of the provider's OpenAI-compatible chat endpoint."""
    if provider == "ollama":  # a local server (e.g. inside Colab); no real key
        return [("http://localhost:11434/v1/chat/completions", "ollama")]
    found = []
    suffix, n = "", 1
    while True:
        if provider == "groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            key = os.environ.get(f"GROQ_API_KEY{suffix}")
        else:
            # A Cloudflare token works only with the ID of its own account.
            account = os.environ.get(f"CLOUDFLARE_ACCOUNT_ID{suffix}")
            url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1/chat/completions"
            key = os.environ.get(f"CLOUDFLARE_API_TOKEN{suffix}") if account else None
        if not key:
            break
        found.append((url, key))
        n += 1
        suffix = f"_{n}"
    if not found:
        raise SystemExit(f"no {provider} key in .env")
    return found


def call_model(provider, model, messages):
    global key_index
    keys = endpoints(provider)
    body = {"model": model, "messages": messages,
            "temperature": 0, "max_tokens": MAX_TOKENS}
    # PREREG §3 requires non-reasoning models: turn off Qwen3 thinking.
    if provider == "cloudflare" and "qwen3" in model.lower():
        body["chat_template_kwargs"] = {"enable_thinking": False}
    attempt, failed_keys, waited = 0, 0, False
    while True:
        url, key = keys[key_index % len(keys)]
        try:
            start = time.perf_counter()  # per attempt: retries are not counted
            r = requests.post(
                url,
                headers={"Authorization": f"Bearer {key}"},
                json=body,
                timeout=300,
            )
            if r.status_code in QUOTA_STATUSES:
                print(f"key {key_index % len(keys) + 1}/{len(keys)} failed "
                      f"({r.status_code}): {r.text[:200]}")
                failed_keys += 1
                if failed_keys >= len(keys):
                    if waited:
                        raise SystemExit("all keys are exhausted; stopping. "
                                         "run the same command with --resume to continue")
                    print(f"all keys failed; waiting {COOLDOWN_SEC}s")
                    time.sleep(COOLDOWN_SEC)
                    failed_keys, waited = 0, True
                key_index += 1
                continue
            latency = time.perf_counter() - start  # includes network and provider queue
            r.raise_for_status()
            data = r.json()
            choice = data["choices"][0]
            return {
                "response": choice["message"]["content"],
                # Should be empty; anything here means the model was thinking.
                "hidden_reasoning": choice["message"].get("reasoning")
                                    or choice["message"].get("reasoning_content"),
                "finish_reason": choice["finish_reason"],  # "length" = truncated
                "input_tokens": data["usage"]["prompt_tokens"],
                "output_tokens": data["usage"]["completion_tokens"],
                # None if the provider does not report it.
                "reasoning_tokens": (data["usage"].get("completion_tokens_details")
                                     or {}).get("reasoning_tokens"),
                "latency_sec": round(latency, 3),
                "error": None,
            }
        except (requests.RequestException, KeyError, ValueError) as e:
            if attempt == RETRIES:
                return {"error": str(e)}
            attempt += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", required=True, choices=["groq", "cloudflare", "ollama"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", required=True, choices=["train", "test", "excluded"])
    parser.add_argument("--limit", type=int, help="first N items only (pilot: 20)")
    parser.add_argument("--resume", action="store_true",
                        help="continue the latest run of this model and split")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load((ROOT / "prompts.yaml").read_text(encoding="utf-8"))

    df = pd.read_csv(ROOT / "data" / "gsm8k_heb_split.csv")
    split_col = "small_scale_split" if "small_scale_split" in df.columns else "split"
    items = df[df[split_col] == args.split]
    if args.limit:
        items = items.head(args.limit)

    name = f"{args.model.replace('/', '_').replace(':', '_')}_{args.split}"
    run = 1
    while (ROOT / "results" / f"{name}_run{run}" / "raw.jsonl").exists():
        run += 1
    if args.resume:
        if run == 1:
            raise SystemExit(f"nothing to resume for {name}")
        run -= 1
    run_dir = ROOT / "results" / f"{name}_run{run}"
    run_dir.mkdir(parents=True, exist_ok=True)
    raw = run_dir / "raw.jsonl"
    # Requests already saved in this run (empty for a new run) are not sent again.
    done = set()
    if args.resume:
        for line in raw.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            done.add((record["item_id"], record["condition"]))
        print(f"resuming: {len(done)} answers already saved")
    print(f"writing to {run_dir}")

    last, status = None, "stopped"
    try:
        with open(raw, "a" if args.resume else "x", encoding="utf-8") as f:
            for item_id, row in items.iterrows():
                for name, cond in cfg["conditions"].items():
                    if (int(item_id), name) in done:
                        continue
                    messages = build_messages(cfg, cond, row["query"])
                    last = {"item_id": int(item_id), "split": args.split, "condition": name,
                            "question": row["query"], "messages": messages,
                            "sent_at": datetime.now().isoformat(timespec="seconds"),
                            "answered": False}
                    result = call_model(args.provider, args.model, messages)
                    last["answered"] = not result.get("error")
                    record = {
                        "item_id": int(item_id),
                        "split": args.split,
                        "question": row["query"],
                        "model": args.model,
                        "condition": name,
                        "prefill": cond["prefill"],
                        "gold": str(row["gold"]),
                        **result,
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                print(f"item {item_id} done")
        status = "completed"
    finally:
        if last:
            (run_dir / "last_query.json").write_text(
                json.dumps({"run_status": status, **last}, ensure_ascii=False, indent=2),
                encoding="utf-8")

    evaluated = run_dir / "evaluated.jsonl"
    if evaluate.main(["--input", glob.escape(str(raw)), "--output", str(evaluated)]):
        raise SystemExit("evaluation failed; raw.jsonl is saved")
    if compliance.main(["--input", glob.escape(str(evaluated)),
                        "--output", str(run_dir / "analysis_ready.csv")]):
        raise SystemExit("compliance failed; raw.jsonl and evaluated.jsonl are saved")


if __name__ == "__main__":
    main()
