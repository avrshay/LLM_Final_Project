"""Send every item x condition to one model and save the responses (PREREG.md §2, §3, §8).

Each run gets its own folder under results/:
    raw.jsonl           model responses, exactly as received
    evaluated.jsonl     + extracted answer and correctness (evaluate.py)
    analysis_ready.csv  + compliance checks (compliance.py); opens in Excel

Usage:  python src/runner.py --provider groq --model <name> --split train --limit 20
.env:   GROQ_API_KEY, CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID
"""
import argparse
import glob
import json
import os
import time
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


def endpoint(provider):
    """Return (url, key) of the provider's OpenAI-compatible chat endpoint."""
    if provider == "groq":
        return ("https://api.groq.com/openai/v1/chat/completions",
                os.environ["GROQ_API_KEY"])
    account = os.environ["CLOUDFLARE_ACCOUNT_ID"]
    return (f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1/chat/completions",
            os.environ["CLOUDFLARE_API_TOKEN"])


def call_model(provider, model, messages):
    url, key = endpoint(provider)
    body = {"model": model, "messages": messages,
            "temperature": 0, "max_tokens": MAX_TOKENS}
    # PREREG §3 requires non-reasoning models: turn off Qwen3 thinking.
    if provider == "cloudflare" and "qwen3" in model.lower():
        body["chat_template_kwargs"] = {"enable_thinking": False}
    for attempt in range(RETRIES + 1):
        try:
            start = time.perf_counter()  # per attempt: retries are not counted
            r = requests.post(
                url,
                headers={"Authorization": f"Bearer {key}"},
                json=body,
                timeout=300,
            )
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", required=True, choices=["groq", "cloudflare"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", required=True, choices=["train", "test", "excluded"])
    parser.add_argument("--limit", type=int, help="first N items only (pilot: 20)")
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
    while (run_dir := ROOT / "results" / f"{name}_run{run}").exists():
        run += 1
    run_dir.mkdir(parents=True)  # a new folder per run: nothing is overwritten
    raw = run_dir / "raw.jsonl"
    print(f"writing to {run_dir}")
    with open(raw, "x", encoding="utf-8") as f:
        for item_id, row in items.iterrows():
            for name, cond in cfg["conditions"].items():
                result = call_model(args.provider, args.model, build_messages(cfg, cond, row["query"]))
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

    evaluated = run_dir / "evaluated.jsonl"
    if evaluate.main(["--input", glob.escape(str(raw)), "--output", str(evaluated)]):
        raise SystemExit("evaluation failed; raw.jsonl is saved")
    if compliance.main(["--input", glob.escape(str(evaluated)),
                        "--output", str(run_dir / "analysis_ready.csv")]):
        raise SystemExit("compliance failed; raw.jsonl and evaluated.jsonl are saved")


if __name__ == "__main__":
    main()
