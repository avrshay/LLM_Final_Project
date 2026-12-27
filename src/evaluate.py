"""Offline correctness evaluation for the multilingual GSM8K experiment.

Python >=3.10. Production dependency: pip install "math-verify[antlr4_13_2]"

Example (from project root):
    python src/evaluate.py --input results/raw_results.jsonl \
      --dataset data/gsm8k_heb_split.csv --output results/evaluated.jsonl

Each runner record must identify model, condition, item ID, and contain the
generated text. Gold may be in the record or joined from the dataset. Set
--id-field, --dataset-id-field, --response-field, --gold-field if necessary.
A separate sample ID (0-based or otherwise consistent) and phase are needed
when mixing repeated runs. Keep test/pilot results in separate files or phases.

Default: all eight conditions are expected per model/item/sample. Incomplete
or API-failed items are marked ineligible across the model/item/phase, not
silently removed. --allow-incomplete is for smoke tests, not the main analysis.
The explicit rational backend is for local debugging only, not the preregistered
math-verify analysis. No requests to a model API are made.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

CONDITIONS = ("HE-full", "HE-terse", "EN-full", "EN-terse",
              "ZH-full", "ZH-terse", "EQ", "DIRECT")
ID_FIELDS = ("item_id", "question_id", "id", "idx", "index")
RESPONSE_FIELDS = ("response", "response_text", "raw_response", "output_text",
                   "completion", "answer_text", "generated_text")
# For the last-number fallback, a decimal or a properly grouped thousands
# separator is one number. Fractions are handled by math-verify for boxed
# answers; the specified fallback is deliberately just the last number.
NUMBER_RE = re.compile(
    r"(?<![\d.])[-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?:[eE][-+]?\d+)?(?![\d.])"
)
BOX_RE = re.compile(r"\\boxed\s*\{")
GOLD_MARKER_RE = re.compile(r"####\s*")
TRUNCATION_REASONS = {
    "length", "max_tokens", "max_output_tokens", "token_limit",
    "max_completion_tokens", "max_length", "truncated",
}
ERROR_STATUSES = {"error", "failed", "failure", "timeout", "rate_limit",
                  "api_error", "cancelled", "canceled"}


@dataclass(frozen=True)
class Box:
    start: int
    end: int
    content: str
    complete: bool


@dataclass(frozen=True)
class EvaluationResult:
    prediction_strict: str | None
    prediction_lenient: str | None
    gold_answer: str
    correct_strict: bool
    correct_lenient: bool
    has_boxed: bool
    truncated: bool
    reasoning: str
    boxed_status: str
    gold_parse_method: str


def normalize_text(text: str) -> str:
    """Normalize width, common minus signs and Unicode decimal digits."""
    text = unicodedata.normalize("NFKC", text).replace("−", "-").replace("–", "-")
    text = text.replace("٫", ".").replace("٬", ",")
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)


def find_boxes(response: str) -> list[Box]:
    """Locate boxed answers using balanced braces (including nested LaTeX)."""
    found: list[Box] = []
    for match in BOX_RE.finditer(response):
        body_start = match.end()
        depth = 1
        i = body_start
        while i < len(response):
            char = response[i]
            if char == "\\" and i + 1 < len(response) and response[i + 1] in "{}":
                i += 2
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    found.append(Box(match.start(), i + 1,
                                     response[body_start:i].strip(), True))
                    break
            i += 1
        if depth != 0:
            found.append(Box(match.start(), len(response),
                             response[body_start:].strip(), False))
    return found


def extract_boxed_answer(response: str) -> str | None:
    """Use the *last* box; do not recover an earlier box if the last is invalid."""
    boxes = find_boxes(response)
    if not boxes or not boxes[-1].complete:
        return None
    return boxes[-1].content or None


def extract_last_number(text: str) -> str | None:
    matches = list(NUMBER_RE.finditer(normalize_text(text)))
    return matches[-1].group().replace(",", "") if matches else None


# Backwards-compatible name from the original scaffold.
last_decimal_number = extract_last_number


def extract_lenient_answer(response: str) -> str | None:
    """Fallback to the last number only when no usable box was extracted."""
    boxed = extract_boxed_answer(response)
    return boxed if boxed is not None else extract_last_number(response)


def extract_reasoning(response: str) -> str:
    """Remove the final box, retaining any extra visible text for auditing.

    If the final box is unclosed, the suffix is treated as incomplete answer,
    not reasoning. A preceding intermediate box is preserved here; the
    compliance module removes boxed content when evaluating script counts.
    """
    boxes = find_boxes(response)
    if not boxes:
        return response.strip()
    box = boxes[-1]
    return (response[:box.start] + " " + response[box.end:]).strip()


def _gold_and_method(gold: Any) -> tuple[str, str]:
    if gold is None or isinstance(gold, bool):
        raise ValueError("Missing/invalid gold answer.")
    text = str(gold).strip()
    if not text:
        raise ValueError("Empty gold answer.")
    markers = list(GOLD_MARKER_RE.finditer(text))
    if markers:
        tail = text[markers[-1].end():].strip()
        box = extract_boxed_answer(tail)
        if box is not None:
            answer = box
        else:
            try:
                _as_fraction(tail)
                answer = tail
            except (ValueError, ZeroDivisionError, OverflowError):
                answer = extract_last_number(tail)
        if answer is None:
            raise ValueError("Gold answer marker found but no numeric answer.")
        return answer, "marker"
    box = extract_boxed_answer(text)
    if box is not None:
        return box, "boxed"
    # Preserve a standalone fraction or decimal (not just its denominator).
    try:
        _as_fraction(text)
        return text, "standalone"
    except (ValueError, ZeroDivisionError):
        pass
    last = extract_last_number(text)
    if last is None:
        raise ValueError("No number found in gold solution.")
    return last, "last_number"


def extract_gold_answer(gold: Any) -> str:
    return _gold_and_method(gold)[0]


def _as_fraction(value: str) -> Fraction:
    """Exact local diagnostic backend for numeric literals and fractions."""
    value = normalize_text(value).strip().replace(",", "")
    value = value.strip("$")
    value = re.sub(r"\\(?:dfrac|tfrac|frac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}",
                   r"\1/\2", value)
    if value.endswith("%"):
        return _as_fraction(value[:-1]) / 100
    if len(value) > 256:
        raise ValueError("Numeric value too long.")
    return Fraction(value.replace(" ", ""))


# math-verify's timeout starts a subprocess that fails on Windows, and every
# answer then parses as empty. Only short isolated answers are parsed here.
NO_TIMEOUT = sys.platform == "win32"


@lru_cache(maxsize=1)
def _load_math_verify():
    try:
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    except ImportError as exc:
        raise RuntimeError(
            'math-verify is required for the main evaluation. Install: '
            'python -m pip install "math-verify[antlr4_13_2]". '
            'Use --backend rational only for diagnostic tests.'
        ) from exc
    return parse, verify, LatexExtractionConfig, ExprExtractionConfig


@lru_cache(maxsize=16384)
def _parse_math(value: str):
    parse, _, LatexConfig, ExprConfig = _load_math_verify()
    # Restrict extraction to the isolated prediction/gold, never the whole CoT.
    # Disable string fallback so an unparseable answer cannot match by text.
    value = normalize_text(value).strip()
    if not value:
        return []
    return parse(
        r"\boxed{" + value + "}",
        extraction_config=[LatexConfig(), ExprConfig()],
        fallback_mode="no_fallback",
        extraction_mode="first_match",
        **({"parsing_timeout": None} if NO_TIMEOUT else {}),
    )


def mathematically_equivalent(
    prediction: str | None, gold: str, *, backend: str = "math-verify"
) -> bool:
    """Compare mathematical answers. Invalid predictions count as wrong.

    Invalid/unparseable gold is an experiment/data error, not a wrong answer.
    The rational backend is deliberately opt-in and recorded in output.
    """
    if backend == "rational":
        expected = _as_fraction(gold)
        if prediction is None:
            return False
        try:
            return _as_fraction(prediction) == expected
        except (ValueError, ZeroDivisionError, OverflowError):
            return False
    if backend != "math-verify":
        raise ValueError(f"Unknown backend: {backend}")
    _, verify, _, _ = _load_math_verify()
    # Validate gold even if the prediction is missing.
    expected = _parse_math(gold)
    if not expected:
        raise ValueError(f"math-verify could not parse gold answer: {gold!r}")
    if prediction is None:
        return False
    actual = _parse_math(prediction)
    options = {"timeout_seconds": None} if NO_TIMEOUT else {}
    return bool(actual and verify(expected, actual, **options))


# Alternative name often used in notebooks.
check_equivalence = mathematically_equivalent


def evaluate_response(
    response: str, gold: Any, *, truncated: bool = False,
    backend: str = "math-verify"
) -> EvaluationResult:
    gold_answer, gold_method = _gold_and_method(gold)
    boxes = find_boxes(response)
    strict = extract_boxed_answer(response)
    lenient = strict if strict is not None else extract_last_number(response)
    status = ("missing" if not boxes else "unclosed" if not boxes[-1].complete
              else "empty" if strict is None else "valid")
    strict_match = mathematically_equivalent(strict, gold_answer, backend=backend)
    lenient_match = strict_match if lenient == strict else mathematically_equivalent(
        lenient, gold_answer, backend=backend)
    return EvaluationResult(
        strict, lenient, gold_answer, bool(strict_match and not truncated),
        bool(lenient_match and not truncated), strict is not None, bool(truncated),
        extract_reasoning(response), status, gold_method,
    )


def first_present(row: dict[str, Any], keys: Iterable[str], default=None):
    for key in keys:
        if key in row and row[key] is not None and row[key] != "":
            return row[key]
    return default


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def as_int(value: Any) -> int | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        integer = int(value)
        if integer < 0 or float(value) != integer:
            return None
        return integer
    except (TypeError, ValueError, OverflowError):
        return None


def canonical_condition(value: Any) -> str:
    text = str(value).strip()
    aliases = {"HE-short": "HE-terse", "EN-short": "EN-terse", "ZH-short": "ZH-terse",
               "Equation-only": "EQ", "Direct": "DIRECT"}
    return aliases.get(text, text)


def read_records(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".csv":
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise ValueError(f"Missing CSV header: {path}")
            return list(reader)
        if path.suffix.lower() == ".json":
            data = json.load(stream)
            if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
                raise ValueError(f"Expected JSON array of records: {path}")
            return data
        result = []
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            result.append(record)
        return result


def read_inputs(paths: list[str]) -> list[dict[str, Any]]:
    out = []
    for pattern in paths:
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"No files matched: {pattern}")
        for match in matches:
            for row in read_records(match):
                row.setdefault("source_file", match)
                out.append(row)
    if not out:
        raise ValueError("No input records.")
    return out


def write_records(records: list[dict[str, Any]], path: str | Path) -> None:
    """Write JSONL or CSV atomically; retain all original and derived fields."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        # The BOM lets Excel show Hebrew and Chinese correctly in CSV files.
        encoding = "utf-8-sig" if path.suffix.lower() == ".csv" else "utf-8"
        with temp.open("w", encoding=encoding, newline="") as stream:
            if path.suffix.lower() == ".csv":
                names = list(dict.fromkeys(k for row in records for k in row))
                writer = csv.DictWriter(stream, fieldnames=names)
                writer.writeheader()
                for row in records:
                    writer.writerow({k: json.dumps(v, ensure_ascii=False,
                                    allow_nan=False) if isinstance(v, (dict, list))
                                    else v for k, v in row.items()})
            elif path.suffix.lower() == ".json":
                json.dump(records, stream, ensure_ascii=False, indent=2, allow_nan=False)
            else:
                for row in records:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()


def build_dataset_index(
    dataset: str | Path, *, id_field: str | None = None,
    gold_field: str | None = None,
) -> dict[str, Any]:
    index: dict[str, Any] = {}
    for row_number, row in enumerate(read_records(dataset)):
        item_id = first_present(row, (id_field,) if id_field else ID_FIELDS)
        if item_id is None and not id_field:
            item_id = row_number  # no ID column: runner.py uses the 0-based row number
        gold = first_present(row, (gold_field,) if gold_field else
                             ("gold", "gold_solution", "solution", "ground_truth", "answer", "gold_answer"))
        if item_id is None or gold is None:
            raise ValueError("Dataset row lacks ID or gold. Specify --dataset-id-field/--gold-field.")
        key = str(item_id)
        if key in index:
            raise ValueError(f"Duplicate dataset ID: {key}")
        index[key] = gold
    return index


def canonical_response(row: dict[str, Any], response_field: str | None = None) -> str | None:
    """Reconstruct prefill exactly once (explicit prefill_included preferred)."""
    if not response_field and isinstance(row.get("response_complete"), str):
        return row["response_complete"]
    fields = (response_field,) if response_field else RESPONSE_FIELDS
    raw = next((row[k] for k in fields if k in row and row[k] is not None), None)
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError("Response must be a string, not the provider response object.")
    prefill = row.get("prefill")
    if row.get("prefill_used") not in (None, "") and not as_bool(row["prefill_used"]):
        return raw
    if isinstance(prefill, str) and prefill:
        included = row.get("prefill_included")
        if included is not None and included != "":
            return raw if as_bool(included) else prefill + raw
        return raw if raw.startswith(prefill) else prefill + raw
    return raw


def get_usage(row: dict[str, Any]) -> tuple[int | None, int | None, int | None]:
    usage = row.get("usage") or {}
    if isinstance(usage, str):
        try:
            usage = json.loads(usage)
        except ValueError:
            usage = {}
    if not isinstance(usage, dict):
        usage = {}
    prompt = as_int(first_present(row, ("input_tokens", "prompt_tokens"),
                                 first_present(usage, ("prompt_tokens", "input_tokens"))))
    completion = as_int(first_present(row, ("output_tokens", "completion_tokens"),
                                     first_present(usage, ("completion_tokens", "output_tokens"))))
    provider_total = as_int(first_present(row, ("api_total_tokens", "total_tokens"),
                                         usage.get("total_tokens")))
    return prompt, completion, provider_total


def normalize_record(
    row: dict[str, Any], *, dataset_index: dict[str, Any] | None = None,
    id_field: str | None = None, response_field: str | None = None,
    gold_field: str | None = None, backend: str = "math-verify",
) -> dict[str, Any]:
    item_id = first_present(row, (id_field,) if id_field else ID_FIELDS)
    model = first_present(row, ("model", "model_id", "model_name"))
    condition = first_present(row, ("condition", "condition_id", "configuration"))
    if item_id is None or model is None or condition is None:
        raise ValueError("Runner record lacks item ID, model, or condition.")
    item_id, model, condition = str(item_id), str(model), canonical_condition(condition)
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition!r}")
    phase = str(first_present(row, ("phase", "experiment_phase", "split"), "default"))
    sample = str(first_present(row, ("sample_id", "sample_idx", "sample_index", "repeat", "sample"), "0"))
    response = canonical_response(row, response_field)
    status = str(first_present(row, ("status", "api_status"), "ok")).lower()
    error = row.get("error") or row.get("api_error") or row.get("error_message")
    api_failed = status in ERROR_STATUSES or bool(error) or response is None
    reason = str(first_present(row, ("finish_reason", "stop_reason"), "")).lower()
    truncated = as_bool(row.get("truncated")) or reason in TRUNCATION_REASONS
    prompt, completion, provider_total = get_usage(row)
    total = prompt + completion if prompt is not None and completion is not None else None
    # Preserve runner fields and canonicalize key analysis columns.
    result = dict(row)
    result.update(
        item_id=item_id, model=model, condition=condition, phase=phase, sample_id=sample,
        response_complete=response, api_failed=api_failed, truncated=truncated,
        finish_reason=reason or None, input_tokens=prompt, output_tokens=completion,
        total_tokens=total, api_total_tokens=provider_total, token_usage_missing=total is None,
        token_total_mismatch=(provider_total != total) if provider_total is not None
        and total is not None else None,
        verifier_backend=backend,
    )
    gold = first_present(row, (gold_field,) if gold_field else
                          ("gold", "gold_solution", "solution", "ground_truth", "gold_answer"))
    # Dataset is authoritative if supplied; retain original runner gold on raw row.
    if dataset_index is not None:
        if item_id not in dataset_index:
            raise ValueError(f"ID {item_id!r} missing from dataset.")
        gold = dataset_index[item_id]
    if gold is None:
        raise ValueError(f"Missing gold for item {item_id}. Supply --dataset or gold field.")
    result["gold_raw"] = str(gold)
    if api_failed:
        result.update(prediction_strict=None, prediction_lenient=None, correct_strict=None,
                      correct_lenient=None, has_boxed=None, reasoning=None,
                      boxed_status=None, gold_answer=extract_gold_answer(gold),
                      gold_parse_method=_gold_and_method(gold)[1])
    else:
        result.update(asdict(evaluate_response(response, gold, truncated=truncated,
                                               backend=backend)))
    return result


def evaluate_results(
    records: list[dict[str, Any]], *, dataset_index: dict[str, Any] | None = None,
    id_field: str | None = None, response_field: str | None = None,
    gold_field: str | None = None, backend: str = "math-verify",
    expected_conditions: Iterable[str] | None = CONDITIONS,
) -> list[dict[str, Any]]:
    """Score rows and mark model/item/phase ineligibility across all conditions."""
    if backend == "math-verify":
        _load_math_verify()  # fail early rather than silently changing verifier
    out = []
    seen = set()
    per_sample = defaultdict(set)
    ineligible: dict[tuple, set[str]] = defaultdict(set)
    for record in records:
        row = normalize_record(record, dataset_index=dataset_index, id_field=id_field,
                               response_field=response_field, gold_field=gold_field, backend=backend)
        group = (row["phase"], row["model"], row["item_id"])
        sample_group = group + (row["sample_id"],)
        key = sample_group + (row["condition"],)
        if key in seen:
            raise ValueError(f"Duplicate result key {key}. Remove duplicate retries or use sample_id.")
        seen.add(key)
        per_sample[sample_group].add(row["condition"])
        if row["api_failed"]:
            ineligible[group].add("api_failure")
        out.append(row)
    if expected_conditions is not None:
        required = {canonical_condition(c) for c in expected_conditions}
        for sample_group, available in per_sample.items():
            missing = required - available
            if missing:
                ineligible[sample_group[:3]].add("missing_conditions:" + ",".join(sorted(missing)))
    for row in out:
        reasons = sorted(ineligible.get((row["phase"], row["model"], row["item_id"]), ()))
        row["eligible_primary"] = not reasons
        row["exclusion_reason"] = ";".join(reasons) or None
    return out


def summarize(records: list[dict[str, Any]]) -> None:
    eligible = [r for r in records if r["eligible_primary"]]
    print(f"Records: {len(records)} | eligible: {len(eligible)} | "
          f"excluded: {len(records) - len(eligible)} | API failures: "
          f"{sum(r['api_failed'] for r in records)}")
    excluded_items = {(r["phase"], r["model"], r["item_id"])
                      for r in records if not r["eligible_primary"]}
    print(f"Excluded model-item-phase groups: {len(excluded_items)}")
    successful_responses = [r for r in records if not r["api_failed"]]
    for label, subset in (("all successful calls", successful_responses),
                          ("primary eligible calls", eligible)):
        n = len(subset)
        truncated = sum(r["truncated"] is True for r in subset)
        print(f"Truncation ({label}): {truncated}/{n}"
              + (f" ({truncated/n:.4f})" if n else " (not assessable)"))
    print("Gold parsing:", dict(Counter(r["gold_parse_method"] for r in records)))
    print("Missing token usage:", sum(r["token_usage_missing"] for r in records))
    print("Mismatched provider token totals:", sum(r["token_total_mismatch"] is True for r in records))
    group_by = defaultdict(list)
    for row in eligible:
        group_by[(row["phase"], row["model"], row["condition"])].append(row)
    for key, rows in sorted(group_by.items()):
        n = len(rows)
        strict = sum(r["correct_strict"] is True for r in rows)
        lenient = sum(r["correct_lenient"] is True for r in rows)
        truncated = sum(r["truncated"] is True for r in rows)
        print(" | ".join(key), f"| n={n} strict={strict/n:.3f} lenient={lenient/n:.3f}"
              f" truncated={truncated}/{n} ({truncated/n:.4f})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", nargs="+", required=True, help="JSONL/JSON/CSV paths or globs")
    parser.add_argument("--dataset", help="CSV with gold answers (optional if embedded in results)")
    parser.add_argument("--output", required=True, help="Output JSONL/JSON/CSV")
    parser.add_argument("--id-field")
    parser.add_argument("--dataset-id-field")
    parser.add_argument("--response-field")
    parser.add_argument("--gold-field", help="Gold column in dataset or runner result")
    parser.add_argument("--backend", choices=("math-verify", "rational"), default="math-verify")
    parser.add_argument("--allow-incomplete", action="store_true", help="Pilot/debug only")
    parser.add_argument("--expected-conditions", nargs="+", default=list(CONDITIONS))
    args = parser.parse_args(argv)
    if args.backend != "math-verify":
        print("WARNING: rational backend is for debugging; not the registered verifier.",
              file=sys.stderr)
    try:
        index = build_dataset_index(args.dataset, id_field=args.dataset_id_field,
                                    gold_field=args.gold_field) if args.dataset else None
        result = evaluate_results(read_inputs(args.input), dataset_index=index,
                                  id_field=args.id_field, response_field=args.response_field,
                                  gold_field=args.gold_field, backend=args.backend,
                                  expected_conditions=None if args.allow_incomplete
                                  else args.expected_conditions)
        write_records(result, args.output)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    summarize(result)
    print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
