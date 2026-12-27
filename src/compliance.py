"""Offline compliance evaluation for PREREG.md §5.

Run from project root after evaluate.py:
    python src/compliance.py --input results/evaluated.jsonl \
      --output results/analysis_ready.csv

Default thresholds: target-script share >= .80; terse/full output tokens
<= .70; EQ letters/non-space characters <= .25. Change only after the
registered pilot audit and document any change. Optional fastText model:
    python -m pip install fasttext-wheel
    python src/compliance.py --input results/evaluated.jsonl \
      --output results/analysis_ready.jsonl --fasttext-model /path/lid.176.ftz

No API calls. Script detection uses the standard Python Unicode database.
Numeric coverage is a proxy, not proof of logical step omission. Chinese
number words, fractions written as words and other non-digit expressions
are not automatically normalized. Manual style validation is separate.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

# Works as a script from src/ and as a module (python -m src.compliance).
try:
    from .evaluate import (
        NUMBER_RE, GOLD_MARKER_RE, as_bool, as_int, canonical_condition,
        extract_reasoning as _extract_reasoning, find_boxes, first_present,
        normalize_text, read_inputs, write_records,
    )
except ImportError:
    from evaluate import (
        NUMBER_RE, GOLD_MARKER_RE, as_bool, as_int, canonical_condition,
        extract_reasoning as _extract_reasoning, find_boxes, first_present,
        normalize_text, read_inputs, write_records,
    )

Language = Literal["he", "en", "zh"]
LANGUAGE_THRESHOLD = 0.80
COMPRESSION_THRESHOLD = 0.70
EQ_LETTER_THRESHOLD = 0.25
PREFIX_RE = re.compile(r"^\s*(?:פתרון\s*[:：]|solution\s*[:：]|解\s*[:：])\s*",
                       flags=re.IGNORECASE)
SCRIPTS = ("he", "en", "zh", "other")
NATIVE_LABELS = {"he": "Hebrew", "en": "Latin", "zh": "Han", "other": "Other"}
OP_RE = re.compile(r"\\(?:times|cdot|div|pm|mp|frac)\b|[+\-−×*÷/]")


@dataclass(frozen=True)
class LanguageResult:
    target_letters: int
    total_letters: int
    ratio: float | None
    compliant: bool | None
    distribution: dict[str, int]


def strip_prefix(text: str) -> str:
    """Exclude the known template/prefill heading from the scored content."""
    return PREFIX_RE.sub("", text, count=1)


def _remove_boxes(text: str) -> str:
    """Exclude boxed content (including earlier boxes) from script measures."""
    ranges = [(b.start, b.end) for b in find_boxes(text)]
    if not ranges:
        return text
    # Boxes can be nested; merge overlapping spans.
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    out, last = [], 0
    for start, end in merged:
        out.extend([text[last:start], " "])
        last = end
    out.append(text[last:])
    return "".join(out)


def extract_reasoning(response: str) -> str:
    """Return visible solution text, excluding answer boxes and known headings."""
    return strip_prefix(_remove_boxes(_extract_reasoning(response))).strip()


def _script(char: str) -> str | None:
    """Assign letters to scripts using Unicode names, not language inference."""
    if not char.isalpha():
        return None
    name = unicodedata.name(char, "")
    if "HEBREW" in name:
        return "he"
    if "LATIN" in name:
        return "en"
    if ("CJK UNIFIED IDEOGRAPH" in name or "CJK COMPATIBILITY IDEOGRAPH" in name
            or name == "IDEOGRAPHIC NUMBER ZERO"):
        return "zh"
    return "other"


def get_script_distribution(reasoning: str) -> dict[str, int]:
    """Counts of Hebrew, Latin, Han and other letters; ignore marks/digits."""
    counts = dict.fromkeys(SCRIPTS, 0)
    cleaned = strip_prefix(_remove_boxes(reasoning))
    # Do not interpret LaTeX control words as English linguistic letters.
    cleaned = re.sub(r"\\[A-Za-z]+", " ", cleaned)
    for char in unicodedata.normalize("NFC", cleaned):
        script = _script(char)
        if script is not None:
            counts[script] += 1
    return counts


def language_compliance(
    reasoning: str, target: Language, *, threshold: float = LANGUAGE_THRESHOLD,
) -> LanguageResult:
    if target not in ("he", "en", "zh") or not 0 <= threshold <= 1:
        raise ValueError("Unknown language or invalid threshold.")
    distribution = get_script_distribution(reasoning)
    total = sum(distribution.values())
    count = distribution[target]
    ratio = count / total if total else None
    return LanguageResult(count, total, ratio, ratio >= threshold if ratio is not None
                          else None, distribution)


check_language_compliance = language_compliance


def load_fasttext(path: str | Path):
    try:
        import fasttext
    except ImportError as exc:
        raise RuntimeError("Install fasttext-wheel to enable optional fastText checks.") from exc
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"fastText model not found: {path}")
    return fasttext.load_model(str(path))


def detect_language_fasttext(reasoning: str, model: Any) -> tuple[str | None, float | None]:
    """Secondary check only; never used to override script-based compliance."""
    text = " ".join(strip_prefix(_remove_boxes(reasoning)).split())
    if not any(char.isalpha() for char in text):
        return None, None
    labels, probabilities = model.predict(text, k=1)
    if len(labels) == 0:
        return None, None
    return str(labels[0]).removeprefix("__label__"), float(probabilities[0])


def compression_ratio(terse_tokens: int | None, full_tokens: int | None) -> float | None:
    if terse_tokens is None or full_tokens is None or terse_tokens < 0 or full_tokens <= 0:
        return None
    return terse_tokens / full_tokens


calculate_compression_ratio = compression_ratio


def check_terse_compliance(terse_tokens: int | None, full_tokens: int | None,
                           *, threshold: float = COMPRESSION_THRESHOLD) -> bool | None:
    """Compression target only; not a linguistic classifier of telegraphic style."""
    if threshold < 0:
        raise ValueError("Compression threshold must be nonnegative.")
    ratio = compression_ratio(terse_tokens, full_tokens)
    return None if ratio is None else ratio <= threshold


def _number_values(text: str) -> set[Fraction]:
    """Normalize digit-based literals and simple fractions to exact rationals.

    For this proxy fractions written with / or LaTeX frac are treated as one
    value. This avoids falsely counting numerator/denominator as extra steps.
    """
    text = normalize_text(text)
    # Capture simple numeric LaTeX fractions before looking for ordinary numbers.
    frac_re = re.compile(r"\\(?:dfrac|tfrac|frac)\s*\{\s*([-+]?\d+)\s*\}\s*\{\s*(\d+)\s*\}")
    plain_frac_re = re.compile(r"(?<![\d.])([-+]?\d+)\s*/\s*(\d+)(?![\d.])")
    out: set[Fraction] = set()

    def consume(match):
        try:
            out.add(Fraction(int(match.group(1)), int(match.group(2))))
        except (ValueError, ZeroDivisionError, OverflowError):
            pass
        return " " * len(match.group())

    text = frac_re.sub(consume, text)
    text = plain_frac_re.sub(consume, text)
    for match in NUMBER_RE.finditer(text):
        token = match.group().replace(",", "")
        if len(token) > 100:
            continue
        try:
            # Guard against absurd scientific exponents in malformed model text.
            if ("e" in token.lower() and abs(int(token.lower().split("e")[1])) > 1000):
                continue
            out.add(Fraction(token))
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
    return out


def extract_numbers(text: str) -> set[Fraction]:
    return _number_values(text)


def _gold_reasoning(gold_solution: str) -> str:
    """Exclude the final answer marker or final answer box from gold text.

    If the dataset has neither marker nor box, the final numeric token is
    omitted. A bare numeric gold then has no assessable intermediate values.
    """
    markers = list(GOLD_MARKER_RE.finditer(gold_solution))
    if markers:
        return gold_solution[:markers[-1].start()].strip()
    if find_boxes(gold_solution):
        return _extract_reasoning(gold_solution)
    normalized = normalize_text(gold_solution)
    matches = list(NUMBER_RE.finditer(normalized))
    if matches:
        last = matches[-1]
        return (normalized[:last.start()] + " " + normalized[last.end():]).strip()
    return normalized


def coverage_details(reasoning: str, gold_solution: str) -> dict[str, Any]:
    reference = _number_values(_gold_reasoning(gold_solution))
    produced = _number_values(reasoning)
    covered = reference & produced
    missing = reference - produced
    def strings(values):
        return [str(value) for value in sorted(values)]
    return {
        "intermediate_reference_count": len(reference),
        "intermediate_covered_count": len(covered),
        "intermediate_value_coverage": len(covered) / len(reference) if reference else None,
        "intermediate_reference_values": strings(reference),
        "intermediate_covered_values": strings(covered),
        "intermediate_missing_values": strings(missing),
    }


def intermediate_value_coverage(reasoning: str, gold_solution: str) -> float | None:
    return coverage_details(reasoning, gold_solution)["intermediate_value_coverage"]


calculate_step_coverage = intermediate_value_coverage


def check_step_omission(terse_covered: int | None, full_covered: int | None) -> bool | None:
    """Registered proxy: at least one fewer covered value, *not* a proof."""
    if terse_covered is None or full_covered is None:
        return None
    return terse_covered < full_covered


def count_arithmetic_operators(reasoning: str) -> int:
    """Approximate operator count; signs/unary minus may be counted."""
    return len(OP_RE.findall(reasoning))


def equation_letter_ratio(reasoning: str) -> float | None:
    # Strip LaTeX commands (operators such as \times are not natural-language
    # words); leave their arguments. This preprocessing is logged in the code.
    text = re.sub(r"\\[A-Za-z]+", " ", strip_prefix(_remove_boxes(reasoning)))
    chars = [c for c in text if not c.isspace()]
    return sum(c.isalpha() for c in chars) / len(chars) if chars else None


def eq_compliance(reasoning: str, *, threshold: float = EQ_LETTER_THRESHOLD) -> bool | None:
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid EQ threshold.")
    ratio = equation_letter_ratio(reasoning)
    return ratio <= threshold if ratio is not None else None


check_equation_compliance = eq_compliance


def direct_compliance(response: str) -> bool:
    """Optional format diagnostic: exactly one complete numeric answer box."""
    text = response.strip()
    boxes = find_boxes(text)
    if len(boxes) != 1:
        return False
    b = boxes[0]
    if not b.complete or not b.content or b.start != 0 or b.end != len(text):
        return False
    value = normalize_text(b.content)
    if NUMBER_RE.fullmatch(value):
        return True
    return bool(re.fullmatch(r"[-+]?\d+\s*/\s*\d+|\\(?:frac|dfrac|tfrac)\{\d+\}\{\d+\}", value))


check_direct_compliance = direct_compliance


def _key(row: dict[str, Any]) -> tuple[str, str, str, str, str]:
    model = first_present(row, ("model", "model_id"))
    item = first_present(row, ("item_id", "id", "question_id"))
    condition = first_present(row, ("condition", "condition_id"))
    if model is None or item is None or condition is None:
        raise ValueError("Evaluated row lacks model, item_id or condition.")
    return (str(row.get("phase") or "default"), str(model), str(item),
            str(first_present(row, ("sample_id", "sample_idx"), "0")),
            canonical_condition(condition))


def apply_compliance(
    records: list[dict[str, Any]], *, language_threshold: float = LANGUAGE_THRESHOLD,
    compression_threshold: float = COMPRESSION_THRESHOLD,
    eq_threshold: float = EQ_LETTER_THRESHOLD, fasttext_model=None,
) -> list[dict[str, Any]]:
    if not 0 <= language_threshold <= 1 or not 0 <= eq_threshold <= 1 or compression_threshold < 0:
        raise ValueError("Invalid thresholds.")
    out = []
    index: dict[tuple, dict[str, Any]] = {}
    for original in records:
        row = dict(original)
        key = _key(row)
        if key in index:
            raise ValueError(f"Duplicate evaluated record: {key}")
        phase, model, item, sample, condition = key
        if condition not in ("HE-full", "HE-terse", "EN-full", "EN-terse", "ZH-full", "ZH-terse", "EQ", "DIRECT"):
            raise ValueError(f"Unknown condition: {condition}")
        if condition in ("EQ", "DIRECT"):
            target = None
            style = "equations" if condition == "EQ" else "direct"
        else:
            prefix, style = condition.split("-")
            target = prefix.lower()
        complete = row.get("response_complete")
        if complete is None:
            # evaluate.py normally always supplies this field.
            complete = row.get("response")
        failed = as_bool(row.get("api_failed")) or complete is None
        reasoning = None if failed else extract_reasoning(str(complete))
        row.update(condition=condition, phase=phase, model=model, item_id=item,
                   sample_id=sample, target_language=target, reasoning_style=style,
                   compliance_reasoning=reasoning,
                   language_threshold=language_threshold,
                   compression_threshold=compression_threshold, eq_threshold=eq_threshold,
                   target_script_letters=None, all_script_letters=None,
                   script_distribution=None, language_ratio=None, language_assessable=None,
                   language_compliant=None, fasttext_language=None, fasttext_confidence=None,
                   fasttext_agrees=None, eq_letter_ratio=None, eq_compliant=None,
                   direct_compliant=None, arithmetic_operator_count=None,
                   intermediate_reference_count=None, intermediate_covered_count=None,
                   intermediate_value_coverage=None, intermediate_reference_values=None,
                   intermediate_covered_values=None, intermediate_missing_values=None,
                   paired_full_output_tokens=None, paired_full_coverage=None,
                   paired_full_truncated=None, compression_ratio=None,
                   compression_success=None, terse_compliant=None,
                   intermediate_coverage_delta=None, intermediate_coverage_drop=None,
                   step_omission_proxy=None, manual_style_compliant=None,
                   protocol_compliant=None)
        if not failed:
            assert reasoning is not None
            row["arithmetic_operator_count"] = count_arithmetic_operators(reasoning)
            if target:
                lang = language_compliance(reasoning, target, threshold=language_threshold)
                row.update(target_script_letters=lang.target_letters,
                           all_script_letters=lang.total_letters,
                           script_distribution=lang.distribution, language_ratio=lang.ratio,
                           language_assessable=lang.ratio is not None,
                           # No letters cannot satisfy a required reasoning language.
                           language_compliant=bool(lang.compliant))
                if fasttext_model is not None:
                    detected, confidence = detect_language_fasttext(reasoning, fasttext_model)
                    row.update(fasttext_language=detected, fasttext_confidence=confidence,
                               fasttext_agrees=(detected == target) if detected is not None else None)
            if condition == "EQ":
                ratio = equation_letter_ratio(reasoning)
                row.update(eq_letter_ratio=ratio, eq_compliant=ratio is not None and ratio <= eq_threshold)
            if condition == "DIRECT":
                row["direct_compliant"] = direct_compliance(str(complete))
            gold = row.get("gold_raw")
            if gold is not None and condition != "DIRECT":
                row.update(coverage_details(reasoning, str(gold)))
        out.append(row)
        index[key] = row

    # Stage 2: pair terse and full strictly within model, phase, item, sample and language.
    for row in out:
        key = _key(row)
        if row["reasoning_style"] != "terse" or row["compliance_reasoning"] is None:
            continue
        full_condition = row["condition"].replace("-terse", "-full")
        full = index.get(key[:4] + (full_condition,))
        if full is None or full["compliance_reasoning"] is None:
            continue
        full_tokens = as_int(full.get("output_tokens"))
        terse_tokens = as_int(row.get("output_tokens"))
        ratio = compression_ratio(terse_tokens, full_tokens)
        t_cov, f_cov = row["intermediate_value_coverage"], full["intermediate_value_coverage"]
        t_count, f_count = row["intermediate_covered_count"], full["intermediate_covered_count"]
        omission = check_step_omission(t_count, f_count) if t_cov is not None and f_cov is not None else None
        row.update(paired_full_output_tokens=full_tokens, paired_full_coverage=f_cov,
                   paired_full_truncated=as_bool(full.get("truncated")), compression_ratio=ratio,
                   compression_success=ratio <= compression_threshold if ratio is not None else None,
                   # Kept for compatibility with the prereg; same operational ratio.
                   terse_compliant=ratio <= compression_threshold if ratio is not None else None,
                   intermediate_coverage_delta=t_cov-f_cov if t_cov is not None and f_cov is not None else None,
                   intermediate_coverage_drop=f_count-t_count if omission is not None else None,
                   step_omission_proxy=omission)
    # For the registered compliant-only sensitivity analysis; keep all rows.
    for row in out:
        if row["compliance_reasoning"] is None:
            continue
        style = row["reasoning_style"]
        if style == "full":
            row["protocol_compliant"] = row["language_compliant"]
        elif style == "terse":
            row["protocol_compliant"] = (
                bool(row["language_compliant"] and row["compression_success"])
                if row["compression_success"] is not None else None
            )
        elif style == "equations":
            row["protocol_compliant"] = row["eq_compliant"]
        else:
            row["protocol_compliant"] = row["direct_compliant"]
    return out


def summarize(records: list[dict[str, Any]]) -> None:
    eligible = [row for row in records if as_bool(row.get("eligible_primary", True))]
    print(f"Records: {len(records)} | eligible: {len(eligible)}")
    groups = defaultdict(list)
    for row in eligible:
        groups[(row["phase"], row["model"], row["condition"])].append(row)
    fields = ("language_compliant", "compression_success", "eq_compliant",
              "direct_compliant", "step_omission_proxy", "protocol_compliant")
    for key, rows in sorted(groups.items()):
        metrics = []
        for field in fields:
            values = [r[field] for r in rows if r.get(field) is not None]
            if values:
                metrics.append(f"{field}={sum(v is True for v in values)/len(values):.3f} (n={len(values)})")
        print(" | ".join(key), f"| n={len(rows)}", "| " + ", ".join(metrics))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", nargs="+", required=True, help="Evaluated JSONL/JSON/CSV paths")
    parser.add_argument("--output", required=True, help="Analysis-ready JSONL/JSON/CSV")
    parser.add_argument("--language-threshold", type=float, default=LANGUAGE_THRESHOLD)
    parser.add_argument("--compression-threshold", type=float, default=COMPRESSION_THRESHOLD)
    parser.add_argument("--eq-threshold", type=float, default=EQ_LETTER_THRESHOLD)
    parser.add_argument("--fasttext-model", help="Optional local fastText LID model")
    args = parser.parse_args(argv)
    try:
        ft = load_fasttext(args.fasttext_model) if args.fasttext_model else None
        rows = apply_compliance(read_inputs(args.input), language_threshold=args.language_threshold,
                                compression_threshold=args.compression_threshold,
                                eq_threshold=args.eq_threshold, fasttext_model=ft)
        write_records(rows, args.output)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Compliance evaluation failed: {exc}", file=sys.stderr)
        return 1
    summarize(rows)
    print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
