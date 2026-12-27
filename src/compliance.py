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

Manual audit (updated PREREG):
    python src/compliance.py --input results/evaluated.jsonl \
      --output results/analysis_ready.csv --manual-sample-dir results/style_audit \
      --manual-dataset data/gsm8k_heb_split.csv --manual-phase test
After the two raters fill in the generated CSVs with 0/1 labels:
    python src/compliance.py --input results/evaluated.jsonl \
      --output results/analysis_ready.csv \
      --manual-manifest results/style_audit/style_manifest.jsonl \
      --manual-ratings results/style_audit/style_rater1.csv results/style_audit/style_rater2.csv

No API calls. Script detection uses the standard Python Unicode database.
Numeric coverage is a proxy, not proof of logical step omission. Chinese
number words, fractions written as words and other non-digit expressions
are not automatically normalized. Manual style validation is separate.
"""
from __future__ import annotations

import argparse
import json
import random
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
MIN_LANGUAGE_LETTERS = 10  # fewer letters: no linguistic content (N/A)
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
    compliant = ratio >= threshold if total >= MIN_LANGUAGE_LETTERS else None
    return LanguageResult(count, total, ratio, compliant, distribution)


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


def check_step_omission(
    terse_coverage: float | None, full_coverage: float | None,
    terse_operators: int | None, full_operators: int | None,
) -> bool | None:
    """Updated prereg §5: both lower coverage AND fewer operators."""
    if any(x is None for x in (terse_coverage, full_coverage,
                               terse_operators, full_operators)):
        return None
    return terse_coverage < full_coverage and terse_operators < full_operators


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
                   language_compliant=None, language_status=None, fasttext_language=None, fasttext_confidence=None,
                   fasttext_agrees=None, eq_letter_ratio=None, eq_compliant=None,
                   direct_compliant=None, arithmetic_operator_count=None,
                   intermediate_reference_count=None, intermediate_covered_count=None,
                   intermediate_value_coverage=None, intermediate_reference_values=None,
                   intermediate_covered_values=None, intermediate_missing_values=None,
                   paired_full_output_tokens=None, paired_full_coverage=None,
                   paired_full_truncated=None, compression_ratio=None,
                   compression_success=None, terse_compliant=None,
                   intermediate_coverage_delta=None, intermediate_coverage_drop=None,
                   paired_full_arithmetic_operator_count=None,
                   arithmetic_operator_delta=None,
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
                           language_assessable=lang.compliant is not None,
                           language_compliant=lang.compliant,  # None = N/A
                           language_status={True: "pass", False: "fail", None: "na"}[lang.compliant])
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
        t_ops, f_ops = row["arithmetic_operator_count"], full["arithmetic_operator_count"]
        omission = check_step_omission(t_cov, f_cov, t_ops, f_ops)
        row.update(paired_full_output_tokens=full_tokens, paired_full_coverage=f_cov,
                   paired_full_truncated=as_bool(full.get("truncated")), compression_ratio=ratio,
                   compression_success=ratio <= compression_threshold if ratio is not None else None,
                   # Kept for compatibility with the prereg; same operational ratio.
                   terse_compliant=ratio <= compression_threshold if ratio is not None else None,
                   intermediate_coverage_delta=t_cov-f_cov if t_cov is not None and f_cov is not None else None,
                   intermediate_coverage_drop=f_count-t_count if t_cov is not None and f_cov is not None else None,
                   paired_full_arithmetic_operator_count=f_ops,
                   arithmetic_operator_delta=t_ops-f_ops if t_ops is not None and f_ops is not None else None,
                   step_omission_proxy=omission)
    # For the registered compliant-only sensitivity analysis; keep all rows.
    for row in out:
        if row["compliance_reasoning"] is None:
            continue
        style = row["reasoning_style"]
        # N/A language breaks no instruction, so it counts as compliant here.
        # Filter on language_status == "na" for the sensitivity analysis.
        language_ok = row["language_status"] != "fail"
        if style == "full":
            row["protocol_compliant"] = language_ok
        elif style == "terse":
            # Without a paired full response compression is unknown: None.
            compressed = row["compression_success"]
            row["protocol_compliant"] = (False if not language_ok or compressed is False
                                         else None if compressed is None else True)
        elif style == "equations":
            row["protocol_compliant"] = row["eq_compliant"]
        else:
            row["protocol_compliant"] = row["direct_compliant"]
    return out


# §5: manual linguistic style audit. It is separate from numeric compression.
STYLE_CRITERIA = (
    "mostly_fragments",
    "no_connectives_or_explanations",
    "no_question_restatement",
)
STYLE_SAMPLE_SEED = 45
STYLE_SAMPLES_PER_GROUP = 10
STYLE_OVERLAP = 30
TERSE_CONDITIONS = ("HE-terse", "EN-terse", "ZH-terse")


def _load_questions(path: str | None, id_field: str | None = None,
                    question_field: str | None = None) -> dict[str, str]:
    if path is None:
        return {}
    result = {}
    for row_number, row in enumerate(read_inputs([path])):
        item = first_present(row, (id_field,) if id_field else
                             ("item_id", "question_id", "id", "idx", "index"))
        if item is None and not id_field:
            item = row_number  # no ID column: runner.py uses the 0-based row number
        question = first_present(row, (question_field,) if question_field else
                                 ("question", "question_he", "query", "problem", "input", "text"))
        if item is None or question is None:
            raise ValueError("Manual dataset needs item ID and question columns. "
                             "Set --manual-id-field/--manual-question-field.")
        key = str(item)
        if key in result:
            raise ValueError(f"Duplicate item ID in manual dataset: {key}")
        result[key] = str(question)
    return result


def export_style_sample(
    records: list[dict[str, Any]], directory: str | Path, *,
    phase: str | None = None, questions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Draw 10 rows per model x terse condition, 90 total, seed 45.

    Sample only the primary eligible population of one phase, regardless of
    correctness, truncation or language/length compliance. Select 30 overlap
    rows uniformly from the 90, and split the remaining 60 evenly between
    raters. Each rater receives 60 rows. A preassigned primary rater supplies
    one descriptive label per item; both independent labels are retained for
    Cohen's kappa. Never overwrite an existing annotation batch.
    """
    questions = questions or {}
    eligible = [r for r in records if r.get("condition") in TERSE_CONDITIONS
                and as_bool(r.get("eligible_primary", True))
                and not as_bool(r.get("api_failed"))
                and r.get("compliance_reasoning") is not None]
    phases = sorted({str(r["phase"]) for r in eligible})
    if phase is None:
        if len(phases) != 1:
            raise ValueError(f"Choose --manual-phase from {phases}; sample one phase only.")
        phase = phases[0]
    eligible = [r for r in eligible if r["phase"] == phase]
    models = sorted({str(r["model"]) for r in eligible})
    if len(models) != 3:
        raise ValueError(f"Style audit needs the registered three models; got {models}.")
    groups = defaultdict(list)
    for r in eligible:
        groups[(r["model"], r["condition"])].append(r)
    rng = random.Random(STYLE_SAMPLE_SEED)
    selected = []
    for model in models:
        for condition in TERSE_CONDITIONS:
            group = sorted(groups[(model, condition)], key=_key)
            if len(group) < STYLE_SAMPLES_PER_GROUP:
                raise ValueError(f"{model}/{condition} has {len(group)} eligible rows; "
                                 f"need {STYLE_SAMPLES_PER_GROUP} for the style audit.")
            selected.extend(rng.sample(group, STYLE_SAMPLES_PER_GROUP))
    rng.shuffle(selected)
    overlap_indices = set(rng.sample(range(len(selected)), STYLE_OVERLAP))
    unique_indices = [i for i in range(len(selected)) if i not in overlap_indices]
    rng.shuffle(unique_indices)
    # 30 unique for each; balance the preassigned primary ratings of overlap too.
    primary = {i: 1 if j < len(unique_indices)//2 else 2
               for j, i in enumerate(unique_indices)}
    overlap_order = sorted(overlap_indices)
    rng.shuffle(overlap_order)
    primary.update({i: 1 if j < len(overlap_order)//2 else 2
                    for j, i in enumerate(overlap_order)})
    manifest, forms = [], {1: [], 2: []}
    for i, row in enumerate(selected):
        rating_id = f"S{i+1:03d}"
        q = first_present(row, ("question", "question_he", "problem", "input", "text"))
        if q is None:
            q = questions.get(str(row["item_id"]))
        if q is None:
            raise ValueError(f"Question missing for item {row['item_id']}; "
                             "supply --manual-dataset so restatement can be assessed.")
        is_overlap = i in overlap_indices
        assigned = [1, 2] if is_overlap else [primary[i]]
        manifest.append(dict(rating_id=rating_id, phase=row["phase"], model=row["model"],
                             item_id=row["item_id"], sample_id=row["sample_id"],
                             condition=row["condition"], overlap=is_overlap,
                             primary_rater=primary[i], assigned_raters=assigned,
                             question=str(q), reasoning=row["compliance_reasoning"]))
        # Neither model name nor metrics/results are shown to raters.
        form_row = dict(rating_id=rating_id, question=str(q),
                        reasoning=row["compliance_reasoning"],
                        **{name: "" for name in STYLE_CRITERIA}, notes="")
        for rater in assigned:
            forms[rater].append(dict(form_row))
    # Use different deterministic orders for the two forms.
    for rater in (1, 2):
        rng.shuffle(forms[rater])
    directory = Path(directory)
    paths = [directory / "style_manifest.jsonl", directory / "style_rater1.csv",
             directory / "style_rater2.csv"]
    if any(p.exists() for p in paths):
        raise FileExistsError("Style annotation files already exist; use a new directory "
                              "to avoid overwriting independent ratings.")
    write_records(manifest, paths[0])
    write_records(forms[1], paths[1])
    write_records(forms[2], paths[2])
    return dict(phase=phase, seed=STYLE_SAMPLE_SEED, sample_size=len(manifest),
                overlap=STYLE_OVERLAP, rater1=len(forms[1]), rater2=len(forms[2]),
                manifest=str(paths[0]), rater1_file=str(paths[1]), rater2_file=str(paths[2]))


def _binary_label(value: Any, *, location: str) -> bool:
    if value in (True, 1, "1", "true", "True", "yes", "Yes"):
        return True
    if value in (False, 0, "0", "false", "False", "no", "No"):
        return False
    raise ValueError(f"Invalid/missing label at {location}; enter 1 (yes) or 0 (no).")


def _read_rater(path: str, expected: set[str]) -> dict[str, dict[str, bool]]:
    ratings = {}
    for row in read_inputs([path]):
        rating_id = str(row.get("rating_id", ""))
        if rating_id in ratings or rating_id not in expected:
            raise ValueError(f"Duplicate or unexpected rating ID in {path}: {rating_id}")
        labels = {name: _binary_label(row.get(name), location=f"{path}:{rating_id}:{name}")
                  for name in STYLE_CRITERIA}
        labels["telegraphic"] = all(labels.values())
        ratings[rating_id] = labels
    if set(ratings) != expected:
        raise ValueError(f"Incomplete file {path}; missing {sorted(expected - set(ratings))}.")
    return ratings


def cohens_kappa(first: list[bool], second: list[bool]) -> dict[str, Any]:
    """Binary Cohen's kappa; report undefined if marginals imply chance=1."""
    if len(first) != len(second) or not first:
        raise ValueError("Kappa needs equal nonempty paired vectors.")
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second)) / n
    pa, pb = sum(first) / n, sum(second) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    return dict(n=n, kappa=kappa, observed_agreement=observed,
                expected_agreement=expected, both_yes=sum(a and b for a,b in zip(first,second)),
                both_no=sum(not a and not b for a,b in zip(first,second)))


def import_style_ratings(
    records: list[dict[str, Any]], manifest_path: str,
    rater1_path: str, rater2_path: str,
) -> dict[str, Any]:
    """Join independent ratings and return descriptive rates + agreement.

    Only sampled rows receive a manual label. The preassigned primary rater
    avoids giving overlap double weight. Manual ratings never alter
    protocol_compliant or eligible_primary.
    """
    manifest = read_inputs([manifest_path])
    if len(manifest) != 90 or len({m["rating_id"] for m in manifest}) != 90:
        raise ValueError("Expected the registered 90 unique style-sample IDs.")
    expected = {rater: {m["rating_id"] for m in manifest if rater in m["assigned_raters"]}
                for rater in (1, 2)}
    overlap = sorted(expected[1] & expected[2])
    if len(overlap) != STYLE_OVERLAP or any(len(v) != 60 for v in expected.values()):
        raise ValueError("Expected 60 ratings per rater with exactly 30 shared IDs.")
    labels = {1: _read_rater(rater1_path, expected[1]),
              2: _read_rater(rater2_path, expected[2])}
    index = {_key(row): row for row in records}
    groups = defaultdict(list)
    for m in manifest:
        key = _key(m)
        if key not in index:
            raise ValueError(f"Sampled result not found in analysis records: {key}")
        row = index[key]
        if row.get("compliance_reasoning") != m.get("reasoning"):
            raise ValueError(f"Sampled response has changed since annotation: {key}")
        rating_id = m["rating_id"]
        primary = int(m["primary_rater"])
        first = labels[1].get(rating_id)
        second = labels[2].get(rating_id)
        final = labels[primary][rating_id]["telegraphic"]
        row.update(manual_style_compliant=final, manual_style_rating_id=rating_id,
                   manual_style_primary_rater=primary, manual_style_rater1=first,
                   manual_style_rater2=second,
                   manual_style_disagreement=(first["telegraphic"] != second["telegraphic"])
                   if first is not None and second is not None else None)
        groups[(m["model"], m["condition"])].append(final)
    agreement = {metric: cohens_kappa([labels[1][i][metric] for i in overlap],
                                     [labels[2][i][metric] for i in overlap])
                 for metric in (*STYLE_CRITERIA, "telegraphic")}
    rates = [{"model": model, "condition": condition, "n": len(values),
              "style_compliant": sum(values), "style_compliance_rate": sum(values)/len(values)}
             for (model, condition), values in sorted(groups.items())]
    return dict(sample_size=90, overlap=STYLE_OVERLAP, seed=STYLE_SAMPLE_SEED,
                agreement=agreement, rates=rates,
                label_rule="all three criteria; one preassigned primary rater per response",
                secondary_filter_uses_style=False)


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
    parser.add_argument("--manual-sample-dir", help="Export 90-item style audit + two rating forms")
    parser.add_argument("--manual-phase", help="Phase to sample if input includes multiple phases")
    parser.add_argument("--manual-dataset", help="CSV with Hebrew questions if runner does not store them")
    parser.add_argument("--manual-id-field", help="Item ID column of manual dataset")
    parser.add_argument("--manual-question-field", help="Question column of manual dataset")
    parser.add_argument("--manual-manifest", help="Previously exported style_manifest.jsonl")
    parser.add_argument("--manual-ratings", nargs=2, metavar=("RATER1", "RATER2"),
                        help="Completed rating CSVs in rater1/rater2 order")
    parser.add_argument("--manual-report", help="Output JSON summary of kappa and descriptive rates")
    args = parser.parse_args(argv)
    if bool(args.manual_manifest) != bool(args.manual_ratings):
        parser.error("--manual-manifest and --manual-ratings must be provided together.")
    if args.manual_sample_dir and args.manual_ratings:
        parser.error("Export the sample and import its completed ratings in separate runs.")
    try:
        ft = load_fasttext(args.fasttext_model) if args.fasttext_model else None
        rows = apply_compliance(read_inputs(args.input), language_threshold=args.language_threshold,
                                compression_threshold=args.compression_threshold,
                                eq_threshold=args.eq_threshold, fasttext_model=ft)
        if args.manual_sample_dir:
            questions = _load_questions(args.manual_dataset, args.manual_id_field,
                                        args.manual_question_field)
            sample = export_style_sample(rows, args.manual_sample_dir,
                                         phase=args.manual_phase, questions=questions)
            print("Style audit sample:", json.dumps(sample, ensure_ascii=False))
        if args.manual_ratings:
            report = import_style_ratings(rows, args.manual_manifest, *args.manual_ratings)
            report_path = args.manual_report or str(Path(args.output).with_suffix(".style_report.json"))
            write_records([report], report_path)
            print("Cohen's kappa (telegraphic):", report["agreement"]["telegraphic"])
            print(f"Style audit report: {report_path}")
        write_records(rows, args.output)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Compliance evaluation failed: {exc}", file=sys.stderr)
        return 1
    summarize(rows)
    print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
