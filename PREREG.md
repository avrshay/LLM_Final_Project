# Pre-registration

Fixed before the main run. Changes are allowed only where marked (§10).

## 1. Data
- Dataset: AlephBench `gsm8k_heb` (984 items), file `gsm8k_heb_split.csv`.
- `split`: random 600 train / 384 test, seed 42.
- `small_scale_split`: nested 183 train / 117 test, seed 43. The rest are `excluded`.
- The test set is not inspected until the final evaluation. The pilot uses 20 train items only.

## 2. Conditions
- Reasoning: {HE, EN, ZH} × {full, terse} = 6 conditions.
- `EQ`: equation-only reasoning.
- `DIRECT`: answer only, no reasoning.
- Baseline: `HE-full`.
- Every condition receives a Hebrew question and a system prompt written in Hebrew, specifying the requested reasoning language and reasoning style. The final answer is returned in a fixed numeric format using `\boxed{}`.
- Each condition also includes one solved example (1-shot) in the requested reasoning language and style. Prefill is off for the pilot. If compliance is poor, it may be turned on for all conditions of a model at once.
- Fallback: if the pilot shows language compliance below 80% for a condition, the system prompt switches to the target language for all conditions. This is logged and reported as part of the prompting strategy.

## 3. Models and decoding
- Three non-reasoning models: one Qwen-family, one Llama-family, one small (~8B). Exact versions are fixed after the pilot and logged. Qwen3 models are hybrid: thinking is turned off (`enable_thinking=false`), and the system prompt is not changed.
- Main run: temperature 0, one sample per item.
- `max_tokens`: the same cap for all conditions (default 2048).

## 4. Correctness
- Prediction: the last `\boxed{}` in the response.
- Primary metric (strict): a missing `\boxed{}` counts as wrong.
- Secondary metric (lenient): fall back to the last number in the response.
- Gold: the final number in `gold` (the marker format is verified on the data).
- Equivalence: `math-verify`.
- A response truncated at `max_tokens` counts as wrong; the truncation rate is reported.

## 5. Compliance
**Language (HE/EN/ZH conditions).** Share of letters in the target script, computed over the reasoning text without digits, symbols, whitespace or `\boxed{}` content. Compliant if ≥ 80%. A response with fewer than 10 letters has no linguistic content and is N/A: it is neither compliant nor non-compliant, and is left out of the compliance rate (including the §2 fallback). fastText is reported as a secondary check only.

**Compression success (terse conditions, all items).** Compression ratio = output tokens (terse) / output tokens (full), paired on the same item, model and language. Success if ratio ≤ 0.70.

**Style compliance (terse conditions, manual sample).** For each terse condition × model, 10 randomly sampled responses (seed 45). A response is telegraphic if it meets all three checks: (1) mostly fragments, not full sentences; (2) no connectives or explanatory prose ("therefore", "so we get", etc.); (3) no restating of the question. Both team members rate an overlapping set of 30 responses, and agreement is reported (Cohen's κ). Style compliance is descriptive and is not used to filter responses.

**Intermediate-value coverage (proxy for step omission).** Coverage = share of the numbers in the gold solution that appear in the reasoning. A value can be missing without a step being skipped (e.g. `(5+3)×2=16` drops the 8 but keeps the step), so coverage is only a proxy. A terse response is flagged as a *possible omission* if, compared with the full response for the same item, it has both lower coverage and fewer arithmetic operators. Whether a step was actually omitted is decided in the manual failure analysis.

**EQ.** Compliant if letters make up ≤ 25% of non-space characters.

## 6. Cost–accuracy criterion
- Primary cost: total tokens (input + output) per item, including the system prompt and the example.
- Secondary cost: output tokens only.
- Non-inferiority: the lower bound of the 95% bootstrap CI of Δaccuracy vs `HE-full` is > −3 pp.
- Meaningful saving: total tokens reduced by ≥ 30% vs `HE-full`.
- A condition is **worth it** only if it is non-inferior **and** achieves a meaningful saving.
- With n = 117, most results are expected to be inconclusive. This is reported; the margin is not changed.

## 7. Statistics
- Primary tests: 7 conditions vs `HE-full` × 3 models = 21 exact McNemar tests on accuracy, with Holm correction at α = 0.05.
- Token differences: bootstrap 95% CI (10,000 resamples) of the mean paired ratio.
- Slices (difficulty, problem length, model) are exploratory and uncorrected. They are not used for primary claims.

## 8. Missing data and non-compliance
- API errors: retry up to 3 times. If the call still fails, the item is dropped from all conditions for that model, and the count is reported.
- Primary analysis includes all responses. Secondary analysis uses compliant responses only, where compliant means language compliance and, for terse conditions, compression success. Style compliance is measured on a sample only, so it is not used for this filter. A response whose language is N/A (§5) passes the language check, so it is included if its other checks pass. The secondary analysis is run twice, with and without the N/A responses, and any difference in conclusions is reported.

## 9. Adaptive router (phase 2)
- Built on train only, using difficulty features (question length, count of numbers, keywords, optional cheap probe) and the model.
- Rule: for each model × difficulty bin, pick the cheapest condition that meets the criterion in §6 on train.
- Evaluated once on test, against always-`HE-full`, always-cheapest, random choice and an oracle. Probe tokens count toward the router's cost.

## 10. Changes allowed after the pilot
Only these may change: prompts, model versions, `max_tokens`, the system-prompt fallback in §2, and the compliance thresholds in §5 (only if a manual check of 20 responses shows more than 2 misclassified).
