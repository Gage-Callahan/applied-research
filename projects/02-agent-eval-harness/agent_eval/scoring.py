"""Deterministic scoring and a failure taxonomy.

Two decisions worth defending:

**No LLM judge.** A judge model introduces a second system whose errors are correlated
with the system under test, and its agreement with humans is itself unvalidated. For a
task with verifiable ground truth, string comparison after explicit normalisation is
strictly better: it is reproducible, free, and auditable line by line.

**Failures are categorised, not just counted.** An aggregate accuracy of 0.72 could be a
model that is slightly wrong everywhere, or one that is perfect on 90% of items and
returns unparseable output on the rest. Those need different fixes, and the second one is
invisible in a single number.

Nothing in this module calls a model. Every accuracy and failure figure the harness reports is
computed here, from the stored output text and the frozen answer key.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import StrEnum


class Failure(StrEnum):
    NONE = "none"
    UNPARSEABLE = "unparseable_output"
    MISSING_FIELD = "missing_field"
    HALLUCINATED_VALUE = "hallucinated_value"
    FORMAT_MISMATCH = "format_mismatch"
    WRONG_VALUE = "wrong_value"
    PROVIDER_ERROR = "provider_error"


@dataclass
class ItemScore:
    item_id: str
    exact_match: bool
    field_accuracy: float
    failures: list[Failure] = field(default_factory=list)
    parsed: dict | None = None
    # Outcome of every field. NONE means correct.
    fields: dict[str, Failure] = field(default_factory=dict)

    @property
    def primary_failure(self) -> Failure:
        return self.failures[0] if self.failures else Failure.NONE


_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)
_BARE_OBJECT = re.compile(r"\{.*\}", re.S)


def _loads(text: str) -> object:
    # Keep decimals as written. Parsing 40.50 to a float yields 40.5, so a correct price given
    # as a JSON number would be scored as a mismatch the model never made.
    return json.loads(text, parse_float=str)


def extract_json(text: str) -> dict | None:
    """Recover an object from model output, tolerating the usual wrappers.

    Being lenient here is a deliberate choice: the question is whether the model got the
    *content* right, not whether it obeyed a formatting instruction. Formatting failures
    are still recorded separately, so leniency does not hide them.
    """
    for candidate in (text, *(m.group(1) for m in _JSON_BLOCK.finditer(text))):
        try:
            value = _loads(candidate.strip())
            if isinstance(value, dict):
                return value
        except (json.JSONDecodeError, AttributeError):
            continue
    m = _BARE_OBJECT.search(text)
    if m:
        try:
            value = _loads(m.group(0))
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def normalise(value: object) -> str:
    """Casefold, collapse whitespace, strip punctuation that never carries meaning here.

    Every normalisation rule is a judgement call that inflates or deflates the score, so
    they live in one function where they can be read and argued with, rather than being
    scattered through the comparison code.
    """
    s = str(value).strip().casefold()
    s = re.sub(r"[\s_]+", " ", s)
    s = re.sub(r"[^\w\s./-]", "", s)
    return s.strip()


NULLISH = {"", "none", "null", "n/a", "na", "unknown", "not specified", "-"}


def equivalent(got: str, want: str) -> bool:
    """The two differences the adjusted score forgives, and no others.

    Fixed after the 30-item development run and before the held-out run:

    * the same number written differently: 227.5 and 227.50
    * a full stop at the end: "Harrow & Co." and "Harrow & Co"
    """
    if got.rstrip(".") == want.rstrip("."):
        return True
    try:
        return Decimal(got) == Decimal(want)
    except InvalidOperation:
        return False


def score_item(
    item_id: str, raw_output: str, truth: dict, error: str | None = None, *, adjusted: bool = False
) -> ItemScore:
    """Score one answer. `adjusted` also accepts the differences listed in `equivalent`.

    The strict score is the headline. The adjusted one is reported beside it, never instead.
    """
    if error:
        return _all_fields(item_id, truth, Failure.PROVIDER_ERROR)

    parsed = extract_json(raw_output)
    if parsed is None:
        return _all_fields(item_id, truth, Failure.UNPARSEABLE)

    fields = {key: _score_field(key, expected, parsed, adjusted) for key, expected in truth.items()}
    failures: list[Failure] = [f for f in fields.values() if f is not Failure.NONE]
    accuracy = (len(truth) - len(failures)) / len(truth) if truth else 0.0

    # Order matters: the taxonomy reports the most actionable failure first.
    priority = [
        Failure.UNPARSEABLE, Failure.MISSING_FIELD,
        Failure.HALLUCINATED_VALUE, Failure.WRONG_VALUE, Failure.FORMAT_MISMATCH,
    ]
    failures.sort(key=priority.index)
    return ItemScore(item_id, accuracy == 1.0, accuracy, failures, parsed, fields)


def _all_fields(item_id: str, truth: dict, failure: Failure) -> ItemScore:
    return ItemScore(item_id, False, 0.0, [failure], None, dict.fromkeys(truth, failure))


def _score_field(key: str, expected: object, parsed: dict, adjusted: bool) -> Failure:
    # An absent field is correctly represented either by omitting the key or by a
    # null-ish value. Treating omission as an error here was a real bug in the first
    # version of this file: it penalised correct behaviour.
    expected_absent = expected is None or normalise(expected) in NULLISH
    if key not in parsed:
        return Failure.NONE if expected_absent else Failure.MISSING_FIELD

    got, want = normalise(parsed[key]), normalise(expected)
    if expected_absent:
        return Failure.NONE if got in NULLISH else Failure.HALLUCINATED_VALUE
    if got == want or (adjusted and equivalent(got, want)):
        return Failure.NONE
    if got in NULLISH:
        return Failure.MISSING_FIELD
    if want in got or got in want:
        return Failure.FORMAT_MISMATCH
    if got and want and got[0] == want[0] and abs(len(got) - len(want)) <= 3:
        return Failure.WRONG_VALUE
    return Failure.HALLUCINATED_VALUE


def failure_breakdown(scores: list[ItemScore]) -> dict[str, float]:
    """Share of items whose primary failure is each category. Sums to 1."""
    counts = Counter(s.primary_failure.value for s in scores)
    total = max(len(scores), 1)
    return {k: v / total for k, v in sorted(counts.items(), key=lambda kv: -kv[1])}
