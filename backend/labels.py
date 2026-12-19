"""Common label schema: every model output becomes S / R / N.

S = Supported -> True, R = Refuted -> False, N = NEI -> Not Given.
Never hard-code a model's label order: always read config.id2label.
"""
ALIASES = {
    "supported": "S", "support": "S", "entailment": "S", "true": "S",
    "refuted": "R", "refute": "R", "contradiction": "R", "false": "R",
    "nei": "N", "not_enough_information": "N", "not enough information": "N",
    "neutral": "N", "not given": "N", "not_given": "N",
}

ANSWER = {"S": "TRUE", "R": "FALSE", "N": "NOT_GIVEN"}


def normalize(raw: str) -> str:
    key = str(raw).strip().lower()
    if key not in ALIASES:
        raise ValueError(f"unknown label: {raw!r}")
    return ALIASES[key]


def index_map(id2label: dict) -> dict:
    """{'S': idx, 'R': idx, 'N': idx} from a model's config.id2label."""
    out = {normalize(name): int(i) for i, name in id2label.items()}
    if set(out) != {"S", "R", "N"}:
        raise ValueError(f"id2label does not cover S/R/N: {id2label}")
    return out
