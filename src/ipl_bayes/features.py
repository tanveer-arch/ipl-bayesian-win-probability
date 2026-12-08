"""Feature definitions for the IPL chase-state models.

One row is one completed over of a second innings (a chase). The model is
additive on the logit scale: ``logit p = alpha + beta . X`` (+ team
intercepts in the hierarchical models), with ``p`` the probability that
the chasing team eventually wins the match.
"""

from .config import FEATURES

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "target": (
        "Runs the chasing team must score to win (the first-innings total "
        "plus one). Sets the scale of the chase: a larger target makes the "
        "chase harder, holding the current state fixed."
    ),
    "balls_remaining": (
        "Balls left in the innings (max 120 in a full T20 innings). More "
        "balls remaining means more time to score the runs still needed."
    ),
    "runs_needed": (
        "Runs still required to win. Together with balls_remaining it "
        "determines how steep the chase is."
    ),
    "crr": (
        "Current run rate: runs scored per over so far in the chase. "
        "A summary of how the chase has gone up to this over."
    ),
    "rrr": (
        "Required run rate: runs_needed per over remaining. Extremely "
        "right-skewed (max 792 in the data) and standardised with mean/sd "
        "and no transformation, so outliers stretch the standardised scale. "
        "See docs/model_assumptions.md."
    ),
    "wickets_in_hand": (
        "Wickets not yet lost (10 minus wickets lost). More wickets in hand "
        "means more batting resources left to chase with."
    ),
    "toss_win": (
        "Binary: 1 if the chasing team won the toss, 0 otherwise. A weak, "
        "possibly confounded proxy for any toss advantage."
    ),
    "inn1_wickets": (
        "Wickets lost by the team batting first. A proxy for how good the "
        "pitch / conditions were in the first innings."
    ),
}

DROPPED_FEATURES: dict[str, str] = {
    "runs_so_far": (
        "Dropped: exact linear duplicate of modelled features, "
        "runs_so_far = target - runs_needed. Keeping it would make the "
        "design matrix rank-deficient and the beta coefficients "
        "unidentifiable."
    ),
    "wickets_lost": (
        "Dropped: exact linear duplicate of a modelled feature, "
        "wickets_lost = 10 - wickets_in_hand. Same identifiability reason "
        "as runs_so_far."
    ),
}

__all__ = ["DROPPED_FEATURES", "FEATURES", "FEATURE_DESCRIPTIONS"]
