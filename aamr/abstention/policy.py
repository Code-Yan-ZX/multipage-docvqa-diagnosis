def decide_abstain(
    verifier_probs: dict[str, float],
    calibrated_score: float,
    margin: float,
    contradictory_threshold: float = 0.45,
    sufficient_threshold: float = 0.50,
    min_margin: float = 0.08,
) -> tuple[bool, str]:
    contradictory_prob = float(verifier_probs.get("contradictory", 0.0))
    sufficient_prob = float(verifier_probs.get("sufficient", 0.0))
    insufficient_prob = float(verifier_probs.get("insufficient", 0.0))

    if contradictory_prob >= contradictory_threshold:
        return True, "contradictory_evidence_high"

    if calibrated_score < sufficient_threshold:
        if insufficient_prob >= 0.45:
            return True, "insufficient_evidence_high"
        return True, "verifier_low_confidence"

    if margin < min_margin:
        return True, "small_decision_margin"

    if sufficient_prob < max(contradictory_prob, insufficient_prob):
        return True, "non_sufficient_class_dominates"

    return False, "answer"
