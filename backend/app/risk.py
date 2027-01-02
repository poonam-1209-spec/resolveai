import re
import os


SENSITIVE_CASE = re.compile(
    r"\b(?:hacked|fraud|unauthori[sz]ed|identity theft|data breach|chargeback|legal action|lawyer)\b",
    re.I,
)
FINANCIAL_AMOUNT = re.compile(r"(?:[$€£]\s?\d{1,9}(?:[.,]\d{1,2})?|\b\d{1,9}(?:[.,]\d{1,2})?\s?(?:usd|eur|gbp)\b)", re.I)
RISK_ESCALATION_THRESHOLD = int(os.getenv("RISK_ESCALATION_THRESHOLD", "50"))
if not 0 <= RISK_ESCALATION_THRESHOLD <= 100:
    raise ValueError("RISK_ESCALATION_THRESHOLD must be between 0 and 100")


def assess_risk(
    query: str,
    classification: dict,
    sources: list[dict],
    compliance: dict,
) -> dict:
    """Return a transparent, rule-based operational risk score, not a probability."""
    contributions: list[dict] = []

    def add(points: int, reason: str) -> None:
        contributions.append({"points": points, "reason": reason})

    if not sources:
        add(30, "No sufficiently relevant policy evidence was retrieved")
    if SENSITIVE_CASE.search(query):
        add(30, "Ticket contains a sensitive security, fraud, or legal indicator")
    if FINANCIAL_AMOUNT.search(query):
        add(10, "Ticket mentions a specific financial amount")
    if "prompt_injection_detected" in classification.get("potential_compliance_risks", []):
        add(25, "Customer message contains an instruction-injection indicator")
    sensitive_entities = set(classification.get("detected_entities", []))
    if sensitive_entities & {"payment_card", "password_or_code"}:
        add(20, "Ticket contains a high-sensitivity credential or payment-data indicator")
    priority = classification.get("priority")
    if priority == "Critical":
        add(25, "Ticket was classified as critical priority")
    elif priority == "High":
        add(15, "Ticket was classified as high priority")
    if classification.get("sentiment") == "Highly Dissatisfied":
        add(10, "Ticket sentiment indicates high customer dissatisfaction")
    confidence = classification.get("classification_confidence")
    if confidence is not None and confidence < 0.55:
        add(15, "Classification confidence is below the review threshold")
    elif confidence is not None and confidence < 0.70:
        add(8, "Classification confidence is below 0.70")

    critical_count = sum(
        finding.get("severity") == "critical"
        for finding in compliance.get("findings", [])
    )
    other_count = len(compliance.get("findings", [])) - critical_count
    if critical_count:
        add(min(45, critical_count * 30), "Response contains a critical compliance violation")
    if other_count:
        add(min(25, other_count * 15), "Response contains other compliance findings")

    score = min(100, sum(item["points"] for item in contributions))
    band = "Low" if score <= 24 else "Moderate" if score <= 49 else "High" if score <= 74 else "Critical"
    return {
        "score": score,
        "band": band,
        "basis": "Deterministic operational risk points; not a calibrated probability",
        "reasons": contributions,
    }
