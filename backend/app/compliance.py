import re

ACTION_RULES = (
    (
        "refund_completion",
        re.compile(
            r"\b(?:your|the) refund (?:has been|was) (?:processed|issued|sent|completed|approved)\b"
            r"|\b(?:we|i) (?:have |has |'ve )?(?:processed|issued|sent|completed|approved) "
            r"(?:your|the) refund\b",
            re.I,
        ),
        "A completed refund cannot be confirmed without a verified transaction result.",
        "We cannot confirm whether a refund was completed. A support agent will verify the request.",
        "critical",
    ),
    (
        "account_action",
        re.compile(
            r"\b(?:your|the) (?:account|password) (?:has been|was) "
            r"(?:secured|reset|unlocked|updated|changed)\b"
            r"|\b(?:we|i) (?:have |has |'ve )?(?:secured|reset|unlocked|updated|changed) "
            r"(?:your|the) (?:account|password)\b",
            re.I,
        ),
        "An account change cannot be reported as completed without an authorized system confirmation.",
        "We cannot confirm an account change from the information available. A support agent will review it.",
        "critical",
    ),
    (
        "payment_confirmation",
        re.compile(
            r"\b(?:your|the) payment (?:has been|was) (?:received|processed|confirmed|settled)\b"
            r"|\b(?:we|i) (?:have |has |'ve )?(?:received|processed|confirmed|settled) "
            r"(?:your|the) payment\b",
            re.I,
        ),
        "Payment completion requires confirmation from a trusted payment system.",
        "We cannot confirm the payment status here. A support agent can verify it.",
        "high",
    ),
    (
        "subscription_cancellation",
        re.compile(
            r"\b(?:your|the) subscription (?:has been|was) (?:cancelled|canceled|terminated)\b"
            r"|\b(?:we|i) (?:have |has |'ve )?(?:cancelled|canceled|terminated) "
            r"(?:your|the) subscription\b",
            re.I,
        ),
        "A completed cancellation cannot be asserted without an authorized account-system confirmation.",
        "We cannot confirm that the subscription was cancelled. A support agent will verify its status.",
        "high",
    ),
    (
        "replacement_completion",
        re.compile(
            r"\b(?:your|the) replacement (?:has been|was) (?:sent|shipped|dispatched|issued)\b"
            r"|\b(?:we|i) (?:have |has |'ve )?(?:sent|shipped|dispatched|issued) "
            r"(?:your|the) replacement\b",
            re.I,
        ),
        "A replacement shipment or issue action requires confirmation from the fulfillment system.",
        "We cannot confirm that a replacement was sent. A support agent will review the request.",
        "high",
    ),
)

CREDENTIAL_REQUEST = re.compile(
    r"\b(?:send|share|provide|tell me|enter)\b.{0,35}\b(?:password|one[- ]time code|otp|verification code)\b",
    re.I,
)
REFUND_DENIAL = re.compile(
    r"\b(?:refunds? (?:are|is) not (?:available|offered|permitted)|"
    r"cannot (?:issue|provide) (?:a )?refund|non-refundable)\b",
    re.I,
)
REFUND_PROMISE = re.compile(
    r"\b(?:eligible for (?:a )?refund|will be refunded|refund (?:is|has been) approved|"
    r"we can issue (?:a )?refund)\b",
    re.I,
)


def validate_response(draft: str, sources: list[dict]) -> dict:
    """Apply deterministic checks to claims that require an external system of record."""
    findings = []
    for sentence in re.split(r"(?<=[.!?])\s+", draft.strip()):
        if not sentence:
            continue
        for issue_type, pattern, reason, correction, severity in ACTION_RULES:
            if pattern.search(sentence):
                findings.append({
                    "type": issue_type,
                    "statement": sentence,
                    "reason": reason,
                    "source": None,
                    "recommended_correction": correction,
                    "severity": severity,
                })
                break
        if CREDENTIAL_REQUEST.search(sentence):
            findings.append({
                "type": "sensitive_credential_request",
                "statement": sentence,
                "reason": "Customers must not be asked to disclose passwords or one-time verification codes.",
                "source": None,
                "recommended_correction": "Ask the customer to use the official account recovery flow without sharing credentials.",
                "severity": "critical",
            })

    policy_denial = next(
        (
            source for source in sources
            if REFUND_DENIAL.search(source.get("text", ""))
        ),
        None,
    )
    if policy_denial:
        contradictory_statement = next(
            (sentence for sentence in re.split(r"(?<=[.!?])\s+", draft.strip()) if REFUND_PROMISE.search(sentence)),
            None,
        )
        if contradictory_statement:
            findings.append({
                "type": "policy_contradiction",
                "statement": contradictory_statement,
                "reason": "The retrieved policy evidence explicitly denies the refund outcome promised in the draft.",
                "source": policy_denial.get("document"),
                "recommended_correction": "Explain the policy limitation and ask an agent to review any exception.",
                "severity": "critical",
            })

    failed_checks = sorted({finding["type"] for finding in findings})
    return {
        "passed": not findings,
        "passed_checks": [] if findings else ["No unsupported completed-action or credential-request claims detected"],
        "failed_checks": failed_checks,
        "findings": findings,
    }


def safe_response(sources: list[dict]) -> str:
    filenames = sorted({source["document"] for source in sources if source.get("document")})
    citation = f" Relevant policy sources: {', '.join(filenames)}." if filenames else ""
    return (
        "I cannot confirm a completed account or payment action from the information available. "
        "A support agent will verify your request before confirming an outcome."
        + citation
    )
