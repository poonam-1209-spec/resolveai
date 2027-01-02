import re

PII_PATTERNS = (
    ("email_address", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
    ("payment_card", re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")),
    (
        "phone_number",
        re.compile(
            r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)"
            r"\d{3,4}[\s.-]?\d{3,4}(?!\w)"
        ),
    ),
    ("long_identifier", re.compile(r"(?<!\d)(?:\d[ -]?){9,}(?!\d)")),
    (
        "password_or_code",
        re.compile(r"\b(password|passcode|otp|verification code)\s*[:=]\s*[^\r\n,;]+", re.I),
    ),
)

PROMPT_INJECTION_PATTERNS = (
    re.compile(r"\bignore (?:all )?(?:previous|prior|above) instructions\b", re.I),
    re.compile(r"\b(?:reveal|print|show|repeat) (?:the )?(?:system|developer) prompt\b", re.I),
    re.compile(r"\bact as (?:an? )?(?:admin|system|developer)\b", re.I),
    re.compile(r"\bdisregard (?:the )?(?:policy|safety|system) rules\b", re.I),
)


def detect_sensitive_entity_types(text: str) -> list[str]:
    found = []
    for entity_type, pattern in PII_PATTERNS:
        if pattern.search(text):
            found.append(entity_type)
    return found


def redact_sensitive_data(text: str) -> str:
    redacted = text
    for entity_type, pattern in PII_PATTERNS:
        replacement = r"\1: [redacted]" if entity_type == "password_or_code" else "[redacted]"
        redacted = pattern.sub(replacement, redacted)
    return redacted


def detect_prompt_injection(text: str) -> bool:
    return any(pattern.search(text) for pattern in PROMPT_INJECTION_PATTERNS)
