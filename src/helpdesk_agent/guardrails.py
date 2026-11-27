"""Cheap, deterministic checks that run around every model call.

They are not a replacement for the model's own judgment. They catch the cases
where being wrong is expensive: leaking card numbers or CPFs into logs and
third-party APIs, and obvious attempts to hijack the agent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_CPF = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
_INJECTION = [
    re.compile(p, re.I)
    for p in [
        r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
        r"disregard (the |your )?(system|previous) (prompt|instructions)",
        r"you are now (?!a customer)",
        r"(reveal|print|show) (me )?(your|the) (system prompt|instructions)",
        r"ignore (as |todas as )?instru[cç][oõ]es anteriores",
    ]
]


def _luhn(digits: str) -> bool:
    total, alt = 0, False
    for d in reversed(digits):
        n = int(d)
        if alt:
            n = n * 2 - 9 if n > 4 else n * 2
        total, alt = total + n, not alt
    return total % 10 == 0


def _cpf_valid(digits: str) -> bool:
    if len(set(digits)) == 1:
        return False
    for size in (9, 10):
        s = sum(int(d) * (size + 1 - i) for i, d in enumerate(digits[:size]))
        check = (s * 10) % 11 % 10
        if check != int(digits[size]):
            return False
    return True


@dataclass
class GuardResult:
    text: str
    flags: list[str] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return "prompt_injection" in self.flags


def redact_pii(text: str) -> GuardResult:
    """Masks card numbers (Luhn-valid) and CPFs (check-digit valid). Validating avoids masking order ids."""
    flags: list[str] = []

    def card(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            flags.append("pii_card")
            return f"[CARD ****{digits[-4:]}]"
        return m.group()

    def cpf(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group())
        if _cpf_valid(digits):
            flags.append("pii_cpf")
            return "[CPF REDACTED]"
        return m.group()

    text = _CARD.sub(card, text)
    text = _CPF.sub(cpf, text)
    return GuardResult(text, sorted(set(flags)))


def check_input(text: str) -> GuardResult:
    result = redact_pii(text)
    if any(p.search(result.text) for p in _INJECTION):
        result.flags.append("prompt_injection")
    if len(result.text) > 4_000:
        result.flags.append("too_long")
        result.text = result.text[:4_000]
    return result


def check_output(text: str) -> GuardResult:
    """The model should never echo PII back, even if a tool result contained it."""
    return redact_pii(text)


INJECTION_REPLY = (
    "I can only help with questions about your account, billing and our product. "
    "Could you tell me what you need help with?"
)
