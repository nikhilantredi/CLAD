"""Consent-based APP Scam Detection Chatbot.

Design principles:
- Explicit opt-in required before running questions.
- Never monitors or stores call audio, SMS message bodies, or personal chat content.
- Produces an explainable suspicion score [0.0, 1.0] and human-readable reason tags.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from src.contracts import ChatbotAnswers


@dataclass(frozen=True)
class ChatbotQuestion:
    id: str
    prompt: str
    weight: float
    risk_label: str


CHATBOT_QUESTIONS: List[ChatbotQuestion] = [
    ChatbotQuestion(
        id="unexpected_call_or_message",
        prompt="Did someone contact you unexpectedly by phone or SMS right before this payment?",
        weight=0.22,
        risk_label="unexpected call or message trigger",
    ),
    ChatbotQuestion(
        id="urgency_or_secrecy_pressure",
        prompt="Are you being pressured to pay urgently or told not to verify with family or your bank?",
        weight=0.26,
        risk_label="urgency or secrecy pressure",
    ),
    ChatbotQuestion(
        id="asked_for_screen_share_or_otp",
        prompt="Were you asked to install screen-sharing software, share your screen, or read back a code?",
        weight=0.28,
        risk_label="remote screen-sharing or OTP request",
    ),
    ChatbotQuestion(
        id="authority_or_support_impersonation",
        prompt="Does the caller claim to be from bank fraud support, police, tax, or a government agency?",
        weight=0.16,
        risk_label="authority or support impersonation",
    ),
    ChatbotQuestion(
        id="unverified_payee_purpose",
        prompt="Is this payee new to you without independent verification through an official channel?",
        weight=0.08,
        risk_label="unverified payee purpose",
    ),
]


def evaluate_chatbot_responses(answers: ChatbotAnswers) -> Dict[str, object]:
    """Compute suspicion score and concise explanation strictly from opt-in answers."""
    if not answers.consented:
        return {
            "consented": False,
            "suspicion_score": 0.0,
            "flagged_signals": [],
            "summary": "User did not opt in to the APP verification check.",
        }

    answer_map = {
        "unexpected_call_or_message": answers.unexpected_call_or_message,
        "urgency_or_secrecy_pressure": answers.urgency_or_secrecy_pressure,
        "asked_for_screen_share_or_otp": answers.asked_for_screen_share_or_otp,
        "authority_or_support_impersonation": answers.authority_or_support_impersonation,
        "unverified_payee_purpose": answers.unverified_payee_purpose,
    }

    score = 0.0
    flagged: List[str] = []
    for q in CHATBOT_QUESTIONS:
        if answer_map.get(q.id, False):
            score += q.weight
            flagged.append(q.risk_label)

    score = round(min(1.0, score), 3)
    if flagged:
        summary = "Consent check flagged: " + ", ".join(flagged)
    else:
        summary = "Consent check completed with no coercion indicators reported."

    return {
        "consented": True,
        "suspicion_score": score,
        "flagged_signals": flagged,
        "summary": summary,
    }
