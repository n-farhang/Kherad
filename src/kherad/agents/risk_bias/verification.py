from __future__ import annotations

from kherad.agents.risk_bias.tool import RiskBiasAssessment
from kherad.infrastructure.documents import read_document


def verify_risk_bias(document_path: str, assessment: RiskBiasAssessment) -> list[str]:
    text = read_document(document_path).lower()
    return [item.domain for item in assessment.items if item.evidence_span and item.evidence_span.lower() not in text]
