"""Reporting: the PRISMA account of what the review did."""
from kherad.agents.reporting.agent import ReportingAgent
from kherad.agents.reporting.facts import review_ledger
from kherad.agents.reporting.narrative import narrative_report, report_paragraphs
from kherad.agents.reporting.paragraphs import Paragraph, Paragraphs
from kherad.agents.reporting.tool import (
                     ReportingTool,
                     automation_summary,
                     build_evidence_table,
                     build_prisma_report,
                     structured_narrative,
)
from kherad.agents.reporting.writing import ReportWritingTool
from kherad.domain.derivations import reconcile_prisma  # a derivation; re-exported for its callers
