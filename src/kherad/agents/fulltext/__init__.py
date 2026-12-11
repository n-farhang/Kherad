"""Full-text retrieval and eligibility: the step that reads the paper itself."""
from kherad.agents.fulltext.agent import FullTextAgent, human_included
from kherad.agents.fulltext.details import document_details, identity
from kherad.agents.fulltext.inspection import classify, identity_matches, inspect
from kherad.agents.fulltext.reading import for_eligibility
from kherad.agents.fulltext.recheck import link_document
from kherad.agents.fulltext.retrieval import Attempt, FullTextRetriever, RetrievalResult
from kherad.agents.fulltext.routes import Candidate, default_routes
from kherad.agents.fulltext.tool import (
                   DocumentDetailsTool,
                   EligibilityDecision,
                   Evidence,
                   FullTextEligibilityTool,
                   conservative_eligibility_evaluator,
                   eligibility_protocol,
                   names_another_paper,
                   verify_evidence_spans,
)
