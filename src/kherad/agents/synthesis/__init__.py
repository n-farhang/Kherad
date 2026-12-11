"""Synthesis: combining studies, and refusing to combine what does not belong together."""
from kherad.agents.synthesis.agent import StateSynthesisAgent, SynthesisAgent
from kherad.agents.synthesis.analysis import analyse
from kherad.agents.synthesis.harmonisation import LexicalHarmoniser
from kherad.agents.synthesis.instruments import declared_instruments, rank_instrument
from kherad.agents.synthesis.measures import Z95, dimension_value, field_measures, measure_record
from kherad.agents.synthesis.orientation import orient
from kherad.agents.synthesis.rescaling import carry
from kherad.agents.synthesis.results import relational_measures
from kherad.agents.synthesis.risk import (
                   by_outcome,
                   for_outcome,
                   judgements,
                   risk_by_framework,
                   unadjudicated_by_framework,
                   worst_domain,
)
from kherad.agents.synthesis.tool import (
                   SynthesisGroup,
                   SynthesisTool,
                   group_evidence,
                   shared_study_reports,
)
