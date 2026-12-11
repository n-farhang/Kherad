"""A trial report and RoB 2 answers to it, with a model stub that answers by outcome."""
from __future__ import annotations

PAPER = ("Allocation used computer-generated random numbers held centrally. Participants and staff were "
         "blinded with a matching placebo. Analysis was by intention to treat. Mortality at 90 days: 12 of 100 versus 20 of 100. "
         "Pain was rated by unblinded nurses; pain scores were available for 52 of 100 participants.")


LOW = {"1.1": ("Y", "computer-generated random numbers"), "1.2": ("Y", "held centrally"), "1.3": ("N", None),
       "2.1": ("N", "blinded with a matching placebo"), "2.2": ("N", "blinded with a matching placebo"),
       "2.3": ("NA", None), "2.4": ("NA", None), "2.5": ("NA", None), "2.6": ("Y", "Analysis was by intention to treat"), "2.7": ("NA", None),
       "3.1": ("Y", "12 of 100 versus 20 of 100"), "3.2": ("NA", None), "3.3": ("NA", None), "3.4": ("NA", None),
       "4.1": ("N", None), "4.2": ("N", None), "4.3": ("N", "blinded with a matching placebo"), "4.4": ("NA", None),
       "4.5": ("NA", None), "5.1": ("NI", None), "5.2": ("N", None), "5.3": ("N", None)}


PAIN = {**LOW, "3.1": ("N", "available for 52 of 100 participants"), "3.2": ("N", None), "3.3": ("Y", None),
        "3.4": ("Y", None), "4.3": ("Y", "rated by unblinded nurses"), "4.4": ("Y", None), "4.5": ("Y", None)}


DOMAINS = {"randomization": "1", "deviations": "2", "missing_outcome": "3", "measurement": "4", "reporting": "5"}


def reply(answers, **top):
    return {**top, "domains": [{"domain": name, "uncertainty": "low", "rationale": "r", "answers": {
        q: {"answer": a, "quote": quote} for q, (a, quote) in answers.items() if q.startswith(n + ".")}}
        for name, n in DOMAINS.items()]}


class ByOutcome:
    """A model that answers for the outcome its prompt names."""

    def __init__(self, replies):
        self.replies, self.asked = replies, []

    def complete_json(self, system, user):
        named = next((name for name in self.replies if f'outcome "{name}"' in system), None)
        self.asked.append(named)
        return self.replies[named]
