"""How a review is driven: the phases, their statuses, and the one valid action.

``execution.py`` decides the policy -- which checkpoints a person answers,
what a phase may do in a given state. This package derives what the control
panel shows from that policy and the state document.
"""
