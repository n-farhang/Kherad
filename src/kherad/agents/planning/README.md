# Planning

Which action comes next. `baseline.py` is the deterministic planner: the PRISMA
phase order as a state machine over persisted flags, and the only thing that
chooses an action. `llm_planner.py` wraps it with a supervisory judgement --
proceed, flag or escalate -- and is never consulted about a checkpoint the
baseline opened. `digest.py` is what that model is allowed to see: a bounded
projection of the state, and a read-only lens for more.

| File | Holds |
| --- | --- |
| `baseline.py` | the phase order, and the next action it implies |
| `llm_planner.py` | the model call, its verdict, and what happens to an escalation |
| `digest.py` | the bounded brief and the lens |
| `planner.prompt.yaml` | what the planner is told, and how the digest is worded for it |
