"""The BCG vaccine trials (Colditz et al. 1994), the worked example meta-analysis software is checked against."""
from __future__ import annotations

from kherad.domain.evidence.conversions import (
    log_risk_ratio,
)

#: Colditz et al.'s BCG trials as metafor ships them: tpos, tneg, cpos, cneg.
BCG = [(4, 119, 11, 128), (6, 300, 29, 274), (3, 228, 11, 209), (62, 13536, 248, 12619), (33, 5036, 47, 5761),
       (180, 1361, 372, 1079), (8, 2537, 10, 619), (505, 87886, 499, 87892), (29, 7470, 45, 7232),
       (17, 1699, 65, 1600), (186, 50448, 141, 27197), (5, 2493, 3, 2338), (27, 16886, 29, 17825)]


def bcg_log_rr() -> list[tuple[float, float]]:
    out = []
    for a, b, c, d in BCG:
        rr = log_risk_ratio(a, a + b, c, c + d)
        out.append((rr.value, rr.se))
    return out
