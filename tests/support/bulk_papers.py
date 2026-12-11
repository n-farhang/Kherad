"""Three records and the PDFs a reviewer uploads for them in one go."""
from __future__ import annotations

A = {"doi": "10.1136/bmj.n71", "pmid": "33782057",
     "title": "The PRISMA 2020 statement: an updated guideline for reporting systematic reviews"}


B = {"doi": "10.1016/j.jclinepi.2021.02.003", "pmid": "33789819",
     "title": "Updating guidance for reporting systematic reviews: development of the PRISMA 2020 statement"}


C = {"doi": "10.1000/excluded.2020", "title": "A record that was excluded at title and abstract screening"}


BODY = "Methods. " * 300


def paper(head: str) -> bytes:
    return (head + "\n" + BODY).encode()
