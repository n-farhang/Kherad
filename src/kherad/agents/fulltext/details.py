"""The DOI, title and abstract a full text prints about itself.

Read from the document, never copied from the record it was retrieved for. The
record says which paper the review asked for; the document says which paper
arrived, and the two are compared rather than assumed. A field the document
does not state is recorded as missing, not filled in from the record, because
a value filled in that way would make every comparison agree.

Rules only, in the order a person reading the first pages would use. The
paper's own first page is not always the file's: a repository's cover sheet, a
journal banner or a long author list can push it, or the end of its abstract,
to the second or third page. So the first three pages are read, and the front
matter is page 1 whole and the pages after it up to where the paper's body
begins -- a DOI printed in the body is one it cites.

* DOI: the embedded metadata, then the front matter page by page --
  preferring one printed as a DOI ("doi:", doi.org) over a bare pattern -- and
  never the reference list, which cites other papers, often other records of
  the same review.
* Title: the embedded metadata when it reads as a title and not as a file
  name, then the largest type on the page that carries the abstract, then on
  the other front pages -- a page too short to be a paper's first, a cover
  sheet whose largest type is the journal's name, last -- then the first
  heading.
* Abstract: the text under an "Abstract" or "Summary" heading, up to the next
  heading or the keywords, carried across a page break -- past the running
  header, and past a footer that interrupts a sentence. Where the text has no
  such heading, the page's layout is read: the paragraph under a heading set
  as a block of its own (Elsevier's "A B S T R A C T"), or -- APA journals
  print no heading -- the prose directly above the keywords. Nothing without
  a heading or keywords.
* Authors: the embedded metadata. Year: the publication or copyright line, or
  a citation line ("2021;12:"). Journal: the embedded subject line. PMID: a
  labelled "PMID" in the front matter.

``read_document_details`` in ``tool.py`` asks a model for what these miss.
"""
from __future__ import annotations

import re
from typing import Any

from kherad.domain.services import DOI_RESOLVER, LEGACY_DOI_RESOLVER

#: The pages and characters that count as a document's front matter. Three
#: pages: a cover sheet or a banner page can come before the paper's own first.
HEAD_PAGES = 3
HEAD_CHARS = 12000
ABSTRACT_MAX_CHARS = 4000
FIELDS = ("doi", "title", "abstract", "authors", "year", "journal", "pmid")
#: The details a paper is expected to state, so one of them absent is worth a
#: model's reading and a line on the retrieval stage. A PMID is not among them:
#: it is taken where the first pages print one, and a paper outside the
#: biomedical index has none to print, so every such paper read as incomplete.
EXPECTED = tuple(field for field in FIELDS if field != "pmid")

#: A DOI ends at a control character as at a space. PDF text carries them -- a
#: backspace after a DOI came through as part of one, and the record made from
#: that document was keyed "10.1161/jaha.121.025148\x08".
DOI_PATTERN = re.compile(r"\b10\.\d{4,9}/[^\s\x00-\x1f\x7f\"<>{}|\\^`\[\]]+", re.I)
_LABELLED_DOI = re.compile(r"(?:doi\s*[:.]?\s*|doi\.org/)(10\.\d{4,9}/[^\s\x00-\x1f\x7f\"<>{}|\\^`\[\]]+)", re.I)
#: What a PDF generator writes into the title field when nobody set one.
#: A typesetter's job code ("MSSE_220529 837..846") is one too.
_NOT_A_TITLE = re.compile(r"(^untitled$|^microsoft (word|powerpoint)|\.(docx?|pdf|tex|indd|qxd)$|^[\w.-]+$|^doi:|^10\.\d"
                          r"|^[A-Z0-9]+_\d+|\d+\.\.\d+)", re.I)
_ABSTRACT_HEADING = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?\s*(abstract|summary)\s*(?:\*\*)?\s*[:.]?\s*(.*)$", re.I)
#: Where an abstract ends: the next section, or the keywords after it.
_ABSTRACT_END = re.compile(
    r"^\s*(?:#+\s|(?:\*\*)?\s*(?:key\s*words?|keywords|index terms|abbreviations|"
    r"(?:1\.?\s*)?introduction|(?:1\.?\s*)?background and aims|copyright|received\s)\b"
    # Outside the word boundary: there is none between "©" and the space after it,
    # so a "© 2021" line never ended an abstract.
    r"|(?:\*\*)?\s*©)", re.I)


#: Where the paper's body begins, so nothing after it is read as front matter.
#: Not "Background" alone: a structured abstract opens with that label.
_BODY_START = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?\s*(?:(?:1\.?\s*)?introduction|1\.?\s+background)\b", re.I | re.M)
#: Marks a page break inside the text the abstract is read from. Not a form
#: feed: ``str.splitlines`` breaks on one and the marker would vanish.
PAGE_BREAK = "\x00page break\x00"
#: How far below an interrupting footer line the page may end for the abstract to carry on.
FOOTER_LINES = 12
#: A front page this short, with another after it, is a cover sheet or a banner:
#: a paper's own first page carries its title, its authors and its abstract.
COVER_MAX_CHARS = 1500
#: The line an abstract printed without a heading sits directly above.
_KEYWORDS_LINE = re.compile(r"^\s*(?:key\s*words?|index terms)\b", re.I)
#: What a journal prints beside an abstract under a label of its own: never the abstract.
_STATEMENT = re.compile(r"^\s*(?:general scienti\S*\s*c summary|general scientific summary|public significance|"
                        r"impact statement|plain language summary|highlights|key points|what is (?:already )?known|"
                        r"clinical (?:impact|significance)|significance statement)\b", re.I)
#: The least an unheaded paragraph must be to be read as an abstract.
UNLABELLED_MIN_CHARS = 400
#: A heading that ends a block of its own, letter-spaced as Elsevier sets it ("A B S T R A C T"). It can
#: share its block with "A R T I C L E I N F O" printed on the same line, so its place is searched for.
_SPACED_HEADING = re.compile(r"(?:^|\s)(a\s*b\s*s\s*t\s*r\s*a\s*c\s*t|s\s*u\s*m\s*m\s*a\s*r\s*y)\s*[:.]?\s*$", re.I)
#: A section of a structured abstract, "METHODS AND RESULTS:", and the sections that open one.
_SECTION_LABEL = re.compile(r"^\s*[A-Z][A-Za-z ,&/-]{2,40}:\s")
_OPENING_LABEL = re.compile(r"^\s*(?:background|objectives?|aims?|purpose|introduction|context|importance|"
                            r"rationale|study objectives?)\b[^:]{0,30}:", re.I)
#: The words an affiliation list is made of.
_INSTITUTION = re.compile(r"\b(?:university|department|institute|hospital|school|college|faculty|laboratory|"
                          r"cent(?:er|re)|universit[aeyä]\w*)\b", re.I)
_RUNNING_HEAD = re.compile(r"^\s*(?:\d{1,4}|page \d+(?: of \d+)?|.{0,80}\bet al\.?.{0,40})\s*$", re.I)

_PMID = re.compile(r"\bPMID\s*:?\s*(\d{6,9})\b", re.I)
_YEARS = (re.compile(r"(?:published(?: online)?|epub|available online)[^\n]{0,40}?\b((?:19|20)\d{2})\b", re.I),
          re.compile(r"(?:©|\(c\)|copyright)\s*((?:19|20)\d{2})\b", re.I),
          re.compile(r"\b((?:19|20)\d{2})\s*;\s*\d+\s*[:(]"))


def _authors_from(metadata: dict[str, Any]) -> list[str] | None:
    raw = str(metadata.get("author") or "").strip()
    # A user name or a tool is not an author list: an author has a space or a
    # comma in their name.
    if not raw or not re.search(r"[ ,]", raw):
        return None
    names = [n.strip() for n in re.split(r";|\band\b|,(?=\s*[A-Z][a-z]+\s+[A-Z])", raw) if n.strip()]
    return names or None


def _journal_from(metadata: dict[str, Any]) -> str | None:
    # Publishers write "Journal Name, 12 (2021) 100-109. doi:..." into the subject.
    subject = str(metadata.get("subject") or "").strip()
    found = re.match(r"^([A-Z][^,;\d]{3,120}?)\s*[,;]\s*.*\b(?:19|20)\d{2}\b", subject)
    return found.group(1).strip() if found else None


def _year_from(head: str) -> str | None:
    for pattern in _YEARS:
        if found := pattern.search(head):
            return found.group(1)
    return None


def normalise_doi(value: str | None) -> str | None:
    """Lower case, without a resolver prefix or trailing punctuation."""
    if not value:
        return None
    doi = re.sub(r"[\x00-\x1f\x7f]", "", value).strip().lower()
    doi = doi.removeprefix(DOI_RESOLVER).removeprefix(LEGACY_DOI_RESOLVER)
    doi = doi.removeprefix("doi:").strip()
    doi = re.sub(r"[).,;:\]]+$", "", doi)
    return doi if DOI_PATTERN.fullmatch(doi) else None


def _words(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]", " ", (value or "").lower())).strip()


def _pdf(data: bytes) -> Any | None:
    if not data.startswith(b"%PDF-") and b"%PDF-" not in data[:1024]:
        return None
    try:
        import pymupdf
        return pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        return None


def _first_doi(text: str) -> str | None:
    """One printed as a DOI if there is one, else the first DOI-shaped string."""
    labelled = _LABELLED_DOI.search(text)
    if labelled and (doi := normalise_doi(labelled.group(1))):
        return doi
    bare = DOI_PATTERN.search(text)
    return normalise_doi(bare.group(0)) if bare else None


def _page_name(index: int) -> str:
    return "first page" if index == 0 else f"page {index + 1}"


def _doi_from(metadata: dict[str, Any], front: list[str]) -> tuple[str | None, str | None]:
    for key in ("doi", "subject", "keywords"):
        if doi := _first_doi(str(metadata.get(key) or "")):
            return doi, "embedded metadata"
    # Page by page: the first page's DOI, bare or labelled, before a later page's.
    for index, page in enumerate(front):
        if doi := _first_doi(page):
            return doi, _page_name(index)
    return None, None


def _largest_type(doc: Any, index: int = 0) -> str | None:
    """A page's largest text, which on the paper's first page is where a journal sets the title."""
    try:
        blocks = doc[index].get_text("dict").get("blocks", [])
    except Exception:
        return None
    spans = [(round(span.get("size", 0), 1), span.get("text", "").strip(), line.get("bbox", (0, 0, 0, 0))[1])
             for block in blocks for line in block.get("lines", []) for span in line.get("spans", [])
             if span.get("text", "").strip()]
    if not spans:
        return None
    largest = max(size for size, _, _ in spans)
    # A drop cap or a journal logo is large and short; a title is large and long.
    lines = [text for size, text, _ in sorted(spans, key=lambda s: s[2]) if size >= largest - 0.5]
    title = re.sub(r"\s+", " ", " ".join(lines)).strip()
    return title if 20 <= len(title) <= 400 else None


def _title_from(doc: Any | None, metadata: dict[str, Any], head: str,
                front: list[str], abstract_page: int | None = None) -> tuple[str | None, str | None]:
    embedded = re.sub(r"\s+", " ", str(metadata.get("title") or "")).strip()
    if len(embedded) >= 20 and not _NOT_A_TITLE.search(embedded):
        return embedded, "embedded metadata"
    # The page that carries the abstract is the paper's own first page; a cover
    # sheet or a banner before it sets other things in large type -- an APA
    # cover sheet sets the journal's name larger than the title.
    with_abstract = [i for i, page in enumerate(front)
                     if any(_ABSTRACT_HEADING.match(line) for line in page.splitlines())][:1]
    if not with_abstract and abstract_page is not None:
        with_abstract = [abstract_page]
    covers = [i for i, page in enumerate(front) if i + 1 < len(front) and len(page.strip()) < COVER_MAX_CHARS]
    rest = [i for i in range(len(front)) if i not in with_abstract]
    for index in with_abstract + [i for i in rest if i not in covers] + [i for i in rest if i in covers]:
        if doc is not None and (largest := _largest_type(doc, index)):
            return largest, _page_name(index)
    heading = next((line.lstrip("#").strip() for line in head.splitlines()
                    if line.startswith("#") and len(line.lstrip("#").strip()) >= 20
                    and not _ABSTRACT_HEADING.match(line)), None)
    return (heading, "first heading") if heading else (None, None)


def _blocks(doc: Any, index: int) -> list[tuple[float, float, float, float, int, str]]:
    """A page's text blocks, top to bottom: (left, top, right, bottom, lines, text)."""
    try:
        raw = doc[index].get_text("dict").get("blocks", [])
    except Exception:
        return []
    blocks = []
    for block in raw:
        lines = ["".join(span.get("text", "") for span in line.get("spans", [])).strip()
                 for line in block.get("lines", [])]
        lines = [line for line in lines if line]
        if lines:
            left, top, right, bottom = block["bbox"]
            blocks.append((left, top, right, bottom, len(lines), " ".join(lines)))
    return sorted(blocks, key=lambda b: b[1])


def _is_prose(text: str) -> bool:
    """Whether a block reads as an abstract does: sentences, not an affiliation list."""
    sentences = len(re.findall(r"[a-z)%\d]{2}[.?!](?:\s|$)", text))
    institutions = len(_INSTITUTION.findall(text))
    return sentences >= 3 and not (institutions >= 2 and sentences < 6)


def _under_heading(blocks: list, heading: tuple) -> str | None:
    """The paragraphs directly below a heading that stands alone, in its column."""
    taken: list[tuple] = []
    for block in blocks:
        if block[1] < heading[3] - 1 or abs(block[0] - heading[0]) > 15:
            continue
        if taken and block[1] - taken[-1][3] > 25:
            break
        if _KEYWORDS_LINE.match(block[5]) or _STATEMENT.match(block[5]) or _ABSTRACT_END.match(block[5]):
            break
        taken.append(block)
    text = re.sub(r"\s+", " ", " ".join(b[5] for b in taken)).strip()
    return text if len(text) >= UNLABELLED_MIN_CHARS and _is_prose(text) else None


def _above_keywords(blocks: list, keywords: tuple) -> str | None:
    """The paragraph directly above the keywords, or the labelled sections of a structured abstract there."""
    width = keywords[2] - keywords[0]
    column = [b for b in blocks if b is not keywords and b[3] <= keywords[1] + 2 and b[4] >= 2
              and min(b[2], keywords[2]) - max(b[0], keywords[0]) >= 0.5 * width]
    if not column:
        return None
    nearest = max(column, key=lambda b: b[3])
    if _SECTION_LABEL.match(nearest[5]):
        # A structured abstract printed without its heading: its labelled
        # sections, up to the one that opens it, or nothing.
        sections = [b for b in column if _SECTION_LABEL.match(b[5])]
        sections.sort(key=lambda b: b[1])
        opening = next((i for i in range(len(sections) - 1, -1, -1) if _OPENING_LABEL.match(sections[i][5])), None)
        if opening is None:
            return None
        text = " ".join(b[5] for b in sections[opening:])
    elif nearest[4] >= 3 and not _STATEMENT.match(nearest[5]):
        text = nearest[5]
    else:
        prose = [b for b in column if b[4] >= 3 and not _STATEMENT.match(b[5])]
        if not prose:
            return None
        text = max(prose, key=lambda b: b[3])[5]
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) >= UNLABELLED_MIN_CHARS and _is_prose(text) else None


def _heading_block(doc: Any, index: int, blocks: list) -> tuple | None:
    """An abstract heading set apart from the text, with its own place on the page; ``None`` without one."""
    for block in blocks:
        if block[4] > 2 or not (found := _SPACED_HEADING.search(block[5])):
            continue
        if found.start(1) == len(block[5]) - len(block[5].lstrip()):
            return block   # the block is the heading alone
        try:
            hits = doc[index].search_for(found.group(1))
        except Exception:
            hits = []
        hit = next((h for h in hits if block[1] - 2 <= h.y0 <= block[3] + 2), None)
        if hit is not None:
            return (hit.x0, hit.y0, hit.x1, hit.y1, 1, found.group(1))
    return None


def _block_abstract(doc: Any | None, pages: int) -> tuple[str | None, int | None, str | None]:
    """An abstract the line reading cannot find, its page, and how it was found; ``None`` where there is none.

    Read from the page's layout. Elsevier sets its heading letter-spaced
    ("A B S T R A C T") with the keywords in a column beside it, so the
    paragraph under the heading in its own column is taken. APA journals print
    no heading at all: their abstract is the paragraph directly above the
    keywords, in the keywords' column, and a structured one is its labelled
    sections from the one that opens it. Only prose is taken -- a block of
    affiliations above the keywords is not an abstract -- and without a heading
    or a keywords line nothing is: an unheaded first paragraph could as well be
    the introduction, and a guess would be metadata made up.
    """
    if doc is None:
        return None, None, None
    for index in range(pages):
        blocks = _blocks(doc, index)
        heading = _heading_block(doc, index, blocks)
        if heading is not None and (text := _under_heading(blocks, heading)):
            return text[:ABSTRACT_MAX_CHARS], index, "under its heading"
        keywords = next((b for b in blocks if _KEYWORDS_LINE.match(b[5])), None)
        if keywords is not None and (text := _above_keywords(blocks, keywords)):
            return text[:ABSTRACT_MAX_CHARS], index, "above its keywords"
    return None, None, None


def _resumes_after_footer(lines: list[str], at: int, taken: list[str]) -> int | None:
    """Where an abstract carries on, when the end marker at ``at`` is a footer interrupting it.

    A footer -- the copyright line, "Received ...", the corresponding author --
    sits at the foot of the page, so an abstract that runs on to the next page
    meets it mid-sentence. Only then, and only when the page ends within a few
    lines, is the abstract carried past it; one that has finished its sentence
    has ended.
    """
    if re.sub(r"\s+", " ", " ".join(taken)).rstrip()[-1:] in {".", "!", "?", ""}:
        return None
    for index in range(at, min(at + FOOTER_LINES, len(lines))):
        if lines[index] == PAGE_BREAK:
            following = next((i for i in range(index + 1, len(lines)) if lines[i].strip()), None)
            if following is not None and not (_ABSTRACT_END.match(lines[following])
                                               or _ABSTRACT_HEADING.match(lines[following])):
                return following
            return None
    return None


def _abstract_from(head: str) -> str | None:
    lines = head.splitlines()
    for index, line in enumerate(lines):
        opening = _ABSTRACT_HEADING.match(line)
        if not opening:
            continue
        taken = [opening.group(2)] if opening.group(2).strip() else []
        at = index + 1
        while at < len(lines):
            following = lines[at]
            if following == PAGE_BREAK:
                at += 1
                continue
            if _ABSTRACT_END.match(following) and taken:
                resume = _resumes_after_footer(lines, at, taken)
                if resume is None:
                    break
                at = resume
                continue
            taken.append(following.strip())
            at += 1
            if sum(len(t) for t in taken) >= ABSTRACT_MAX_CHARS:
                break
        abstract = re.sub(r"\s+", " ", " ".join(taken)).strip()[:ABSTRACT_MAX_CHARS]
        # A heading followed by a sentence or two is a table of contents entry,
        # or "Summary" used for something else; an abstract says more.
        if len(abstract) >= 200:
            return abstract
    return None


#: Where the front matter certainly ends, however short the paper. A line of a table of contents is not
#: that place: "References . . . . . 1071", on the first page of a review, names the list and its page, and
#: the paper's own DOI is printed below it.
_REFERENCES = re.compile(r"^\s*(?:#+\s*)?(?:references|bibliography|literature cited)\b"
                         r"(?![^\n]*(?:\.\s?){3,}\s*\d+\s*$)", re.I | re.M)


def _page_texts(data: bytes, pages: int = HEAD_PAGES) -> list[str]:
    """The text of a PDF's first ``pages`` pages, one string per page; none for anything else."""
    doc = _pdf(data)
    if doc is None:
        return []
    with doc:
        texts = [doc[i].get_text() for i in range(min(pages, doc.page_count))]
    return texts if any(t.strip() for t in texts) else []


def head_of(data: bytes, text: str, pages: int = HEAD_PAGES) -> str:
    """The front matter: the first pages of a PDF, or the start of any text,
    stopped at a reference list if one begins there."""
    head = "\n".join(_page_texts(data, pages))
    if not head.strip():
        head = (text or "")[:HEAD_CHARS * pages // HEAD_PAGES]
    end = _REFERENCES.search(head)
    return head[:end.start() if end else HEAD_CHARS]


def front_pages(data: bytes, text: str) -> list[str]:
    """The front matter page by page: page 1 whole, then each later page up to where the body begins.

    Page 1 is read whole, as it always was. A later page counts only while
    the paper has not begun: after a cover sheet the paper's own first page
    is front matter, while a page of its body cites other papers' DOIs.
    """
    pages = _page_texts(data) or [(text or "")[:HEAD_CHARS // HEAD_PAGES]]
    front = []
    for index, page in enumerate(pages):
        end = _REFERENCES.search(page)
        page = page[:end.start()] if end else page
        body = _BODY_START.search(page)
        front.append(page if index == 0 or body is None else page[:body.start()])
        if body is not None or end is not None:
            break
    return front


def _abstract_head(data: bytes, text: str) -> str:
    """The first pages with their page breaks marked and their running heads left out.

    A line printed on more than one page -- the journal's name, the article's
    short title -- or a page number is the page's furniture, not the abstract's
    text, and an abstract that runs on to the next page would otherwise carry it.
    """
    pages = _page_texts(data)
    if not pages:
        return head_of(data, text)
    counts: dict[str, int] = {}
    for page in pages:
        for line in {line.strip() for line in page.splitlines() if 0 < len(line.strip()) <= 100}:
            counts[line] = counts.get(line, 0) + 1
    kept = []
    for index, page in enumerate(pages):
        if index:
            kept.append(PAGE_BREAK)
        kept += [line for line in page.splitlines()
                 if counts.get(line.strip(), 0) < 2 and not (index and _RUNNING_HEAD.match(line))]
    head = "\n".join(kept)
    end = _REFERENCES.search(head)
    return head[:end.start() if end else HEAD_CHARS]


def document_details(data: bytes, text: str = "") -> dict[str, Any]:
    """What the document says it is: ``doi``, ``title`` and ``abstract``.

    ``found_in`` says where each was read; ``missing`` names what the document
    does not state as far as these rules can tell.
    """
    doc = _pdf(data)
    metadata: dict[str, Any] = {}
    if doc is not None:
        metadata = dict(doc.metadata or {})
    head = head_of(data, text)
    # The front matter only: a page of the body can already be citing others.
    front = front_pages(data, text)
    doi, doi_from = _doi_from(metadata, front)
    abstract = (_abstract_from(_abstract_head(data, text)) or _abstract_from(head)
                or _abstract_from((text or "")[:HEAD_CHARS * 2]))
    abstract_from, abstract_page = "under its heading", None
    if not abstract:
        abstract, abstract_page, abstract_from = _block_abstract(doc, len(front))
    title, title_from = _title_from(doc, metadata, head, front, abstract_page)
    if doc is not None:
        doc.close()
    front_text = "\n".join(front)
    pmid = _PMID.search(front_text)
    details: dict[str, Any] = {"doi": doi, "title": title, "abstract": abstract,
                               "authors": _authors_from(metadata), "year": _year_from(front_text) or _year_from(head),
                               "journal": _journal_from(metadata), "pmid": pmid.group(1) if pmid else None,
                               "found_in": {}}
    for field, where in (("doi", doi_from), ("title", title_from), ("abstract", abstract_from),
                         ("authors", "embedded metadata"), ("year", "first pages"),
                         ("journal", "embedded metadata"), ("pmid", "front matter")):
        if details[field]:
            details["found_in"][field] = where
    details["missing"] = [field for field in EXPECTED if not details[field]]
    return details


def _front_dois(first_page: str) -> set[str]:
    return {doi for match in DOI_PATTERN.finditer(first_page) if (doi := normalise_doi(match.group(0)))}


def identity(details: dict[str, Any], record: dict[str, Any], data: bytes = b"", text: str = "") -> dict[str, Any]:
    """Whether the document is the paper the record describes.

    ``status`` is ``confirmed``, ``mismatch`` or ``unconfirmed``. The DOIs
    decide when both exist; titles decide otherwise. A document is never
    rejected on this: a mismatch is a warning for whoever decides on it.
    """
    record_doi = normalise_doi(record.get("doi")) or normalise_doi(
        (record.get("resolved_identifiers") or {}).get("doi"))
    document_doi = normalise_doi(details.get("doi"))
    record_title, document_title = _words(record.get("title") or ""), _words(details.get("title") or "")
    head = " ".join(record_title.split()[:8])
    title_agrees = bool(head) and len(record_title) >= 25 and (
        head in document_title or head in _words(head_of(data, text)))
    # Printed anywhere on the first page is enough: it can carry a related
    # article's DOI above its own.
    if record_doi and record_doi in _front_dois(head_of(data, text, pages=1)):
        return {"status": "confirmed", "reason": "the record's DOI is printed on the document's first page"}
    record_pmid, document_pmid = str(record.get("pmid") or "").strip(), str(details.get("pmid") or "")
    if record_pmid and record_pmid == document_pmid:
        return {"status": "confirmed", "reason": "the document's PMID is the record's"}
    if record_doi and document_doi:
        if record_doi == document_doi:
            return {"status": "confirmed", "reason": "the document's DOI is the record's"}
        if title_agrees:
            # A preprint or an accepted manuscript carries its own DOI.
            return {"status": "confirmed", "reason": f"the title matches, though the document's DOI is {document_doi}"}
        return {"status": "mismatch", "names_another_paper": True,
                "reason": f"the document's DOI is {document_doi}, the record's is {record_doi}"}
    if title_agrees:
        return {"status": "confirmed", "reason": "the record's title is the document's"}
    if record_title and document_title and len(record_title) >= 25:
        return {"status": "mismatch", "names_another_paper": True,
                "reason": f"the document's title is \"{details['title'][:200]}\""}
    # The document names itself nowhere these rules can read, but the record's
    # DOI, or a title long enough to be specific, would be on the first pages.
    if record_doi or len(record_title) >= 40:
        return {"status": "mismatch",
                "reason": "neither the DOI nor the title of this record appears on the document's first pages"}
    return {"status": "unconfirmed", "reason": "neither a DOI nor a title could be compared"}
