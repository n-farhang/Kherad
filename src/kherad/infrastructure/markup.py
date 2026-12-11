"""Full texts that arrive as markup, read as the text a person would read.

Europe PMC and PMC return JATS XML; Elsevier's article API returns its own
full-text XML; publisher pages are HTML. Handed over as
markup, an assessor spends much of its reading on tags -- a typical JATS
article is a third markup -- and a sentence it quotes faithfully ("We used
k-means.") is not in the source, which holds ``We used <italic>k</italic>-means.``,
so the quote is voided as ungrounded. Converted once, here, the assessor and
the verifier read the same plain text.

Sections become Markdown headings, so a reader can find the methods and results
by name. The reference list, author affiliations, history and licence are left
out: they are not evidence about the study, and they are long.
"""
from __future__ import annotations

import re
from html.parser import HTMLParser

#: JATS/HTML elements whose content is not read at all.
_SKIP = {
    "ref-list", "processing-meta", "contrib-group", "aff", "author-notes", "history", "permissions",
    "funding-group", "counts", "custom-meta-group", "self-uri", "related-article", "tex-math",
    "mml:annotation", "annotation", "alternatives", "script", "style", "noscript", "nav", "footer",
    "header", "head", "journal-meta", "pub-date", "article-categories", "issn", "publisher", "fn-group",
    "ref", "object-id", "supplementary-material", "article-id", "article-version", "pub-history",
    "elocation-id", "volume", "issue", "fpage", "lpage", "article-version-alternatives",
}
#: ``alternatives`` holds one thing in several forms. Around a formula they are TeX,
#: MathML and an image, and one reading is enough; around a table PMC puts the
#: table's image beside the table itself, and skipping it drops every cell. So it is
#: skipped except inside a ``table-wrap``, where its only text is the table's.
_READ_IN_TABLES = {"alternatives"}
#: Elsevier's full-text XML, read as the JATS element it corresponds to. Its
#: ``head`` repeats the title and abstract given in ``coredata``, and is skipped
#: with an HTML page's.
_ELSEVIER = {
    "ce:section": "sec", "ce:abstract-sec": "sec", "ce:section-title": "title", "ce:para": "p",
    "ce:simple-para": "p", "ce:caption": "caption", "ce:table": "table-wrap", "ce:figure": "fig",
    "row": "tr", "entry": "td", "dc:title": "article-title", "dc:description": "abstract", "prism:doi": "p",
}
#: Of Elsevier's ``coredata`` -- a record of identifiers, dates and links -- only
#: these are read: what the article is, and its abstract.
_COREDATA = "coredata"
_COREDATA_READ = {"dc:title", "dc:description", "prism:doi"}
_SKIP |= {"xocs:meta", "ce:bibliography", "ce:author-group", "ce:affiliation", "ce:correspondence",
          "ce:footnote", "ce:acknowledgment", "ce:doctopics", "objects", "scopus-id", "scopus-eid", "pubmed-id"}
_BLOCK = {"p", "div", "li", "list-item", "caption", "tr", "article-title", "abstract", "kwd-group",
          "table-wrap", "fig", "boxed-text", "disp-quote", "def-item", "trans-abstract", "br"}
_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}


class _Reader(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip = 0           # nesting of the skipped element inside itself
        self.skip_tag = ""
        self.depth = 0          # JATS <sec> nesting
        self.title: list[str] | None = None
        self.title_level = 0
        self.coredata = False   # inside Elsevier's coredata, where only a few elements are read
        self.row = 0            # inside a table row, which is kept on one line
        self.tables = 0         # inside a table-wrap, where a table's alternatives are read

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.skip_tag:
            self.skip += tag == self.skip_tag
            return
        if (tag in _SKIP and not (self.tables and tag in _READ_IN_TABLES)) or (
                self.coredata and tag not in _COREDATA_READ):
            self.skip_tag, self.skip = tag, 1
            return
        if tag == _COREDATA:
            self.coredata = True
            return
        tag = _ELSEVIER.get(tag, tag)
        self.tables += tag == "table-wrap"
        if tag == "sec":
            self.depth += 1
        elif tag in ("title", "article-title") or tag in _HEADINGS:
            self.title, self.title_level = [], _HEADINGS.get(tag, min(6, self.depth + 1))
        elif tag == "abstract":
            self.out.append("\n\n## Abstract\n\n")
        elif tag == "tr":
            self.row += 1
            self.out.append("\n\n")
        elif tag in ("td", "th"):
            self.out.append(" | ")
        elif tag in _BLOCK:
            self.out.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if self.skip_tag:
            if tag == self.skip_tag:
                self.skip -= 1
                self.skip_tag = self.skip_tag if self.skip else ""
            return
        if tag == _COREDATA:
            self.coredata = False
            return
        tag = _ELSEVIER.get(tag, tag)
        if tag == "table-wrap":
            self.tables = max(0, self.tables - 1)
        if tag == "sec":
            self.depth = max(0, self.depth - 1)
        elif self.title is not None and (tag in ("title", "article-title") or tag in _HEADINGS):
            text = re.sub(r"\s+", " ", "".join(self.title)).strip()
            if text:
                self.out.append("\n\n" + "#" * max(1, self.title_level) + " " + text + "\n\n")
            self.title = None
        elif tag == "tr":
            self.row = max(0, self.row - 1)
            self.out.append(" |\n")
        elif tag in _BLOCK:
            self.out.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self.skip_tag:
            return
        if self.row:
            # Elsevier's XML breaks lines between a row's cells; a row is one line.
            data = data.replace("\n", " ")
        (self.title if self.title is not None else self.out).append(data)


def markup_to_text(markup: str) -> str:
    """Readable text of a JATS or HTML document, sections as Markdown headings."""
    reader = _Reader()
    reader.feed(re.sub(r"<!DOCTYPE[^>]*>", "", markup, flags=re.I))
    reader.close()
    text = "".join(reader.out)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def is_markup(text: str) -> bool:
    """Whether a text file is JATS or HTML rather than prose that mentions a tag."""
    head = text[:4000].lower()
    return bool(re.search(r"<article[\s>]", head) or re.search(r"<html[\s>]", head)
                or "<full-text-retrieval-response" in head
                or head.lstrip().startswith("<?xml") or "<!doctype html" in head)
