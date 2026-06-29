import re


TABLE_STAT_PATTERNS = [
    r"\btable\b",
    r"\btabular\b",
    r"\bstat(istics?)?\b",
    r"\bpercentage\b",
    r"\bpercent\b",
    r"\bmean\b",
    r"\bmedian\b",
    r"\bcount\b",
    r"\bcompare\b",
    r"\bhow many\b",
    r"\brate\b",
    r"\bchart\b",
    r"\bfigure\b",
]

GLOBAL_OVERVIEW_PATTERNS = [
    r"\boverview\b",
    r"\bsummar(y|ize)\b",
    r"\bmain\b",
    r"\bgeneral\b",
    r"\btheme\b",
    r"\bdiscuss\b",
    r"\bdescribe\b",
    r"\bwhat is this document about\b",
]


def route_question(question: str) -> str:
    q = (question or "").lower()
    for p in TABLE_STAT_PATTERNS:
        if re.search(p, q):
            return "table_or_stat"
    for p in GLOBAL_OVERVIEW_PATTERNS:
        if re.search(p, q):
            return "global_overview"
    return "default_page"
