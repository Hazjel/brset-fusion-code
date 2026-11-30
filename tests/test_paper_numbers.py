"""The manuscript in paper/ against the committed reports.

- the tables and the reference list are what paper/build.py builds from reports/ and references.bib;
- every NUMBERS.md row with a file source agrees with that file;
- every number in the prose of draft.md is a row of NUMBERS.md;
- every reference has a DOI or a URL and is cited, and every citation has a reference;
- no claim the results cannot carry.
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
sys.path.insert(0, str(PAPER))
import build  # noqa: E402  (paper/build.py)

ALIAS = {"D:": "reports/diabetes_icdr2_fm_full/", "A:": "reports/all_icdr2_fm_full/", "LIT:": "docs/literature/"}
NUM = r"(?<![\w.])[+−]?\d[\d,]*(?:\.\d+)?(?![\d]*[A-Za-z])"


def read(rel):
    return (PAPER / rel).read_text(encoding="utf-8")


def norm(tok):
    return tok.replace("−", "-").lstrip("+").replace(",", "").rstrip(".")


def numbers(text):
    return [norm(t) for t in re.findall(NUM, text)]


def rows():
    """The rows of "Numbers in the text": value, claim, source, locator, check."""
    out = []
    for line in read("NUMBERS.md").split("## Numbers in the text")[1].splitlines():
        cells = [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line)[1:-1]]
        if len(cells) == 5 and cells[4] in ("json", "json-ci", "csv", "text", "manual"):
            out.append(dict(zip(("value", "claim", "source", "locator", "check"), cells)))
    return out


def source(row):
    rel = row["source"].strip("`")
    for short, full in ALIAS.items():
        rel = rel.replace(short, full)
    return ROOT / rel


def at(row, *more):
    node = json.loads(source(row).read_text(encoding="utf-8"))
    for key in [*row["locator"].split(" > "), *more]:
        node = node[int(key)] if isinstance(node, list) else node[key]
    return node


def same(printed, value):
    """`printed` is `value` rounded to the decimals that were printed."""
    decimals = len(printed.split(".")[1]) if "." in printed else 0
    return f"{value:.{decimals}f}" == f"{float(printed):.{decimals}f}"


def test_tables_and_reference_list_are_built_from_the_reports():
    for rel, text in build.build().items():
        assert read(rel) == text, f"paper/{rel} is not what `python paper/build.py` writes"
    draft = read("draft.md")
    for name in (*build.TABLES, "references"):  # every block is there once, opened and closed
        assert draft.count(f"<!-- BEGIN {name} -->") == draft.count(f"<!-- END {name} -->") == 1, name
    assert set(re.findall(r"<!-- (?:BEGIN|END) (\S+) -->", draft)) == {*build.TABLES, "references"}


def test_numbers_md_agrees_with_its_sources():
    checked = 0
    for row in rows():
        printed = numbers(row["value"])
        if row["check"] == "json":
            assert len(printed) == 1 and same(printed[0], at(row)), row
        elif row["check"] == "json-ci":
            node = at(row)
            point, interval = ("auroc", "auroc_ci95") if "auroc" in node else ("delta", "ci95")
            assert len(printed) == 3, row
            assert all(same(p, v) for p, v in zip(printed, [node[point], *node[interval]])), row
        elif row["check"] == "csv":
            study, column, quote = row["locator"].split(" : ", 2)
            with open(source(row), encoding="utf-8", newline="") as f:
                cell = {r["study_id"]: r for r in csv.DictReader(f)}[study][column]
            assert quote in cell, row
        elif row["check"] == "text":
            assert row["locator"] in source(row).read_text(encoding="utf-8"), row
        if row["check"] in ("json", "json-ci"):
            checked += len(printed)
    assert checked >= 15  # the acceptance bar; the file holds far more


def test_every_number_of_the_prose_is_in_numbers_md():
    listed = {n for row in rows() for n in numbers(row["value"])}
    text = build.prose(read("draft.md"))
    text = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    for noise in (r"\[@[^\]]*\]", r"https?://\S+", r"`[^`]*`", r"\bv?\d+\.\d+\.\d+\b",
                  r"Sections? \d+(?:\.\d+)?(?: (?:to|and) \d+(?:\.\d+)?)?"):
        text = re.sub(noise, " ", text)
    need = {n for n in numbers(text) if "." in n or (int(n) >= 100 and not 1900 <= int(n) <= 2100)}
    assert need and not need - listed, sorted(need - listed)


def test_references_have_a_doi_or_url_and_match_the_citations():
    refs = build.bib()
    assert len(refs) == read("references.bib").count("\n@") + read("references.bib").startswith("@")
    for key, fields in refs.items():
        assert fields.get("doi") or fields.get("url"), key
        assert fields.get("author") and fields.get("title") and fields.get("year"), key
    assert set(build.cited(read("draft.md"))) == set(refs)


def test_no_claim_the_results_cannot_carry():
    text = build.prose(read("draft.md")).lower()
    for phrase in ("state of the art", "state-of-the-art", "significantly", "outperform", "superior"):
        assert phrase not in text, phrase
