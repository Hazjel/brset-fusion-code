"""The manuscript in paper/latex/ against the committed reports.

- the tables are what paper/build.py builds from reports/, and main.tex reads every one of them once;
- every NUMBERS.md row with a file source agrees with that file (rows of phase 1: with the file in the archive tag);
- every number in the prose of main.tex is a row of NUMBERS.md;
- every reference has a DOI or a URL and is cited, and every citation has a reference;
- every figure and cross-reference of main.tex exists, and the Overleaf zip holds all of them;
- no claim the results cannot carry.
"""
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
sys.path.insert(0, str(PAPER))
import build  # noqa: E402  (paper/build.py)

ALIAS = {"D:": "reports/diabetes_icdr2_fm_full/", "A:": "reports/all_icdr2_fm_full/", "LIT:": "docs/literature/"}
NUM = r"(?<![\w.])[+−]?\d[\d,]*(?:\.\d+)?(?![\d]*[A-Za-z])"
OVERCLAIMS = ("state of the art", "state-of-the-art", "significantly", "outperform", "superior")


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
        if len(cells) == 5 and cells[4] in ("json", "json-ci", "json-pct", "csv", "text", "git", "manual"):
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


def unlisted(tex):
    """The numbers of the prose of a main.tex that NUMBERS.md does not list (decimals, and counts of 100 and more)."""
    listed = {n for row in rows() for n in numbers(row["value"])}
    text = "\n".join(line for line in build.prose(tex).splitlines() if not line.startswith("#"))
    for noise in (r"https?://\S+", r"`[^`]*`", r"\bv?\d+\.\d+\.\d+\b"):
        text = re.sub(noise, " ", text)
    need = {n for n in numbers(text) if "." in n or (int(n) >= 100 and not 1900 <= int(n) <= 2100)}
    assert need  # the prose was found
    return sorted(need - listed)


def overclaims(tex):
    text = build.prose(tex).lower()
    for term in ("superiority", "ensino superior"):  # a statistical term and the name of an institution (IPTAN), not claims
        text = text.replace(term, "")
    return [phrase for phrase in OVERCLAIMS if phrase in text]


def test_tables_are_built_from_the_reports_and_read_by_main_tex():
    built = build.build()
    for rel, text in built.items():
        assert read(rel) == text, f"paper/{rel} is not what `python paper/build.py` writes"
    assert {f"latex/tables/{f.name}" for f in (PAPER / "latex" / "tables").iterdir()} == set(built)  # no stale file
    assert sorted(re.findall(r"\\input\{tables/(\w+)\}", read("latex/main.tex"))) == sorted(build.TABLES)  # each once


def test_numbers_md_agrees_with_its_sources():
    checked = from_tag = 0
    for row in rows():
        printed = numbers(row["value"])
        if row["check"] == "json":
            assert len(printed) == 1 and same(printed[0], at(row)), row
        elif row["check"] == "json-pct":  # a share stored as a fraction, printed as a percentage
            assert len(printed) == 1 and same(printed[0], 100 * at(row)), row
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
        elif row["check"] == "git":  # a file of the archive tag: `<ref>:<path>`; a clone without the tag cannot check it
            shown = subprocess.run(["git", "show", row["source"].strip("`")], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
            assert shown.returncode or row["locator"] in shown.stdout, row
            from_tag += not shown.returncode
        if row["check"] in ("json", "json-ci"):
            checked += len(printed)
    assert checked >= 15  # the acceptance bar; the file holds far more
    assert from_tag in (0, sum(row["check"] == "git" for row in rows()))  # the tag is there for all rows or for none


def test_every_number_of_the_prose_is_in_numbers_md():
    tex = read("latex/main.tex")
    assert unlisted(tex) == []
    # the check sees a changed number, in the abstract and in a figure caption
    assert unlisted(tex.replace("AUROC of 0.953 (95\\% CI 0.922–0.979)", "AUROC of 0.954 (95\\% CI 0.922–0.979)", 1)) == ["0.954"]
    assert unlisted(tex.replace("with 15 bins; bins with fewer than 10", "with 15 bins; bins with fewer than 1,234", 1)) == ["1234"]


def test_references_have_a_doi_or_url_and_match_the_citations():
    refs = build.bib()
    assert len(refs) == read("latex/references.bib").count("\n@") + read("latex/references.bib").startswith("@")
    for key, fields in refs.items():
        assert fields.get("doi") or fields.get("url"), key
        assert fields.get("author") and fields.get("title") and fields.get("year"), key
    tex = read("latex/main.tex")
    assert set(build.cited(tex)) == set(refs)
    assert build.cited(tex.replace("\\cite{Teo2021}", "\\cite{Teo2021,Nobody2030}", 1))[1] == "Nobody2030"  # a new key is seen


def test_figures_and_cross_references_exist():
    tex = read("latex/main.tex")
    roots = [PAPER / "latex" / d for d in re.findall(r"\{([^{}]+)\}", re.search(r"\\graphicspath\{(.*)\}", tex)[1])]
    figures = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    assert len(figures) > 10  # the figures were found (15: 14 of our own and Fig 1 of the BRSET data paper, CC BY)
    assert not any(name.startswith("samples/") for name in figures)  # no photograph from the credentialed data
    for name in figures:
        assert any((r / f"{name}{ext}").is_file() for r in roots for ext in (".pdf", ".png")), name
    labels = re.findall(r"\\label\{([^}]+)\}", tex + "".join(build.build().values()))
    assert len(labels) == len(set(labels))
    assert set(re.findall(r"\\ref\{([^}]+)\}", tex)) <= set(labels)


def test_overleaf_zip_holds_what_main_tex_needs(tmp_path):
    sys.path.insert(0, str(PAPER / "latex"))
    import make_overleaf_zip
    import zipfile

    with zipfile.ZipFile(make_overleaf_zip.make(tmp_path)) as z:
        names, tex = set(z.namelist()), z.read("main.tex").decode("utf-8")
    assert {"main.tex", "sn-jnl.cls", "sn-mathphys-num.bst", "references.bib", *(f"tables/{k}.tex" for k in build.TABLES)} <= names
    assert "../" not in tex and r"\graphicspath{{figures/}{reports/}}" in tex
    for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
        assert {f"{top}/{name}{ext}" for top in ("figures", "reports") for ext in (".pdf", ".png")} & names, name
    try:
        make_overleaf_zip.make(PAPER / "latex" / "zip")  # never inside the repository
    except SystemExit as e:
        assert "inside the repository" in str(e)
    else:
        raise AssertionError("a zip inside the repository was not refused")


def test_no_claim_the_results_cannot_carry():
    tex = read("latex/main.tex")
    assert overclaims(tex) == []
    assert overclaims(tex.replace("is higher than the AUC they report", "is significantly better than the AUC they report", 1)) == ["significantly"]
    assert overclaims(tex.replace("a cheap, reproducible baseline", "a state of the art baseline", 1)) == ["state of the art"]
    assert overclaims(tex.replace("superiority hypotheses", "superior models", 1)) == ["superior"]  # the bare word is still seen
