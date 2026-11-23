"""notebooks/*.ipynb may read aggregate reports only: no label file, image folder, run folder or per-image ids.

Two guards. The source of every notebook is checked for forbidden names (cheap, catches the obvious). And every
notebook is executed on a synthetic root with an audit hook in the kernel that records each file the cells open and
each folder they list; the resolved paths must be aggregate JSON reports under reports/ or PNGs of figures/samples and
figures/diagrams. The second guard does not depend on how a path is spelled (absolute, `..`, built at run time)."""
import json
import os
import re
import shutil
from pathlib import Path

import nbformat
import numpy as np
import pytest
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell
from PIL import Image

from brset_fusion import diagrams, preproc_ablation

ROOT = Path(__file__).parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
FORBIDDEN_SOURCE = re.compile(r"labels_csv|image_dir|fundus_photos|label_brset|config\.local|embed_cache|[\"'/\\]runs[\"'/\\]"
                              r"|split\.csv|\.npy|\.jpg|\.png[\"']|read_csv|Image\.open")
# ways around the two guards: path traversal, folder listings, readers that open files outside Python's `open`
# (the audit hook does not see those), other processes, another image loader
EVASIVE_SOURCE = re.compile(r"\.\.|listdir|scandir|iterdir|glob|os\.walk|\bopen\(|read_bytes|read_json|read_excel"
                            r"|read_parquet|read_table|np\.load|cv2|sqlite|h5py|subprocess|os\.system|IPython"
                            r"|\bImage\(|^\s*[!%]", re.M)
PER_IMAGE_ID = re.compile(r"\bimg\d{4,}\b")
# The aggregate reports of reports/<run>/ a notebook may read (JSON only), and the one each notebook must read.
AGGREGATE = {"fm_cv.json", "stage4_cv.json", "preproc_cv.json", "preproc_ablation.json"}
MUST_READ = {"fm_results.ipynb": "fm_cv.json", "preprocessing.ipynb": "preproc_cv.json"}
# The exceptions (README, "Data rules"), each by one exact form only: the owner-checked samples in figures/samples/,
# and the drawn figure (no patient photo) in figures/diagrams/.
SAMPLE_READ = 'plt.imread(SAMPLES / f"icdr{g}_1.png")'
SAMPLES_DIR = 'SAMPLES = ROOT / "figures" / "samples"'
DIAGRAM_READ = 'plt.imread(DIAGRAMS / "preproc_examples.png")'
DIAGRAMS_DIR = 'DIAGRAMS = ROOT / "figures" / "diagrams"'
# What the cells may open below the root, as resolved paths relative to it.
ALLOWED = re.compile(r"reports/[^/]+/(?:%s)|figures/(?:samples|diagrams)/[^/]+\.png" % "|".join(map(re.escape, sorted(AGGREGATE))))
# First and last cell of a recorded run. The hook sees every open() of the kernel from then on (pathlib, json, pandas,
# PIL, matplotlib and numpy all end there) and every folder listing.
RECORD = '''import os as _os, sys as _sys
_IO = []
def _io_hook(event, args):
    if event in ("open", "os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes, _os.PathLike)):
        _IO.append((event, _os.path.abspath(_os.fsdecode(args[0]))))
_sys.addaudithook(_io_hook)'''
REPORT = '''import json as _json, site as _site
import matplotlib as _mpl
print(_json.dumps({"io": _IO, "library": [_sys.prefix, _sys.base_prefix, _sys.exec_prefix, *_site.getsitepackages(),
                                          _site.getusersitepackages(), _mpl.get_cachedir(), _mpl.get_configdir()]}))'''
WORDING = re.compile(r"setara|merugikan|melewati 0", re.I)  # words that read a CI including 0 as equivalence


def check_source(code, name):
    """The static guard, on the code of one notebook."""
    for read, var, folder in ((SAMPLE_READ, "SAMPLES", SAMPLES_DIR), (DIAGRAM_READ, "DIAGRAMS", DIAGRAMS_DIR)):
        if read in code:  # only from that folder: its name is set once, by exactly this line (a comment may follow)
            assert code.count(f"{var} =") == 1 and re.search(rf"^{re.escape(folder)}\s*(#.*)?$", code, re.M), \
                f"{var} must be {folder.split(' = ')[1]}"
            code = code.replace(read, "")
    assert "imread" not in code, "images may be read from figures/samples and figures/diagrams only"
    assert not FORBIDDEN_SOURCE.search(code), FORBIDDEN_SOURCE.search(code).group(0)
    assert not EVASIVE_SOURCE.search(code), EVASIVE_SOURCE.search(code).group(0)
    files = set(re.findall(r"[\w.-]+\.json", code))
    assert files <= AGGREGATE, f"aggregate JSON reports only, not {files - AGGREGATE}"
    assert MUST_READ[name] in code and 'ROOT / "reports"' in code


def check_outputs(nb, name, *local):
    """No failed cell, no per-image id and no local path (a drive letter, or one of `local`) in any output."""
    for c in nb.cells:
        for o in c.get("outputs", []):
            assert o.get("output_type") != "error", f"{name}: a cell failed; re-run the notebook"
            text = str(o.get("text", "")) + str(o.get("data", {}).get("text/plain", "")) + str(o.get("data", {}).get("text/html", ""))
            assert not PER_IMAGE_ID.search(text), f"{name}: per-image id in an output"
            assert "C:/" not in text and "C:\\" not in text, f"{name}: local path in an output"
            assert not any(p in text for p in local), f"{name}: local path in an output"


def synthetic_root(tmp_path) -> Path:
    """A folder laid out like the repository, holding only what a notebook may read: the notebooks, the aggregate
    JSON reports of this checkout and the drawn figure. The sample photos are replaced by drawn images, so the
    tests open no patient photo."""
    root = tmp_path / "repo"
    (root / "notebooks").mkdir(parents=True)
    for f in NOTEBOOKS:
        shutil.copy(f, root / "notebooks")
    for f in (ROOT / "reports").glob("*/*.json"):
        if f.name in AGGREGATE:
            (root / "reports" / f.parent.name).mkdir(parents=True, exist_ok=True)
            shutil.copy(f, root / "reports" / f.parent.name)
    (root / "figures" / "diagrams").mkdir(parents=True)
    shutil.copy(ROOT / "figures" / "diagrams" / "preproc_examples.png", root / "figures" / "diagrams")
    (root / "figures" / "samples").mkdir()
    for g in range(5):
        Image.fromarray((diagrams.fundus(96, seed=g) * 255).astype(np.uint8)).save(root / "figures" / "samples" / f"icdr{g}_1.png")
    return root


def sort_io(seen, root) -> tuple[set, set]:
    """(allowed, refused): what the cells opened below the root, and what they opened or listed that a notebook may
    not. Every path is resolved first (`..`, links, an absolute part that replaces the prefix). Below the root only
    ALLOWED files may be opened, and only the kernel's working directory is listed (by the import system). Outside
    it only the Python installation and matplotlib's own folders are read; those entries are the full path."""
    root = Path(os.path.realpath(root))
    library = [Path(os.path.realpath(p)) for p in seen["library"]]
    allowed, refused = set(), set()
    for event, target in seen["io"]:
        p = Path(os.path.realpath(target))
        inside = p == root or root in p.parents
        name = p.relative_to(root).as_posix() if inside else p.as_posix()
        if event != "open":
            ok = not inside or p == root / "notebooks"
        elif not p.is_file():
            continue  # the import system probing for a file that is not there
        elif inside:
            ok = bool(ALLOWED.fullmatch(name))
            allowed |= {name} if ok else set()
        else:
            ok = any(q == p or q in p.parents for q in library)
        if not ok:
            refused.add((event, name))
    return allowed, refused


def run_recorded(path, root, extra=()):
    """The notebook run from top to bottom in a fresh kernel in root/notebooks, with every file access recorded.
    Returns the executed notebook (its own cells) and sort_io's two sets. A failing cell raises, unless `extra`
    cells (run after the notebook's own) are given: those are expected to fail. The file is not rewritten."""
    nb = nbformat.read(path, as_version=4)
    n = len(nb.cells)
    nb.cells = [new_code_cell(RECORD), *nb.cells, *map(new_code_cell, extra), new_code_cell(REPORT)]
    NotebookClient(nb, timeout=300, kernel_name="python3", allow_errors=bool(extra),
                   resources={"metadata": {"path": str(root / "notebooks")}}).execute()
    seen = json.loads(next(o.text for o in nb.cells[-1].outputs if o.get("name") == "stdout"))
    nb.cells = nb.cells[1:n + 1]
    return nb, *sort_io(seen, root)


def test_every_notebook_has_its_rule():
    assert {p.name for p in NOTEBOOKS} == set(MUST_READ)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_source_names_aggregate_reports_only(path):
    nb = nbformat.read(path, as_version=4)
    check_source("\n".join(c.source for c in nb.cells if c.cell_type == "code"), path.name)
    check_outputs(nb, path.name)  # the outputs committed with the notebook
    # a CI that includes 0 is not evidence that two models are equally good: no "setara", no "tidak merugikan"
    text = "\n".join(c.source + "".join(str(o.get("text", "")) + str(o.get("data", {}).get("text/html", ""))
                                        for o in c.get("outputs", [])) for c in nb.cells)
    assert not WORDING.search(text), WORDING.search(text).group(0)
    assert "belum ada bukti beda (CI mencakup 0)" in text


@pytest.mark.parametrize("bad,caught", [
    ('raw = (ROOT / "reports" / ".." / "labels.csv").read_text()', r"\.\."),                         # QA: traversal
    ('DIAGRAMS = ROOT / "figures" / "diagrams" / ".." / "private"\n' + DIAGRAM_READ, "DIAGRAMS must be"),  # QA: folder moved
    ('DIAGRAMS = ROOT / "figures" / "diagrams" / "private"\n' + DIAGRAM_READ, "DIAGRAMS must be"),
    ('from IPython.display import Image\nImage(filename="photo.jpeg")', "IPython"),                  # QA: another loader
    ('pd.read_csv(ROOT / "labels.csv")', "read_csv"),
    ('(ROOT / "runs" / "x" / "predictions.json").read_text()', "runs"),
    ('json.loads((ROOT / "reports" / "x" / "metrics.json").read_text())', "aggregate JSON reports only"),
    ('sorted((ROOT / "reports").iterdir())', "iterdir"),
])
def test_source_guard_catches_forbidden_reads(bad, caught):
    read = 'cv = json.loads((ROOT / "reports" / "x" / "preproc_cv.json").read_text())\n'
    check_source(read + DIAGRAMS_DIR + "  # drawn\n" + DIAGRAM_READ, "preprocessing.ipynb")
    with pytest.raises(AssertionError, match=caught):
        check_source(read + bad, "preprocessing.ipynb")


@pytest.mark.parametrize("name", sorted(MUST_READ))
def test_notebook_executes_and_opens_only_aggregate_reports_and_the_two_figure_folders(name, tmp_path):
    root = synthetic_root(tmp_path)
    nb, allowed, refused = run_recorded(root / "notebooks" / name, root)
    check_outputs(nb, name, str(tmp_path), tmp_path.as_posix(), str(ROOT), ROOT.as_posix())
    assert any(c.get("outputs") for c in nb.cells)
    assert refused == set()
    # the recorder saw the reads: the notebook's reports, and its images
    mine = {"fm_cv.json", "stage4_cv.json"} if name == "fm_results.ipynb" else {"preproc_cv.json", "preproc_ablation.json"}
    assert {f for f in allowed if f.endswith(".json")} == {f.relative_to(root).as_posix()
                                                          for f in (root / "reports").glob("*/*.json") if f.name in mine}
    assert {f for f in allowed if f.endswith(".png")} == (
        {f"figures/samples/icdr{g}_1.png" for g in range(5)} if name == "fm_results.ipynb"
        else {"figures/diagrams/preproc_examples.png"})


def test_execution_guard_catches_reads_outside_the_allowlist(tmp_path):
    """Every way out that the reviewer and QA found, added as cells to the real preprocessing notebook and run on
    made-up files: the recorder names each of them, and nothing else."""
    root = synthetic_root(tmp_path)
    private = tmp_path / "private" / "synthetic_private_labels.csv"  # outside the root
    made = [private, root / "labels.csv", root / "data" / "label_brset.csv",
            root / "runs" / "diabetes_icdr2_fm_full" / "split.csv", root / "figures" / "private" / "photo.jpeg",
            root / "reports" / "diabetes_icdr2_fm_full" / "predictions.json"]
    for f in made:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("image_id,patient_id,DR_ICDR\nsynthetic,synthetic,0\n")
    shutil.copy(root / "figures" / "diagrams" / "preproc_examples.png", root / "figures" / "private")
    extra = [
        f"baca({str(private)!r})",                                                  # absolute path, through the notebook's own reader
        '(ROOT / "reports" / ".." / "labels.csv").read_text()',                     # traversal out of reports/
        'DIAGRAMS = ROOT / "figures" / "diagrams" / ".." / "private"\n' + DIAGRAM_READ,  # traversal out of figures/diagrams
        'from IPython.display import Image as _Image\n_Image(filename=str(ROOT / "figures" / "private" / "photo.jpeg"))',
        '(ROOT / ("ru" + "ns") / "diabetes_icdr2_fm_full" / "split.csv").read_text()',   # runs/, spelled at run time
        'pd.read_csv(ROOT / "data" / "label_brset.csv")',                           # the label file
        '(ROOT / "reports" / "diabetes_icdr2_fm_full" / "predictions.json").read_text()',  # JSON, but not an aggregate
        'import os\nos.listdir(ROOT / "runs")',                                     # file names of a run folder
    ]
    nb, allowed, refused = run_recorded(root / "notebooks" / "preprocessing.ipynb", root, extra)
    check_outputs(nb, "preprocessing.ipynb")  # the notebook's own cells still ran without error
    assert refused == {("open", Path(os.path.realpath(private)).as_posix()), ("open", "labels.csv"),
                       ("open", "figures/private/preproc_examples.png"), ("open", "figures/private/photo.jpeg"),
                       ("open", "runs/diabetes_icdr2_fm_full/split.csv"), ("open", "data/label_brset.csv"),
                       ("open", "reports/diabetes_icdr2_fm_full/predictions.json"), ("os.listdir", "runs")}
    assert "figures/diagrams/preproc_examples.png" in allowed and not any("private" in f or "labels" in f for f in allowed)


def test_preprocessing_notebook_shows_the_ablation_once_its_report_exists(tmp_path):
    """Until the owner's run there is no preproc_ablation.json, and the notebook says so. Here it runs on the
    synthetic root with a made-up ablation report of the real shape (preproc_ablation.summarise)."""
    path = ROOT / "notebooks" / "preprocessing.ipynb"
    committed = nbformat.read(path, as_version=4)
    said = "".join(str(o.get("text", "")) for c in committed.cells for o in c.get("outputs", []))
    assert ("belum ada hasil ablation" in said) == (not list((ROOT / "reports").glob("*/preproc_ablation.json")))

    root = synthetic_root(tmp_path)
    order = [*reversed(list(preproc_ablation.VARIANTS.values()))]  # as preproc_ablation.main runs them
    ci = {"dinov2_b_518": (0.001, 0.009), "dinov2_b_graham": (-0.004, 0.006), "dinov2_b_clahe": (-0.012, -0.002),
          "dinov2_b_retina": (-0.003, 0.005)}
    raw = {"n_folds": 5,
           "models": {b: {"auroc_folds": [0.95], "auroc_mean": 0.95 + k / 1000, "auroc_sd": 0.01, "auprc_mean": 0.8,
                          "auprc_sd": 0.02} for k, b in enumerate(order)},
           "pairs": {f"{a} - {b}": {"delta": sum(lim) / 2, "ci95": list(lim), "n_skipped": 0, "flagged": False}
                     for i, a in enumerate(order) for b in order[i + 1:]
                     for lim in [ci[a] if b == "dinov2_b" else (-0.01, 0.01)]}}
    for folder, cohort in (("diabetes_icdr2_fm_full", "diabetes"), ("all_icdr2_fm_full", "all")):
        res = preproc_ablation.summarise(raw, {"cohort": cohort, "subset_patients": None})
        (root / "reports" / folder / "preproc_ablation.json").write_text(
            json.dumps({"header": {"reference_reproduces_stage3": True}, **res}))
    nb, allowed, refused = run_recorded(root / "notebooks" / "preprocessing.ipynb", root)
    check_outputs(nb, path.name, str(tmp_path), tmp_path.as_posix())
    assert refused == set() and sum(f.endswith("preproc_ablation.json") for f in allowed) == 2
    text = "".join(str(o.get("text", "")) + str(o.get("data", {}).get("text/html", "")) for c in nb.cells
                   for o in c.get("outputs", []))
    assert "belum ada hasil ablation" not in text and all(v in text for v in preproc_ablation.VARIANTS)
    assert "crop518: ΔAUROC +0.0050 [+0.0010; +0.0090], lebih tinggi dari crop392 (beda nyata)" in text
    assert "clahe392: ΔAUROC -0.0070 [-0.0120; -0.0020], lebih rendah dari crop392 (beda nyata)" in text
    # a CI that includes 0 is reported as no evidence of a difference, never as equivalence
    assert text.count(", belum ada bukti beda dari crop392 (CI mencakup 0)") == 4 and not WORDING.search(text)
    assert text.count("(sama dengan tahap 3)") == 2
    assert "tidak dinilai (hanya pasien diabetes)" in text  # the all-patients rows
