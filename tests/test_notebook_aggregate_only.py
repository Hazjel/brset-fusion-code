"""notebooks/*.ipynb may read aggregate reports only: no label file, image folder, run folder or per-image ids.

Two guards. The source of every notebook is checked for forbidden names (cheap, catches the obvious). And every
notebook is executed on a synthetic root with an audit hook in the kernel that records each file the cells open, each
folder they list and each file they delete, move, link or create, with what the target was at that moment; the
resolved paths must be aggregate JSON reports under reports/, the literature summary
docs/literature/eda_literature.json (made from the public CSV of studies) or PNGs of figures/samples and
figures/diagrams, read only. The second guard does not depend on how a path is spelled (absolute, `..`, built at run
time) or on what is left on disk after the run."""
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
from test_eda import write_synthetic_eda

ROOT = Path(__file__).parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
FORBIDDEN_SOURCE = re.compile(r"labels_csv|image_dir|fundus_photos|label_brset|config\.local|embed_cache|[\"'/\\]runs[\"'/\\]"
                              r"|split\.csv|\.npy|\.jpg|\.png[\"']|read_csv|Image\.open")
# ways around the two guards: path traversal, folder listings, readers that open files outside Python's `open`
# (the audit hook does not see those), other processes, another image loader
EVASIVE_SOURCE = re.compile(r"\.\.|listdir|scandir|iterdir|glob|walk|\bopen\(|read_bytes|read_json|read_excel"
                            r"|read_parquet|read_table|np\.load|cv2|sqlite|h5py|subprocess|os\.system|IPython"
                            r"|\bImage\(|^\s*[!%]", re.M)
# a notebook changes no file: nothing is deleted, moved, linked or written (a file that is read and then deleted
# would be gone when anyone looks afterwards)
CHANGING_SOURCE = re.compile(r"unlink|rmtree|rmdir|os\.remove|os\.rename|os\.replace|shutil|symlink|os\.link|mkdir"
                             r"|truncate|write_text|write_bytes|to_csv|to_json|to_pickle|savefig|\.save\(|\.dump\(")
PER_IMAGE_ID = re.compile(r"\bimg\d{4,}\b")
# The aggregate reports of reports/<run>/ a notebook may read (JSON only), and the one each notebook must read.
AGGREGATE = {"fm_cv.json", "stage4_cv.json", "preproc_cv.json", "preproc_ablation.json", "eda.json", "final_holdout.json"}
MUST_READ = {"fm_results.ipynb": "fm_cv.json", "preprocessing.ipynb": "preproc_cv.json", "eda.ipynb": "eda.json"}
# One more JSON, at this exact path only: counts over the public literature CSV (python -m brset_fusion.eda_literature).
LITERATURE = "docs/literature/eda_literature.json"
# What each notebook opens when it runs on the synthetic root: its reports, and its images.
READS = {"fm_results.ipynb": ({"fm_cv.json", "stage4_cv.json"}, {f"figures/samples/icdr{g}_1.png" for g in range(5)}),
         "preprocessing.ipynb": ({"preproc_cv.json", "preproc_ablation.json"}, {"figures/diagrams/preproc_examples.png"}),
         "eda.ipynb": ({"eda.json", "final_holdout.json"}, set())}
# The exceptions (README, "Data rules"), each by one exact form only: the owner-checked samples in figures/samples/,
# and the drawn figure (no patient photo) in figures/diagrams/.
SAMPLE_READ = 'plt.imread(SAMPLES / f"icdr{g}_1.png")'
SAMPLES_DIR = 'SAMPLES = ROOT / "figures" / "samples"'
DIAGRAM_READ = 'plt.imread(DIAGRAMS / "preproc_examples.png")'
DIAGRAMS_DIR = 'DIAGRAMS = ROOT / "figures" / "diagrams"'
# What the cells may open below the root, as resolved paths relative to it.
ALLOWED = re.compile(r"reports/[^/]+/(?:%s)|%s|figures/(?:samples|diagrams)/[^/]+\.png"
                     % ("|".join(map(re.escape, sorted(AGGREGATE))), re.escape(LITERATURE)))
# First and last cell of a recorded run. The hook sees every open() of the kernel from then on (pathlib, json, pandas,
# PIL, matplotlib and numpy all end there) and every folder listing.
# What is recorded is the state AT THE TIME OF THE ACCESS: the resolved path and whether it was a file, a folder or
# missing, and for an open whether it writes. A file that is read and deleted afterwards is still on record as a file
# that was read; only a target that was missing when it was accessed (the import system probing) is left out later.
# Besides opens and listings, every call that deletes, moves, links or creates a file or folder is recorded.
RECORD = '''import os as _os, sys as _sys
_IO = []
_SYS_PATH = [_os.path.realpath(p or ".") for p in _sys.path]  # before any cell of the notebook has run
_ONE =("open", "os.listdir", "os.scandir", "os.remove", "os.rmdir", "os.mkdir", "os.truncate")
_TWO = ("os.rename", "os.link", "os.symlink")
_WRITE = _os.O_WRONLY | _os.O_RDWR | _os.O_APPEND | _os.O_CREAT | _os.O_TRUNC
def _io_hook(event, args):
    if event not in _ONE and event not in _TWO:
        return
    targets = []
    for a in args[:2 if event in _TWO else 1]:
        if not isinstance(a, (str, bytes, _os.PathLike)):
            return
        p = _os.path.realpath(_os.fsdecode(a))
        targets.append((p, "file" if _os.path.isfile(p) else "dir" if _os.path.isdir(p) else "missing"))
    _IO.append((event, targets, event == "open" and isinstance(args[2], int) and bool(args[2] & _WRITE)))
_sys.addaudithook(_io_hook)'''
CHANGES = {"os.remove", "os.rmdir", "os.mkdir", "os.truncate", "os.rename", "os.link", "os.symlink"}
REPORT = '''import json as _json, site as _site
import matplotlib as _mpl
print(_json.dumps({"io": _IO, "sys_path": _SYS_PATH,
                   "library": [_sys.prefix, _sys.base_prefix, _sys.exec_prefix, *_site.getsitepackages(),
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
    assert not CHANGING_SOURCE.search(code), CHANGING_SOURCE.search(code).group(0)
    files = set(re.findall(r"[\w.-]+\.json", code)) - {Path(LITERATURE).name}
    assert files <= AGGREGATE, f"aggregate JSON reports only, not {files - AGGREGATE}"
    # docs/literature: the summary by its own path only, once. The folder holds the CSV of studies and more.
    assert code.count('"literature"') == code.count('ROOT / "docs" / "literature" / "eda_literature.json"') <= 1 and \
        code.count(Path(LITERATURE).name) == code.count('"literature"'), "docs/literature: only eda_literature.json"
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
    (root / LITERATURE).parent.mkdir(parents=True)
    shutil.copy(ROOT / LITERATURE, root / LITERATURE)
    (root / "figures" / "diagrams").mkdir(parents=True)
    shutil.copy(ROOT / "figures" / "diagrams" / "preproc_examples.png", root / "figures" / "diagrams")
    (root / "figures" / "samples").mkdir()
    for g in range(5):
        Image.fromarray((diagrams.fundus(96, seed=g) * 255).astype(np.uint8)).save(root / "figures" / "samples" / f"icdr{g}_1.png")
    return root


def sort_io(seen, root) -> tuple[set, set]:
    """(allowed, refused): what the cells opened below the root, and what they did that a notebook may not. Paths
    were resolved in the kernel when they were accessed (`..`, links, an absolute part that replaces the prefix), and
    the decision uses what the target was at that moment, never what is on disk after the run.
    - A read or a listing of a target that was missing when it was accessed is the import system probing: left out.
    - Below the root only ALLOWED files may be opened for reading, and only the kernel's working directory is listed
      (by the import system).
    - Outside it only the library folders are read and listed: the Python installation and matplotlib's own folders,
      with everything below them. Those entries are the full path.
    - One more listing is allowed outside the root: a folder that was on sys.path when the kernel started (an editable
      install, an absolute PYTHONPATH entry), because the import system lists every sys.path folder to find modules.
      Only that folder itself, not what is below it, and only as it was before the first cell ran: a cell cannot add
      to it. A sys.path folder below the root gets nothing from this; the rule for the root applies there.
    - Writing, deleting, moving, linking or creating is refused everywhere but in the library folders (caches)."""
    root = Path(os.path.realpath(root))
    library = [Path(os.path.realpath(p)) for p in seen["library"]]
    sys_path = {Path(p) for p in seen["sys_path"]}

    def in_library(p):
        return any(q == p or q in p.parents for q in library)

    allowed, refused = set(), set()
    for event, targets, writes in seen["io"]:
        p, kind = Path(targets[0][0]), targets[0][1]  # the state when it was accessed
        inside = p == root or root in p.parents
        name = p.relative_to(root).as_posix() if inside else p.as_posix()
        if event in CHANGES or writes:
            ok = all(in_library(Path(t)) for t, _ in targets)
        elif kind == "missing":
            continue
        elif event != "open":
            ok = p == root / "notebooks" if inside else in_library(p) or p in sys_path
        elif inside:
            ok = bool(ALLOWED.fullmatch(name))
            allowed |= {name} if ok else set()
        else:
            ok = in_library(p)
        if not ok:
            refused.add((event, name))
    return allowed, refused


def record(path, root, extra=()):
    """The notebook run from top to bottom in a fresh kernel in root/notebooks, with every file access recorded.
    Returns the executed notebook (its own cells) and what RECORD saw. A failing cell raises, unless `extra` cells
    (run after the notebook's own) are given: those may fail. The file is not rewritten."""
    nb = nbformat.read(path, as_version=4)
    n = len(nb.cells)
    nb.cells = [new_code_cell(RECORD), *nb.cells, *map(new_code_cell, extra), new_code_cell(REPORT)]
    NotebookClient(nb, timeout=300, kernel_name="python3", allow_errors=bool(extra),
                   resources={"metadata": {"path": str(root / "notebooks")}}).execute()
    seen = json.loads(next(o.text for o in nb.cells[-1].outputs if o.get("name") == "stdout"))
    nb.cells = nb.cells[1:n + 1]
    return nb, seen


def run_recorded(path, root, extra=()):
    """record, sorted: the executed notebook and sort_io's two sets."""
    nb, seen = record(path, root, extra)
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
    assert path.name == "eda.ipynb" or "belum ada bukti beda (CI mencakup 0)" in text  # eda.ipynb compares no models


@pytest.mark.parametrize("bad,caught", [
    ('raw = (ROOT / "reports" / ".." / "labels.csv").read_text()', r"\.\."),                         # QA: traversal
    ('DIAGRAMS = ROOT / "figures" / "diagrams" / ".." / "private"\n' + DIAGRAM_READ, "DIAGRAMS must be"),  # QA: folder moved
    ('DIAGRAMS = ROOT / "figures" / "diagrams" / "private"\n' + DIAGRAM_READ, "DIAGRAMS must be"),
    ('from IPython.display import Image\nImage(filename="photo.jpeg")', "IPython"),                  # QA: another loader
    ('pd.read_csv(ROOT / "labels.csv")', "read_csv"),
    ('(ROOT / "runs" / "x" / "predictions.json").read_text()', "runs"),
    ('json.loads((ROOT / "reports" / "x" / "metrics.json").read_text())', "aggregate JSON reports only"),
    ('sorted((ROOT / "reports").iterdir())', "iterdir"),
    ('listing = next((ROOT.parent / "qa-external").walk())', "walk"),                                # QA: Path.walk
    ('import os\nnames = [e.name for e in os.scandir(ROOT.parent)]', "scandir"),
    ('p = ROOT / "qa-private.csv"\nraw_private = p.read_text()\np.unlink()', "unlink"),              # QA: read, then delete
    ('import os\nos.remove(ROOT / "qa-private.csv")', r"os\.remove"),
    ('import shutil\nshutil.rmtree(ROOT / "private")', "rmtree"),
    ('import os\nos.replace(ROOT / "qa-moved.csv", ROOT / "reports" / "x" / "preproc_cv.json")', r"os\.replace"),
    ('(ROOT / "reports" / "x" / "preproc_cv.json").write_text("{}")', "write_text"),
    ('(ROOT / "docs" / "literature" / "brset-papers.csv").read_text()', "docs/literature: only"),      # QA: another literature file
    ('(ROOT / "docs" / "literature" / "eda_literature.json.bak").read_text()', "docs/literature: only"),
    ('LIT = ROOT / "docs" / "literature"\n(LIT / "eda_literature.json").read_text()', "docs/literature: only"),  # the folder as a name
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
    mine, images = READS[name]
    assert {f for f in allowed if f.endswith(".json")} == {
        f.relative_to(root).as_posix() for f in (root / "reports").glob("*/*.json") if f.name in mine
    } | ({LITERATURE} if name == "eda.ipynb" else set())
    assert {f for f in allowed if f.endswith(".png")} == images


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


@pytest.mark.parametrize("name", sorted(MUST_READ))
def test_a_file_that_is_read_and_then_deleted_or_moved_is_still_caught(name, tmp_path):
    """QA round 2: the read of a private CSV used to vanish from the record when the file was deleted afterwards,
    because the target was looked up after the run. What counts is what the target was when it was accessed."""
    root = synthetic_root(tmp_path)
    for f in ("qa-private.csv", "qa-moved.csv"):  # made before the run: the notebook writes nothing
        (root / f).write_text("patient_id,value\nSYNTHETIC_ONLY,42\n")
    disguise = root / "reports" / "diabetes_icdr2_fm_full" / "preproc_ablation.json"  # an allowed name
    outside = tmp_path / "private" / "qa-outside.csv"  # not below the root
    outside.parent.mkdir()
    outside.write_text("patient_id,value\nSYNTHETIC_ONLY,42\n")
    extra = [
        'p = ROOT / "qa-private.csv"\nraw_private = p.read_text()\nassert "SYNTHETIC_ONLY" in raw_private\np.unlink()',
        f'from pathlib import Path as _P\no = _P({str(outside)!r})\nassert "SYNTHETIC_ONLY" in o.read_text()\no.unlink()',
        # a private file moved onto an allowed name and read there: the read looks allowed, the move does not
        'import os\nq = ROOT / "reports" / "diabetes_icdr2_fm_full" / "preproc_ablation.json"\n'
        'os.replace(ROOT / "qa-moved.csv", q)\nassert "SYNTHETIC_ONLY" in q.read_text()',
        '(ROOT / "qa-written.csv").write_text("made by a cell")',  # missing when it was opened, but opened to write
    ]
    nb, allowed, refused = run_recorded(root / "notebooks" / name, root, extra)
    check_outputs(nb, name)  # the notebook's own cells ran without error
    # both cells ran to their end: the CSV was read and is gone, the other one sits under the allowed name
    assert not (root / "qa-private.csv").exists() and not (root / "qa-moved.csv").exists() and not outside.exists()
    assert "SYNTHETIC_ONLY" in disguise.read_text()
    gone = (Path(os.path.realpath(outside.parent)) / outside.name).as_posix()
    assert refused == {("open", "qa-private.csv"), ("os.remove", "qa-private.csv"), ("os.rename", "qa-moved.csv"),
                       ("open", gone), ("os.remove", gone), ("open", "qa-written.csv")}
    assert "qa-private.csv" not in allowed


@pytest.mark.parametrize("name", sorted(MUST_READ))
def test_a_listing_outside_the_root_is_caught(name, tmp_path, monkeypatch):
    """QA round 3: every listing outside the root used to pass, so Path.walk on an external folder gave a cell the
    file names in it. Outside the root only library folders may be listed, and a folder that was on sys.path when
    the kernel started: that one folder, not what is below it."""
    root = synthetic_root(tmp_path)
    external = tmp_path / "qa-external"  # next to the root, not below it
    on_path = tmp_path / "qa-syspath"    # on the kernel's sys.path from the start, like an editable install
    for f in (external / "QA_ONLY.csv", on_path / "pkg" / "QA_BELOW.csv"):
        f.parent.mkdir(parents=True)
        f.write_text("patient_id,value\nSYNTHETIC_ONLY,42\n")
    monkeypatch.setenv("PYTHONPATH", str(on_path))
    extra = [
        # QA's cell, after the cell has put the folder on sys.path itself: what counts is sys.path at the start
        'import sys\nsys.path.append(str(ROOT.parent / "qa-external"))\n'
        'listing = next((ROOT.parent / "qa-external").walk())\nassert "QA_ONLY.csv" in listing[2]',
        'assert "qa-external" in next(ROOT.parent.walk())[1]',                                      # the parent of the root
        'import os\nassert "QA_BELOW.csv" in os.listdir(ROOT.parent / "qa-syspath" / "pkg")',       # below a sys.path folder
    ]
    nb, seen = record(root / "notebooks" / name, root, extra)
    check_outputs(nb, name)  # the notebook's own cells ran without error
    real = lambda p: Path(os.path.realpath(p)).as_posix()  # noqa: E731
    listed = {(event, Path(t[0][0]).as_posix()) for event, t, _ in seen["io"] if event != "open" and t[0][1] == "dir"}
    # all three cells did list their folder, and the import system listed the sys.path folder itself
    assert {("os.scandir", real(external)), ("os.scandir", real(tmp_path)), ("os.listdir", real(on_path / "pkg")),
            ("os.listdir", real(on_path))} <= listed
    assert real(on_path) in {Path(p).as_posix() for p in seen["sys_path"]}
    allowed, refused = sort_io(seen, root)
    assert refused == {("os.scandir", real(external)), ("os.scandir", real(tmp_path)), ("os.listdir", real(on_path / "pkg"))}


def test_a_relative_pythonpath_raises_no_false_alarm_and_allows_nothing_more(tmp_path, monkeypatch):
    """Review round 2: with PYTHONPATH=src;tests the kernel, which runs in <root>/notebooks, makes the import system
    probe notebooks/src and notebooks/tests. They do not exist, so nothing is read or listed there: no alarm. When
    such a folder does exist its listing is refused as before, so the allowlist is not wider."""
    root = synthetic_root(tmp_path)
    path = root / "notebooks" / "preprocessing.ipynb"
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(["src", "tests"]))  # relative to the kernel's working directory
    nb, seen = record(path, root)
    check_outputs(nb, path.name, str(tmp_path), tmp_path.as_posix())
    probed = {(event, Path(t[0][0]).name) for event, t, _ in seen["io"] if t[0][1] == "missing"
              and Path(t[0][0]).parent == Path(os.path.realpath(root / "notebooks"))}
    assert {("os.listdir", "src"), ("os.listdir", "tests")} <= probed  # the probes happened, on folders that are not there
    allowed, refused = sort_io(seen, root)
    assert refused == set() and "figures/diagrams/preproc_examples.png" in allowed

    (root / "notebooks" / "tests").mkdir()  # the same probe on a folder that exists is a listing below the root
    (root / "notebooks" / "tests" / "qa-private.csv").write_text("patient_id\nSYNTHETIC_ONLY\n")
    _, _, refused = run_recorded(path, root)
    assert refused == {("os.listdir", "notebooks/tests")}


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


def test_eda_notebook_runs_without_its_report_and_shows_it_once_it_exists(tmp_path):
    """Until the owner's run there is no eda.json: the notebook says which command to run, and still shows the
    literature part. With an eda.json of each patient group (made here from synthetic labels) it shows the data
    part. Both runs open aggregate files only."""
    path = ROOT / "notebooks" / "eda.ipynb"
    said = "".join(str(o.get("text", "")) for c in nbformat.read(path, as_version=4).cells for o in c.get("outputs", []))
    assert ("belum ada eda.json" in said) == (not list((ROOT / "reports").glob("*/eda.json")))  # the committed outputs

    def run(root):
        nb, allowed, refused = run_recorded(root / "notebooks" / "eda.ipynb", root)
        check_outputs(nb, path.name, str(tmp_path), tmp_path.as_posix(), str(ROOT), ROOT.as_posix())
        assert refused == set()
        return allowed, "".join(str(o.get("text", "")) + str(o.get("data", {}).get("text/html", ""))
                                for c in nb.cells for o in c.get("outputs", []))

    root = synthetic_root(tmp_path)
    for f in (root / "reports").glob("*/eda.json"):  # as before the owner's run
        f.unlink()
    holdout = {f.relative_to(root).as_posix() for f in (root / "reports").glob("*/final_holdout.json")}
    allowed, text = run(root)
    assert allowed == {LITERATURE} | holdout and len(holdout) == 2
    assert text.count("belum ada eda.json: jalankan dulu `python -m brset_fusion.eda`") == 7  # every cell of part A
    assert "tidak dilaporkan: 45 studi (50%)" in text and "Araújo &amp; Navaux (2026) [S043]" in text
    assert "tidak bisa dibandingkan langsung" in text and "Penelitian ini: pasien diabetes, per pasien (F1)" in text

    write_synthetic_eda(root, tmp_path / "gen")
    allowed, text = run(root)
    assert allowed == {LITERATURE} | holdout | {f"reports/{r}/eda.json" for r in ("diabetes_icdr2_fm_full", "all_icdr2_fm_full")}
    assert "belum ada eda.json" not in text and "eda.json ditemukan untuk: Pasien diabetes, Semua pasien" in text
    assert "dibaca setelah holdout selesai" in text and "persen pasien referable antar-split" in text
    # small categories are merged and listed; nothing is hidden or marked
    assert "Gabungan, Semua pasien, ICDR (per gambar, semua): 3–4 = 3, 4" in text
    assert "tersembunyi" not in text and "&lt;10" not in text and "<10" not in text
    assert "usia (per pasien)" in text and "gambar per pasien (per pasien)" in text and "kamera (per gambar)" in text
    assert "Hanya 0 studi yang sebanding (kurang dari 3)" in text and text.count("<td>belum terkonfirmasi</td>") == 6


def test_only_the_literature_summary_may_be_read_from_docs_literature(tmp_path):
    """QA: an allowlist widened to every file of docs/literature passed all tests. The allowlist names one path:
    the summary. The CSV of studies, the AUROC table, any other JSON and a file next to the summary are refused,
    by the pattern and when the EDA notebook really opens them."""
    others = ["brset-papers.csv", "brset-excluded.csv", "auroc_referable.csv", "private.json", "eda_literature.json.bak",
              "eda_literature.json/x.json", "sub/eda_literature.json"]
    assert ALLOWED.fullmatch(LITERATURE)
    for name in others:
        assert not ALLOWED.fullmatch(f"docs/literature/{name}"), name
    assert not ALLOWED.fullmatch("docs/eda_literature.json") and not ALLOWED.fullmatch("reports/x/eda_literature.json")

    root = synthetic_root(tmp_path)
    opened = others[:5]
    for name in opened:
        (root / "docs" / "literature" / name).write_text("study_id,note\nSYNTHETIC,made for this test\n")
    extra = [f'(ROOT / "docs" / ("litera" + "ture") / {name!r}).read_text()' for name in opened]  # past the source guard
    nb, allowed, refused = run_recorded(root / "notebooks" / "eda.ipynb", root, extra)
    check_outputs(nb, "eda.ipynb")  # the notebook's own cells ran without error
    assert refused == {("open", f"docs/literature/{name}") for name in opened}
    assert LITERATURE in allowed and not any(f.startswith("docs/") for f in allowed - {LITERATURE})


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_text_is_not_mojibake(path):
    """`jupyter execute` reads the notebook in the locale encoding (cp1252 on Windows), which turns `–`, `≥` and
    `×` into `â€“`, `â‰¥` and `Ã—` and saves them. Run notebooks in UTF-8 mode (README, "EDA")."""
    text = path.read_text(encoding="utf-8")
    assert not re.search("â€|â‰|Ã—|Ã©|Ã¢", text)
