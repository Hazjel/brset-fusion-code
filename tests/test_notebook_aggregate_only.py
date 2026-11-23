"""notebooks/*.ipynb may read aggregate reports only: no label file, image folder, run folder or per-image ids."""
import json
import re
import shutil
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from brset_fusion import preproc_ablation

ROOT = Path(__file__).parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
FORBIDDEN_SOURCE = re.compile(r"labels_csv|image_dir|fundus_photos|label_brset|config\.local|embed_cache|[\"'/\\]runs[\"'/\\]"
                              r"|split\.csv|\.npy|\.jpg|\.png[\"']|read_csv|Image\.open")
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


def check_outputs(nb, name, *local):
    """No failed cell, no per-image id and no local path (a drive letter, or one of `local`) in any output."""
    for c in nb.cells:
        for o in c.get("outputs", []):
            assert o.get("output_type") != "error", f"{name}: a cell failed; re-run the notebook"
            text = str(o.get("text", "")) + str(o.get("data", {}).get("text/plain", "")) + str(o.get("data", {}).get("text/html", ""))
            assert not PER_IMAGE_ID.search(text), f"{name}: per-image id in an output"
            assert "C:/" not in text and "C:\\" not in text, f"{name}: local path in an output"
            assert not any(p in text for p in local), f"{name}: local path in an output"


def execute(path, cwd):
    """The notebook run from top to bottom in a fresh kernel (a failing cell raises). The file is not rewritten."""
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(cwd)}}).execute()
    return nb


def test_every_notebook_has_its_rule():
    assert {p.name for p in NOTEBOOKS} == set(MUST_READ)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_reads_aggregate_reports_only(path):
    nb = nbformat.read(path, as_version=4)
    code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    for read, name, folder in ((SAMPLE_READ, "SAMPLES", SAMPLES_DIR), (DIAGRAM_READ, "DIAGRAMS", DIAGRAMS_DIR)):
        if read in code:  # only from that folder, and its name must not be pointed anywhere else
            assert code.count(f"{name} =") == 1 and folder in code, f"{name} must be {folder.split(' = ')[1]}"
            code = code.replace(read, "")
    assert "imread" not in code, "images may be read from figures/samples and figures/diagrams only"
    assert not FORBIDDEN_SOURCE.search(code), FORBIDDEN_SOURCE.search(code).group(0)
    files = set(re.findall(r"[\w.-]+\.json", code))
    assert files <= AGGREGATE, f"aggregate JSON reports only, not {files - AGGREGATE}"
    assert MUST_READ[path.name] in code
    # every file that is read is read from reports/
    assert code.count("read_text(") == code.count('ROOT / "reports" /') > 0
    assert not re.search(r"\bopen\(|read_json|read_excel|read_parquet|read_table|np\.load|glob\(|read_bytes", code)
    check_outputs(nb, path.name)  # the outputs committed with the notebook


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_executes_without_error_outputs_or_local_paths(path):
    nb = execute(path, path.parent)
    check_outputs(nb, path.name, str(ROOT), ROOT.as_posix())
    assert any(c.get("outputs") for c in nb.cells)


def test_preprocessing_notebook_shows_the_ablation_once_its_report_exists(tmp_path):
    """Until the owner's run there is no preproc_ablation.json, and the notebook says so. Here it also runs on a copy
    of the aggregate reports with a made-up ablation report of the real shape (preproc_ablation.summarise)."""
    path = ROOT / "notebooks" / "preprocessing.ipynb"
    committed = nbformat.read(path, as_version=4)
    said = "".join(str(o.get("text", "")) for c in committed.cells for o in c.get("outputs", []))
    assert ("belum ada hasil ablation" in said) == (not list((ROOT / "reports").glob("*/preproc_ablation.json")))

    (tmp_path / "notebooks").mkdir()
    shutil.copy(path, tmp_path / "notebooks")
    shutil.copytree(ROOT / "figures" / "diagrams", tmp_path / "figures" / "diagrams")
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
        (tmp_path / "reports" / folder).mkdir(parents=True)
        shutil.copy(ROOT / "reports" / folder / "preproc_cv.json", tmp_path / "reports" / folder)
        res = preproc_ablation.summarise(raw, {"cohort": cohort, "subset_patients": None})
        (tmp_path / "reports" / folder / "preproc_ablation.json").write_text(
            json.dumps({"header": {"reference_reproduces_stage3": True}, **res}))
    nb = execute(tmp_path / "notebooks" / "preprocessing.ipynb", tmp_path / "notebooks")
    check_outputs(nb, path.name, str(tmp_path), tmp_path.as_posix())
    text = "".join(str(o.get("text", "")) + str(o.get("data", {}).get("text/html", "")) for c in nb.cells
                   for o in c.get("outputs", []))
    assert "belum ada hasil ablation" not in text and all(v in text for v in preproc_ablation.VARIANTS)
    assert "crop518: ΔAUROC +0.0050 [+0.0010; +0.0090], lebih tinggi dari crop392 (beda nyata)" in text
    assert "clahe392: ΔAUROC -0.0070 [-0.0120; -0.0020], lebih rendah dari crop392 (beda nyata)" in text
    assert text.count(", setara dengan crop392") == 4 and text.count("(sama dengan tahap 3)") == 2
    assert "tidak dinilai (hanya pasien diabetes)" in text  # the all-patients rows
