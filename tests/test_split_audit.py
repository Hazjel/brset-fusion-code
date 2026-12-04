"""split_audit on synthetic labels only: identical test patients, one patient moved, phase-1 file gone."""
import ast
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from brset_fusion import split_audit
from brset_fusion.config import load_config
from brset_fusion.run import _cohort
from brset_fusion.split import split_patients
from brset_fusion.split_phase1 import PHASE1
from synth import make_labels

ROOT = Path(__file__).resolve().parents[1]
PHASE2 = "runs/diabetes_icdr2_fm_full/split.csv"
OLD = "runs/diabetes_icdr2/split.csv"


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A phase-2 run folder with its split, in an empty working directory. Returns (cfg, the split, the ids)."""
    monkeypatch.chdir(tmp_path)
    labels = make_labels(400, seed=3)
    labels.to_csv("labels.csv", index=False)
    Path("c.yaml").write_text(yaml.safe_dump({"paths": {"labels_csv": "labels.csv", "run_dir": "runs/{tag}_fm_full",
                                                        "reports_dir": "reports/{tag}_fm_full"}}))
    cfg = load_config("c.yaml")
    s = split_patients(_cohort(cfg), 42)
    Path(PHASE2).parent.mkdir(parents=True)
    s.to_csv(PHASE2)
    return cfg, s, set(labels["patient_id"]) | set(labels["image_id"])


def written(ids):
    """The two report files, after checking that they hold no patient or image id."""
    text = {f: Path(f"reports/diabetes_icdr2_fm_full/split_audit.{f}").read_text(encoding="utf-8") for f in ("json", "md")}
    assert not [i for i in ids if i in text["json"] or i in text["md"]]
    return json.loads(text["json"]), text["md"]


def test_identical_test_patients_from_the_phase1_file(run, capsys):
    cfg, s, ids = run
    Path(OLD).parent.mkdir()
    s.to_csv(OLD)
    split_audit.main(["--config", "c.yaml", "--preset", "c.yaml"])
    res, md = written(ids)
    n = int((s == "test").sum())
    assert res["phase1"]["source"] == "file" and res["test_patients_identical"] and res["all_four_parts_identical"]
    assert (res["phase1"]["test_patients"], res["phase2"]["test_patients"], res["test_patients_in_both"]) == (n, n, n)
    assert res["test_patients_in_one_phase_only"] == 0 and res["phase1"]["test_images"] == res["phase2"]["test_images"] > n
    assert "**Test patients identical: yes.**" in md and not [i for i in ids if i in capsys.readouterr().out]
    # the run folders can live elsewhere (a worktree): same result, reports still under the current folder
    Path("runs").rename("elsewhere")
    split_audit.main(["--config", "c.yaml", "--preset", "c.yaml", "--runs-root", "elsewhere"])
    moved, _ = written(ids)
    assert moved["phase1"]["source"] == "file" and moved["test_patients_identical"] and moved["test_patients_in_both"] == n


def test_one_patient_differs(run):
    cfg, s, ids = run
    old = s.copy()
    old[old.index[old == "test"][0]] = "train"  # one phase-2 test patient was a training patient in phase 1
    Path(OLD).parent.mkdir()
    old.to_csv(OLD)
    res = split_audit.audit(cfg)
    n = int((s == "test").sum())
    assert not res["test_patients_identical"] and not res["all_four_parts_identical"]
    assert (res["phase1"]["test_patients"], res["phase2"]["test_patients"]) == (n - 1, n)
    assert (res["test_patients_in_both"], res["test_patients_in_one_phase_only"]) == (n - 1, 1)
    assert "**Test patients identical: no.**" in split_audit.markdown(res)


def test_phase1_file_missing_is_made_again_and_said_so(run):
    cfg, s, ids = run
    split_audit.main(["--config", "c.yaml", "--preset", "c.yaml"])
    res, md = written(ids)
    assert res["phase1"]["source"] == "recreated" and "made again" in md and "split_phase1.py" in res["phase1"]["what"]
    assert res["test_patients_identical"] and res["test_patients_in_one_phase_only"] == 0  # same code, labels and seed
    moved = s.copy()
    moved[moved.index[moved == "test"][0]] = "val_a"
    moved.to_csv(PHASE2)
    assert split_audit.audit(cfg)["test_patients_in_one_phase_only"] == 1  # a changed phase-2 file is seen


def test_refuses_without_a_phase2_split_a_named_phase1_file_or_two_different_files(run):
    cfg, s, _ = run
    with pytest.raises(SystemExit, match="not found"):
        split_audit.audit(cfg, "nowhere/split.csv")
    with pytest.raises(SystemExit, match="phase-1 file itself"):
        split_audit.audit(cfg, PHASE2)
    Path(PHASE2).unlink()
    with pytest.raises(SystemExit, match="no split to audit"):
        split_audit.audit(cfg)


def test_phase1_code_is_the_code_of_the_tag():
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")

    if git("rev-parse", "-q", "--verify", PHASE1["tag"]).returncode:
        pytest.skip(f"{PHASE1['tag']} is not in this clone")
    copy = (ROOT / "src/brset_fusion/split_phase1.py").read_text(encoding="utf-8").split("verbatim copy from the tag below this line ----\n")[1]
    assert copy == git("show", f"{PHASE1['tag']}:src/brset_fusion/split.py").stdout.replace("\r\n", "\n")
    assert git("rev-parse", f"{PHASE1['tag']}:src/brset_fusion/split.py").stdout.strip() == PHASE1["split_blob"]
    assert git("rev-parse", f"{PHASE1['tag']}:src/brset_fusion/data.py").stdout.strip() == PHASE1["data_blob"]
    # cohort and target of a split that is made again come from data.prepare: every top-level statement of the
    # phase-1 data.py (prepare, its helpers and constants) must still be there unchanged. Only imports and the image
    # dataset, which no split reads, may move.
    def top(src):
        return {ast.dump(n) for n in ast.parse(src).body
                if not isinstance(n, (ast.Import, ast.ImportFrom)) and getattr(n, "name", "") != "FundusDataset"}

    moved = top(git("show", f"{PHASE1['tag']}:src/brset_fusion/data.py").stdout) \
        - top((ROOT / "src/brset_fusion/data.py").read_text(encoding="utf-8"))
    assert not moved, "data.py moved away from the tag: copy the phase-1 prepare into split_phase1.py before changing it"
