"""Sample-photo export (samples.py) on synthetic labels and images only."""
import re
import struct

import pandas as pd
import pytest
import yaml
from PIL import Image

from brset_fusion.run import main as run_main
from brset_fusion import samples
from brset_fusion.samples import main as samples_main
from brset_fusion.samples import pick
from synth import make_labels, write_images

QUALITY = ["focus", "illumination", "image_field", "artifacts"]


@pytest.fixture
def env(tmp_path):
    """Labels, images carrying their ids as EXIF / ICC profile / JPEG comment, a config and the patient split."""
    labels = make_labels(150, seed=3)
    labels.loc[labels["DR_ICDR"] == "3", "focus"] = "0"  # no quality-adequate grade 3: the fallback case
    labels.to_csv(tmp_path / "labels.csv", index=False)
    write_images(labels, tmp_path / "img", size=40)
    for iid, pid in zip(labels["image_id"], labels["patient_id"]):
        f = tmp_path / "img" / f"{iid}.jpg"
        with Image.open(f) as im:
            im.load()
        exif = Image.Exif()
        exif[0x010E] = f"{iid} {pid}"  # ImageDescription
        im.save(f, exif=exif, icc_profile=f"{iid} {pid}".encode(), comment=f"{iid} {pid}".encode())
    conf = tmp_path / "config.yaml"
    conf.write_text(yaml.safe_dump({"cohort": "all", "paths": {
        "labels_csv": str(tmp_path / "labels.csv"), "image_dir": str(tmp_path / "img"),
        "run_dir": str(tmp_path / "runs" / "{tag}"), "reports_dir": str(tmp_path / "reports" / "{tag}")}}))
    run_main(["--config", str(conf), "--stage", "split"])
    run = tmp_path / "runs" / "all_icdr2"
    split = pd.read_csv(run / "split.csv", dtype=str).set_index("patient_id")["split"]
    labels = labels.set_index("image_id")

    def export(out="figures/samples", *args):
        samples_main(["--config", str(conf), "--out", str(tmp_path / out), *args])
        return sorted((tmp_path / out).iterdir(), key=lambda f: f.name)  # by name: Windows paths sort case-blind

    def mapped():  # sample file -> label row of its image, from the local-only mapping
        m = dict(line.split("\t") for line in (run / "samples_map.txt").read_text().splitlines())
        return {f: labels.loc[i] for f, i in m.items()}, m

    return type("Env", (), dict(tmp=tmp_path, run=run, split=split, labels=labels, export=staticmethod(export),
                                mapped=staticmethod(mapped)))


def chunk_types(png: bytes) -> list[str]:
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    pos, types = 8, []
    while pos < len(png):
        (n,), kind = struct.unpack(">I", png[pos:pos + 4]), png[pos + 4:pos + 8].decode()
        types.append(kind)
        pos += 12 + n
    return types


def test_one_train_image_per_grade_one_per_patient_deterministic(env, capsys):
    files = env.export()
    assert [f.name for f in files] == ["README.md", *(f"icdr{g}_1.png" for g in range(5))]
    rows, first = env.mapped()
    assert sorted(rows) == [f"icdr{g}_1.png" for g in range(5)]
    for name, r in rows.items():
        assert name.startswith(f"icdr{r['DR_ICDR']}_")  # the grade in the file name is the image's label
        assert env.split[r["patient_id"]] == "train"
        if r["DR_ICDR"] != "3":
            assert (r[QUALITY] == "1").all()
    assert len({r["patient_id"] for r in rows.values()}) == 5
    out = capsys.readouterr().out
    assert "ICDR 3: FALLBACK" in out and out.count("FALLBACK") == 1
    assert "LOCAL USE ONLY" in out and "Never commit" in out and "git add" not in out
    assert set(env.split[env.labels["patient_id"]]) > {"train"}  # other splits exist, so train-only is a real filter

    again = env.export("again")
    assert env.mapped()[1] == first
    assert [f.read_bytes() for f in again] == [f.read_bytes() for f in files]

    env.export("two", "--per-grade", "2", "--no-quality-filter")
    rows, _ = env.mapped()
    assert len(rows) > 5 and len({r["patient_id"] for r in rows.values()}) == len(rows)
    assert {env.split[r["patient_id"]] for r in rows.values()} == {"train"}


def test_pick_fills_every_grade_that_can_be_filled_when_patients_overlap():
    # Grade 0: A and B; grade 1: five images, all of patient A. Grade 0 must leave A to grade 1.
    df = pd.DataFrame({"image_id": list("abcdefghij"), "patient_id": list("ABAAAAACDE"),
                       "grade": [0, 0, 1, 1, 1, 1, 1, 2, 3, 4], "ok": True})
    for seed in range(20):
        p = pick(df, 1, seed)
        assert p.set_index("file")["patient_id"].to_dict() == {
            "icdr0_1.png": "B", "icdr1_1.png": "A", "icdr2_1.png": "C", "icdr3_1.png": "D", "icdr4_1.png": "E"}
        assert pick(df, 1, seed)["image_id"].tolist() == p["image_id"].tolist()  # same seed, same images
        two = pick(df, 2, seed)  # a second sample of grade 0 may not cost grade 1 its only patient
        assert two.set_index("file")["patient_id"].to_dict() == p.set_index("file")["patient_id"].to_dict()
    assert len({pick(df, 1, seed)["image_id"].iloc[1] for seed in range(20)}) > 1  # the seed chooses A's grade-1 image


def test_pick_fills_every_grade_when_two_grades_share_patients_in_a_chain(capsys):
    # Grade 0: A, B; grade 1: A, C; grade 2: C. The only complete choice is B/0, A/1, C/2 (plus D/3, E/4).
    df = pd.DataFrame({"image_id": list("abcdefg"), "patient_id": list("ABACCDE"), "grade": [0, 0, 1, 1, 2, 3, 4], "ok": True})
    for seed in (42, *range(20)):
        assert pick(df, 1, seed).set_index("file")["patient_id"].to_dict() == {
            "icdr0_1.png": "B", "icdr1_1.png": "A", "icdr2_1.png": "C", "icdr3_1.png": "D", "icdr4_1.png": "E"}
    assert "only" not in capsys.readouterr().out

    pick(df[df["grade"] != 4].replace({"patient_id": {"B": "A"}}), 1, 42)  # grades 0-2 share A and C; no grade 4
    out = capsys.readouterr().out
    assert out.count("only 0 of 1 sample(s): no unused patient was left for this grade") == 1
    assert "ICDR 4: only 0 of 1 sample(s): the train split has no image of this grade" in out


def test_pick_takes_each_patient_once():
    # A has two grade-0 images; C is the only grade-4 patient and also has a grade-3 image; D has grade 3 too.
    df = pd.DataFrame({"image_id": list("abcdefg"), "patient_id": list("AABCCDD"), "grade": [0, 0, 0, 3, 4, 3, 3], "ok": True})
    for seed in range(20):
        p = pick(df, 2, seed).set_index("file")["patient_id"]
        assert sorted(p[["icdr0_1.png", "icdr0_2.png"]]) == ["A", "B"]
        assert p.drop(["icdr0_1.png", "icdr0_2.png"]).to_dict() == {"icdr3_1.png": "D", "icdr4_1.png": "C"}


def test_outputs_carry_no_metadata_and_no_ids(env):
    files = env.export("figures/samples", "--long-side", "32")
    ids = [*env.labels.index, *env.labels["patient_id"].unique()]
    with Image.open(env.tmp / "img" / f"{env.labels.index[0]}.jpg") as src:  # the sources do carry ids
        assert src.info["icc_profile"] and src.getexif()[0x010E] and src.size == (52, 40)
    for f in files:
        assert re.fullmatch(r"README\.md|icdr[0-4]_\d+\.png", f.name)
        data = f.read_bytes()
        assert not [i for i in ids if i in f.name or i.encode() in data], f.name
        if f.suffix == ".png":
            assert set(chunk_types(data)) == {"IHDR", "IDAT", "IEND"}  # no tEXt / iTXt / zTXt / eXIf / iCCP
            with Image.open(f) as im:
                assert max(im.size) == 32 and not im.info
    readme = (env.tmp / "figures" / "samples" / "README.md").read_text(encoding="utf-8")
    assert all(f"`icdr{g}_1.png` | {g} |" in readme for g in range(5))
    # the id mapping exists in the run folder only
    assert [f.relative_to(env.tmp).as_posix() for f in env.tmp.rglob("samples_map.txt")] == ["runs/all_icdr2/samples_map.txt"]
    assert set(env.mapped()[1].values()) <= set(env.labels.index)


def test_refuses_existing_samples_without_overwrite(env):
    first = env.export("s", "--per-grade", "2", "--no-quality-filter")
    before = {f.name: f.read_bytes() for f in first}
    with pytest.raises(SystemExit, match="--overwrite"):
        env.export("s")
    assert {f.name: f.read_bytes() for f in (env.tmp / "s").iterdir()} == before  # nothing touched
    names = [f.name for f in env.export("s", "--overwrite")]
    assert names == ["README.md", *(f"icdr{g}_1.png" for g in range(5))]  # the stale icdr*_2.png are gone


def test_out_inside_a_git_repository_must_be_ignored_there(env):
    """The photos are never committed: the default figures/samples is ignored by this repository's .gitignore, any
    other folder of a repository is refused, and a folder outside every repository is fine."""
    import shutil
    import subprocess
    from pathlib import Path
    if not shutil.which("git"):
        pytest.skip("git not available")
    repo = Path(__file__).parents[1]
    if (repo / ".git").exists():  # a checkout of this repository, not a source archive
        assert not samples.committable(repo / "figures" / "samples")
        for out in ("figures/other", "docs/samples", "figures/diagrams", "reports/x"):
            assert samples.committable(repo / out), out
    mine = env.tmp / "repo"
    subprocess.run(["git", "init", "-q", str(mine)], check=True)
    with pytest.raises(SystemExit, match="not ignored there: nothing written"):
        env.export("repo/photos")
    assert not (mine / "photos").exists() and not list(env.tmp.rglob("samples_map.txt*"))
    (mine / ".gitignore").write_text("photos/\n")
    assert [f.name for f in env.export("repo/photos")] == ["README.md", *(f"icdr{g}_1.png" for g in range(5))]


def test_out_may_not_contain_the_run_folder(env):
    with pytest.raises(SystemExit, match="must not contain the run directory"):
        env.export("runs")


@pytest.mark.parametrize("flag", ["--long-side", "--per-grade"])
def test_bad_size_or_count_is_refused_before_anything_changes(env, flag):
    env.export("s")
    before = snapshot(env)
    with pytest.raises(SystemExit, match="at least 1"):
        env.export("s", "--overwrite", flag, "0")
    assert snapshot(env) == before


def test_failed_export_leaves_the_previous_samples_and_mapping(env, monkeypatch):
    env.export("s")
    before, real, calls = snapshot(env), samples.export, []

    def failing(src, dst, long_side):
        calls.append(dst)
        if len(calls) == 2:
            raise OSError("disk full")
        real(src, dst, long_side)

    monkeypatch.setattr(samples, "export", failing)
    with pytest.raises(OSError, match="disk full"):
        env.export("s", "--overwrite", "--seed", "7", "--per-grade", "2", "--no-quality-filter")
    assert len(calls) == 2 and snapshot(env) == before  # PNGs, README and mapping byte-identical; no temp folder left

    monkeypatch.undo()
    env.export("s", "--overwrite", "--seed", "7")
    assert snapshot(env) != before and set(env.mapped()[1]) == {f"icdr{g}_1.png" for g in range(5)}


def fail_replace(monkeypatch, n) -> list:
    """The n-th os.replace of a run raises, as when a viewer holds a file open; the others are real."""
    real, calls = samples.os.replace, []

    def replace(src, dst):
        calls.append(str(dst))
        if len(calls) == n:
            raise PermissionError(f"{dst} in use")
        real(src, dst)

    monkeypatch.setattr(samples.os, "replace", replace)
    return calls


@pytest.mark.parametrize("n, step", [(1, "moving the old folder aside"), (2, "moving the new folder to out"),
                                     (3, "replacing the mapping")])
def test_failed_install_restores_the_previous_samples_and_mapping(env, monkeypatch, n, step):
    env.export("s", "--long-side", "32")
    before = snapshot(env)
    calls = fail_replace(monkeypatch, n)
    with pytest.raises(PermissionError, match="in use"):
        env.export("s", "--overwrite", "--seed", "7", "--per-grade", "2", "--no-quality-filter", "--long-side", "16")
    assert len(calls) == n and calls[-1].endswith("samples_map.txt") == (n == 3), step
    # PNGs, README and mapping byte-identical; no staging or backup folder and no samples_map.txt.new left
    assert snapshot(env) == before

    monkeypatch.undo()
    env.export("s", "--overwrite", "--seed", "7", "--long-side", "16")
    after = snapshot(env)
    assert set(after) == set(before)  # the same files and folders, nothing left over ...
    assert not [k for k in after if k.endswith((".png", "_map.txt")) and after[k] == before[k]]  # ... all replaced


def test_backup_that_cannot_be_removed_does_not_undo_the_new_samples(env, monkeypatch, capsys):
    env.export("s", "--long-side", "32")
    old_map = env.mapped()[1]
    monkeypatch.setattr(samples.shutil, "rmtree", lambda *a, **k: None)  # the old folder stays behind
    files = env.export("s", "--overwrite", "--seed", "7", "--long-side", "16")
    assert "delete that folder by hand" in capsys.readouterr().out
    assert [f.name for f in files] == ["README.md", *(f"icdr{g}_1.png" for g in range(5))] and env.mapped()[1] != old_map
    for f in files[1:]:
        with Image.open(f) as im:
            assert max(im.size) == 16


@pytest.mark.parametrize("n", [1, 2])
def test_failed_first_export_leaves_no_folder_and_no_mapping(env, monkeypatch, n):
    before = snapshot(env)
    calls = fail_replace(monkeypatch, n)
    with pytest.raises(PermissionError, match="in use"):
        env.export("s")
    assert len(calls) == n and snapshot(env) == before and not (env.tmp / "s").exists()


def snapshot(env) -> dict:
    """Every file and folder outside the label/image/config inputs: the samples, their README, the run folder and
    anything a run left next to them (folders map to None)."""
    return {f.relative_to(env.tmp).as_posix(): f.read_bytes() if f.is_file() else None for f in env.tmp.rglob("*")
            if f.relative_to(env.tmp).parts[0] != "img" and not (f.is_file() and f.parent == env.tmp)}
