"""Sample-photo export (samples.py) on synthetic labels and images only."""
import re
import struct

import pandas as pd
import pytest
import yaml
from PIL import Image

from brset_fusion.run import main as run_main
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
    assert "BEFORE `git add`: open EVERY image" in out
    assert set(env.split[env.labels["patient_id"]]) > {"train"}  # other splits exist, so train-only is a real filter

    again = env.export("again")
    assert env.mapped()[1] == first
    assert [f.read_bytes() for f in again] == [f.read_bytes() for f in files]

    env.export("two", "--per-grade", "2", "--no-quality-filter")
    rows, _ = env.mapped()
    assert len(rows) > 5 and len({r["patient_id"] for r in rows.values()}) == len(rows)
    assert {env.split[r["patient_id"]] for r in rows.values()} == {"train"}


def test_pick_takes_each_patient_once_and_serves_the_rarest_grade_first():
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


def test_out_may_not_contain_the_run_folder(env):
    with pytest.raises(SystemExit, match="must not contain the run directory"):
        env.export("runs")
