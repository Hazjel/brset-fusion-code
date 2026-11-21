"""notebooks/*.ipynb may read aggregate reports only: no label file, image folder, run folder or per-image ids."""
import re
from pathlib import Path

import nbformat
import pytest

NOTEBOOKS = sorted((Path(__file__).parents[1] / "notebooks").glob("*.ipynb"))
FORBIDDEN_SOURCE = re.compile(r"labels_csv|image_dir|fundus_photos|label_brset|config\.local|embed_cache|[\"'/\\]runs[\"'/\\]"
                              r"|split\.csv|\.npy|\.jpg|\.png[\"']|read_csv|Image\.open")
PER_IMAGE_ID = re.compile(r"\bimg\d{4,}\b")
# The one exception (README, "Data rules"): the owner-checked samples in figures/samples/, read by this exact form only.
SAMPLE_READ = 'plt.imread(SAMPLES / f"icdr{g}_1.png")'
SAMPLES_DIR = 'SAMPLES = ROOT / "figures" / "samples"'


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_reads_aggregate_reports_only(path):
    nb = nbformat.read(path, as_version=4)
    code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    if SAMPLE_READ in code:  # only from figures/samples, and SAMPLES must not be pointed anywhere else
        assert code.count("SAMPLES =") == 1 and SAMPLES_DIR in code, "SAMPLES must be ROOT / figures / samples"
        code = code.replace(SAMPLE_READ, "")
    assert "imread" not in code, "images may be read from figures/samples only"
    assert not FORBIDDEN_SOURCE.search(code), FORBIDDEN_SOURCE.search(code).group(0)
    assert "fm_cv.json" in code
    for c in nb.cells:
        for o in c.get("outputs", []):
            assert o.get("output_type") != "error", f"{path.name}: a cell failed; re-run the notebook"
            text = str(o.get("text", "")) + str(o.get("data", {}).get("text/plain", "")) + str(o.get("data", {}).get("text/html", ""))
            assert not PER_IMAGE_ID.search(text), f"{path.name}: per-image id in an output"
            assert "C:/" not in text and "C:\\" not in text, f"{path.name}: local path in an output"
