"""Synthetic tests. Run from the project root with python -m unittest discover -s tests -v."""
import ast
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tsr


def available(*modules):
    return all(importlib.util.find_spec(name) for name in modules)


def run(*args):
    env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    p = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env,
                       encoding="utf-8", capture_output=True)
    if p.returncode:
        raise AssertionError(p.stdout[-500:] + p.stderr[-1200:])
    return p.stdout


class ReleaseTests(unittest.TestCase):
    def test_syntax(self):
        for folder in ("pathology", "ct"):
            for f in (ROOT / folder).glob("*.py"):
                ast.parse(f.read_text(encoding="utf-8"), filename=str(f))

    def test_fraction(self):
        self.assertEqual(tsr.stromal_percent(3, 1), 25)
        self.assertEqual(tsr.stromal_percent(0, 1), 100)
        self.assertEqual(tsr.stromal_percent(2, 0), 0)
        self.assertIsNone(tsr.stromal_percent(0, 0))
        for bad in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                tsr.stromal_percent(bad, 1)

    def test_csv(self):
        out = run("tsr.py", "areas", "examples/areas.csv")
        self.assertEqual(out, (ROOT / "examples/expected.csv").read_text())

    @unittest.skipUnless(available("numpy"), "requires NumPy")
    def test_mask_and_scores(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            labels = np.array([[0, 0, 1], [0, 2, 3]])
            for mode, arr in [("labels", labels), ("scores", np.eye(5)[labels])]:
                path = Path(tmp) / "patch.npy"
                np.save(path, arr)
                out = run("tsr.py", mode, path, "--tumor", 0, "--stroma", 1)
                self.assertEqual(out.splitlines()[1], "patch,25.000000")
                with self.assertRaises(ValueError):
                    tsr.measure(path, 1, 1, mode == "scores")

    @unittest.skipUnless(available("nibabel", "SimpleITK", "sklearn", "numpy"), "requires CT dependencies")
    def test_ct(self):
        import numpy as np
        import nibabel as nib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mask = np.zeros((14, 16, 18), dtype=np.uint8)
            mask[2:-2, 2:-2, 2:-2] = 1
            image = np.arange(mask.size, dtype=np.float32).reshape(mask.shape)
            affine = np.diag([1.25, 1.25, 2., 1.])
            for filename, array in [("ct", image), ("roi", mask)]:
                nib.save(nib.Nifti1Image(array, affine), root / (filename + ".nii.gz"))
            out = root / "labels" / "demo.nii.gz"
            run("ct/habitats.py", root / "ct.nii.gz", root / "roi.nii.gz", out)
            mapped = nib.load(out)
            lab = mapped.get_fdata()
            np.testing.assert_allclose(mapped.affine, affine)
            self.assertEqual(set(np.unique(lab)), {0, 1, 2, 3, 4})
            np.testing.assert_array_equal(lab > 0, mask > 0)
            run("ct/split_masks.py", out.parent, root / "regions")
            masks = list((root / "regions").rglob("*.nii.gz"))
            self.assertEqual(len(masks), 4)
            np.testing.assert_array_equal(sum(nib.load(p).get_fdata() for p in masks), mask)

    @unittest.skipUnless(available("cv2", "matplotlib", "tqdm", "numpy"), "requires foreground dependencies")
    def test_filter(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rgb = np.full((2, 64, 64, 3), 255, np.uint8)
            rgb[0] = [125, 50, 110]
            np.savez(root / "patch.npz", patches=rgb)
            run("pathology/run.py", "filter", root / "patch.npz", root / "out")
            with np.load(root / "out/filtered.npz") as result:
                np.testing.assert_array_equal(result["patches"], rgb[:1])

    @unittest.skipUnless(available("sklearn", "matplotlib", "tqdm", "numpy"), "requires cluster dependencies")
    def test_cluster(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(12)
            features = rng.normal(size=(64, 60))
            patches = np.zeros((64, 8, 8, 3), dtype=np.uint8)
            np.savez(root / "data.npz", features=features, patches=patches)
            run("pathology/run.py", "cluster", root / "data.npz", root / "out", "--clusters", 3)
            with np.load(next((root / "out").glob("complete_results_*.npz"))) as result:
                self.assertEqual(len(np.unique(result["labels"])), 3)
                np.testing.assert_array_equal(result["features"], features)
                self.assertEqual(result["features_umap"].shape, (64, 2))


if __name__ == "__main__":
    unittest.main()
