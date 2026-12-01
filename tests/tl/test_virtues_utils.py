import sys
import types

import numpy as np
import pandas as pd
import pytest

from spatialproteomics.tl import virtues_utils as vu


def test_aggregate_patch_embeddings_arrays():
    """
    Check that aggregation uses pixel-overlap weights and preserves cell order
    and contributions from overlapping crops. Cells without coverage receive NaN.
    """
    segmentation = np.zeros((16, 16), dtype=np.int32)
    segmentation[:8, :] = 2
    segmentation[:6, :8] = 7
    segmentation[:2, 8:] = 7
    tokens = np.array([[[[1.0], [3.0]], [[5.0], [7.0]]]], dtype=np.float32)
    coords = np.array([[0, 0]], dtype=np.int32)
    ids = np.array([7, 2, 99])

    out = vu._virtues_aggregate_patch_embeddings(tokens, coords, segmentation, ids, 16)
    np.testing.assert_allclose(out[:2], [[1.5], [2.5]])
    assert np.isnan(out[2]).all()
    repeated = vu._virtues_aggregate_patch_embeddings(np.concatenate([tokens, tokens + 2]), np.repeat(coords, 2, axis=0), segmentation, ids, 16)
    np.testing.assert_allclose(repeated[:2], [[2.5], [3.5]])


def test_compute_marker_embeddings(monkeypatch):
    """
    Check that ESM embeddings follow the supplied protein order, preserve
    repeated IDs, and are returned as float32 arrays.
    """
    torch = pytest.importorskip("torch")

    class FakeESM:
        def __init__(self, model_name, device):
            assert model_name == vu.ESM_MODEL

        def embed_sequence(self, sequence):
            return torch.tensor([len(sequence), 1.0], dtype=torch.float64)

    monkeypatch.setitem(sys.modules, "virtues.utils.compute_esm_embeddings", types.SimpleNamespace(ESMWrapper=FakeESM))
    monkeypatch.setattr(vu, "_download_uniprot_fasta", lambda protein_id: protein_id)
    out = vu._compute_virtues_marker_embeddings(["A", "BBB", "A"], device="cpu")
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, [[1, 1], [3, 1], [1, 1]])


def test_array_runners(monkeypatch):
    """
    Check that both runners return arrays and crop metadata from simulated
    model outputs. Cell type predictions suppress "None" and "Unknown" and
    remain available outside the detected instances.
    """
    torch = pytest.importorskip("torch")

    class SegmentationModel:
        def segment_tissue(self, image, channels, tile_size, overlap, batch_size, return_patch_embeddings=False):
            assert image.shape == (1, 16, 16) and channels.tolist() == [0]
            logits = torch.zeros((9, 16, 16))
            logits[0], logits[7], logits[1] = 100, 99, 2
            logits[2, 0, -1] = 3
            segmentation = torch.zeros((16, 16), dtype=torch.long)
            segmentation[:, -2:] = 7
            result = (segmentation, logits)
            return result + (torch.ones((1, 2, 2, 2)), torch.tensor([[0, 0]])) if return_patch_embeddings else result

    image = np.ones((1, 16, 16), dtype=np.float32)
    out = vu._run_virtues_segmentation(image, SegmentationModel(), 16, 2, 4, True, True, device="cpu")
    assert out["cell_type_prediction"].dtype == np.int16 and out["cell_type_prediction"][0, -1] == 2
    assert np.all(out["cell_type_prediction"][:, 0] == 1)
    assert out["patch_embeddings"].shape == (1, 2, 2, 2)
    assert out["patch_metadata"]["crop_stride_px"] == 12
    np.testing.assert_array_equal(out["crop_coords_yx"], [[0, 0]])

    def compute_cells(model, values, channels, mask, **kwargs):
        assert mask.device.type == "cpu" and kwargs["patch_size"] == 8 and kwargs["stride"] == 6
        return torch.tensor([7]), torch.tensor([[2.0, 4.0]]), [torch.ones((2, 2, 2))], [(0, 0)]

    monkeypatch.setitem(sys.modules, "virtues.utils.cell_tokens", types.SimpleNamespace(compute_cell_tokens=compute_cells))
    out = vu._run_virtues_cell_embedding(image, np.full((16, 16), 7), object(), 16, cell_crop_stride=6, batch_size=32, return_patch_embeddings=True, device="cpu")
    assert out["cell_ids"].tolist() == [7]
    np.testing.assert_array_equal(out["cell_embeddings"], [[2, 4]])
    assert out["patch_embeddings"].shape == (1, 2, 2, 2)
    assert out["cell_embedding_metadata"]["cell_crop_stride_px"] == 6
    np.testing.assert_array_equal(out["crop_coords_yx"], [[0, 0]])


def test_shared_virtues_workflow(monkeypatch):
    """
    Check that the shared workflow returns newly computed priors and adds
    model and preprocessing metadata to the outputs.
    """
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    mapping = pd.DataFrame({"marker_name": ["A"], "protein_id": ["P1"]})
    priors = np.ones((1, 2), dtype=np.float32)
    monkeypatch.setattr(vu, "_compute_virtues_marker_embeddings", lambda *a, **k: priors)
    monkeypatch.setattr(vu, "load_virtues_model", lambda **k: (None, None))
    monkeypatch.setattr(vu, "_run_virtues_segmentation", lambda *a, **k: {"segmentation_metadata": {}})

    result = vu._virtues(np.arange(256, dtype=np.float32).reshape(1, 16, 16), mapping)
    np.testing.assert_array_equal(result["new_marker_embeddings"], priors)
    assert result["outputs"]["segmentation_metadata"]["model_name"] == "virtues-sp32"
    assert result["outputs"]["segmentation_metadata"]["markers_used"] == ["A"]


def test_spatialdata_grids_match():
    """
    Check that matching grid descriptors are accepted and a different spatial
    shape is rejected.
    """
    from spatialproteomics.tl.virtues_backends import _virtues_spatialdata_grids_match

    grid = {"shape_yx": [16, 24], "axes": ["x", "y"], "transformations": {"global": np.eye(3)}}
    assert _virtues_spatialdata_grids_match(grid, grid)
    assert not _virtues_spatialdata_grids_match(grid, {**grid, "shape_yx": [8, 12]})
