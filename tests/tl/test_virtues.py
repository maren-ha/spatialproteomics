import numpy as np
import pandas as pd
import pytest
import xarray as xr

import spatialproteomics  # noqa: F401 (register xarray accessors)
from spatialproteomics.constants import Dims, Layers
from spatialproteomics.tl import virtues_backends as vt
from spatialproteomics.tl import virtues_utils as vu


def _image_dataset():
    image = np.arange(3 * 4 * 4, dtype=np.float32).reshape(3, 4, 4)
    image[0, 0, 0] = -5
    return xr.Dataset(
        {
            Layers.IMAGE: xr.DataArray(
                image,
                coords=[["A", "B", "C"], np.arange(4), np.arange(4)],
                dims=[Dims.CHANNELS, Dims.Y, Dims.X]
            )
        }
    )


def _mapping(markers=("A", "B", "C"), proteins=("P1", "P2", "P3")):
    return pd.DataFrame({"marker_name": markers, "protein_id": proteins})


def _segmented_dataset():
    return _image_dataset().pp.add_segmentation(
        np.array(
            [
                [1, 1, 2, 2],
                [1, 1, 2, 2],
                [3, 3, 0, 0],
                [3, 3, 0, 0],
            ],
            dtype=np.int32,
        )
    )


def _patch_dataset():
    ds = _image_dataset().reindex(y=np.arange(16), x=np.arange(16), fill_value=0).pp.add_segmentation(
        np.repeat(np.repeat(np.array(
            [
                [1, 1, 2, 2],
                [1, 1, 2, 2],
                [1, 1, 2, 2],
                [1, 1, 2, 2],
            ],
            dtype=np.int32,
        ), 4, axis=0), 4, axis=1)
    )
    patch_embeddings = xr.DataArray(
        np.array([[[[1.0], [3.0]], [[5.0], [7.0]]]], dtype=np.float16),
        dims=[
            vt.VIRTUES_CROPS_DIM,
            vt.TOKEN_Y_DIM,
            vt.TOKEN_X_DIM,
            vt.VIRTUES_EMBEDDING_DIM,
        ],
        coords={
            vt.VIRTUES_CROPS_DIM: [0],
            vt.TOKEN_Y_DIM: [0, 1],
            vt.TOKEN_X_DIM: [0, 1],
            vt.VIRTUES_EMBEDDING_DIM: [0],
        },
        attrs={
            "tile_size_px": 16,
            "crop_stride_px": 16,
            "crop_overlap_px": 0,
            "token_patch_size_px": 8,
            "token_stride_px": 8,
            "source": "segment_tissue",
        },
        name="_virtues_patch_embeddings",
    )
    patch_coords = xr.DataArray(
        np.array([[0, 0]], dtype=np.int32),
        dims=[vt.VIRTUES_CROPS_DIM, vt.YX_DIM],
        coords={vt.VIRTUES_CROPS_DIM: [0], vt.YX_DIM: ["y", "x"]},
        name="_virtues_crop_coords",
    )
    return xr.merge([ds, patch_embeddings, patch_coords])


def test_validate_and_normalize_protein_mapping():
    """
    Check that protein_mapping is normalized to the internal column names,
    subset to markers present in the image, and rejected when required
    information is missing or ambiguous.
    """
    ds = _image_dataset()
    mapping = pd.DataFrame({"marker": [" B ", "D", "A"], "uniprot": [" P2 ", "P4", "P1"]})

    resolved = vu.validate_and_normalize_protein_mapping(ds.coords[Dims.CHANNELS].values.astype(str).tolist(), mapping, "marker", "uniprot", "virtues-sp32")

    assert resolved["marker_name"].tolist() == ["B", "A"]
    assert resolved["protein_id"].tolist() == ["P2", "P1"]
    assert resolved["channel_index"].tolist() == [1, 0]
    assert resolved["marker_embedding_index"].tolist() == [0, 1]

    with pytest.raises(ValueError, match="protein_mapping must be supplied"):
        vu.validate_and_normalize_protein_mapping(ds.coords[Dims.CHANNELS].values.astype(str).tolist(), None, "marker_name", "protein_id", "virtues-sp32")

    with pytest.raises(ValueError, match="Protein IDs must be non-empty"):
        vu.validate_and_normalize_protein_mapping(
            ds.coords[Dims.CHANNELS].values.astype(str).tolist(), _mapping(("A",), (" ",)), "marker_name", "protein_id", "virtues-sp32"
        )

    with pytest.raises(ValueError, match="Marker names must be unique"):
        vu.validate_and_normalize_protein_mapping(
            ds.coords[Dims.CHANNELS].values.astype(str).tolist(), _mapping(("A", "A"), ("P1", "P2")), "marker_name", "protein_id", "virtues-sp32"
        )

    with pytest.raises(ValueError, match="No protein_mapping markers are present"):
        vu.validate_and_normalize_protein_mapping(
            ds.coords[Dims.CHANNELS].values.astype(str).tolist(), _mapping(("D",), ("P4",)), "marker_name", "protein_id", "virtues-sp32"
        )


def test_preprocess_for_virtues():
    """
    Check that preprocessing follows the VirTues order:
    select mapped markers, clip negative values and values above the channel quantile, apply log1p,
    align dataset-level mean/std by marker name, and validate common
    invalid inputs.
    """
    ds = _image_dataset()
    mapping = vu.validate_and_normalize_protein_mapping(
        ds.coords[Dims.CHANNELS].values.astype(str).tolist(), _mapping(("B", "A"), ("P2", "P1")), "marker_name", "protein_id", "virtues-sp32"
    )
    mean = pd.Series({"A": 10.0, "B": 20.0})
    std = pd.Series({"B": 5.0, "A": 2.0})

    selected_image = ds[Layers.IMAGE].sel(channels=mapping["marker_name"].tolist()).values
    image, attrs = vu.preprocess_for_virtues(
        selected_image,
        mapping,
        quantile=0.8,
        mean=mean,
        std=std,
        gaussian_blur=False,
    )

    # The 0.8 quantiles of these 16-pixel channels are 28 for B and 12 for A.
    expected_b = (np.log1p(np.clip(ds[Layers.IMAGE].sel(channels="B").values, 0, 28)) - 20.0) / 5.0
    expected_a = (np.log1p(np.clip(ds[Layers.IMAGE].sel(channels="A").values, 0, 12)) - 10.0) / 2.0
    np.testing.assert_allclose(image[0], expected_b.astype(np.float32))
    np.testing.assert_allclose(image[1], expected_a.astype(np.float32))
    assert attrs["mean_std_level"] == "dataset"
    assert attrs["markers_used"] == ["B", "A"]

    with pytest.raises(ValueError, match="mean and std must either both be supplied"):
        vu.preprocess_for_virtues(selected_image, mapping, mean=mean, std=None)

    with pytest.raises(TypeError, match="mean and std must be pandas Series"):
        vu.preprocess_for_virtues(selected_image, mapping, mean=pd.DataFrame(), std=pd.DataFrame())

    # check that transposed image with wrong dims raises error
    bad_dims = ds.copy()
    bad_dims[Layers.IMAGE] = bad_dims[Layers.IMAGE].transpose(Dims.Y, Dims.X, Dims.CHANNELS)
    with pytest.raises(ValueError, match="must have dimensions"):
        bad_dims.tl.virtues(protein_mapping=_mapping(("A",), ("P1",)))

    # check that constant image with zero std raises error when using image-level mean/std fallback
    constant_ds = xr.Dataset(
        {
            Layers.IMAGE: xr.DataArray(
                np.ones((1, 3, 3), dtype=np.float32),
                coords=[["A"], np.arange(3), np.arange(3)],
                dims=[Dims.CHANNELS, Dims.Y, Dims.X],
            )
        }
    )
    constant_mapping = vu.validate_and_normalize_protein_mapping(
        constant_ds.coords[Dims.CHANNELS].values.astype(str).tolist(), _mapping(("A",), ("P1",)), "marker_name", "protein_id", "virtues-sp32"
    )
    with pytest.raises(ValueError, match="standard deviations must be finite and > 0"):
        vu.preprocess_for_virtues(constant_ds[Layers.IMAGE].values, constant_mapping, gaussian_blur=False)


def test_add_marker_embeddings():
    """
    Check that full marker mappings are stored on the native channels
    dimension, while subset mappings are stored on the separate
    virtues_markers dimension.
    """
    ds = _image_dataset()
    mapping = vu.validate_and_normalize_protein_mapping(
        ds.coords[Dims.CHANNELS].values.astype(str).tolist(), _mapping(("B", "A", "C"), ("P2", "P1", "P3")), "marker_name", "protein_id", "virtues-sp32"
    )
    embeddings = np.array([[2, 20], [1, 10], [3, 30]], dtype=np.float32)

    out = vt._add_marker_embeddings_xarray(ds, embeddings, mapping, "_virtues_marker_embeddings")

    # full marker set used in embeddings: store along Dims.CHANNELS
    assert out["_virtues_marker_embeddings"].dims == (Dims.CHANNELS, vt.VIRTUES_MARKER_EMBEDDING_DIM)
    assert vt.VIRTUES_MARKERS_DIM not in out.coords
    np.testing.assert_array_equal(
        out["_virtues_marker_embeddings"].sel(channels=["A", "B", "C"]).values,
        [[1, 10], [2, 20], [3, 30]],
    )
    # check that even if model marker order differs, the attrs preserve the stored
    # marker order corresponding to the channels
    assert out["_virtues_marker_embeddings"].attrs["model_marker_order"] == ["B", "A", "C"]
    assert out["_virtues_marker_embeddings"].attrs["stored_marker_order"] == ["A", "B", "C"]

    # check that using a subset of markers works; this uses vt.VIRTUES_MARKERS_DIM
    subset_mapping = vu.validate_and_normalize_protein_mapping(
        ds.coords[Dims.CHANNELS].values.astype(str).tolist(), _mapping(("C", "A"), ("P3", "P1")), "marker_name", "protein_id", "virtues-sp32"
    )
    out = vt._add_marker_embeddings_xarray(ds, np.ones((2, 3), dtype=np.float32), subset_mapping, "_virtues_marker_embeddings")

    assert out["_virtues_marker_embeddings"].dims == (vt.VIRTUES_MARKERS_DIM, vt.VIRTUES_MARKER_EMBEDDING_DIM)
    assert vt.VIRTUES_MARKERS_DIM in out.coords
    assert out.coords[vt.VIRTUES_MARKERS_DIM].values.tolist() == ["C", "A"]


def test_get_stored_marker_embeddings_reuses_matching_layer(monkeypatch):
    """
    Check that stored marker embeddings are reused when their metadata
    matches the requested protein mapping, without downloading FASTA
    sequences or recomputing embeddings, unless overwrite is requested.
    """
    # reuse matching marker embeddings unless overwrite requests fresh priors
    ds = _image_dataset()
    mapping = vu.validate_and_normalize_protein_mapping(ds.coords[Dims.CHANNELS].values.astype(str).tolist(), _mapping(), "marker_name", "protein_id", "virtues-sp32")
    assert vt._get_stored_virtues_marker_embeddings_xarray(ds, mapping, "_virtues_marker_embeddings") is None
    ds = vt._add_marker_embeddings_xarray(ds, np.ones((3, 2), dtype=np.float32), mapping, "_virtues_marker_embeddings")
    before = ds.copy(deep=True)
    monkeypatch.setattr(vu, "_compute_virtues_marker_embeddings", lambda *a, **k: pytest.fail("should not compute ESM priors"))
    embeddings = vt._get_stored_virtues_marker_embeddings_xarray(ds, mapping, "_virtues_marker_embeddings")
    np.testing.assert_array_equal(embeddings, np.ones((3, 2), dtype=np.float32))
    assert vt._get_stored_virtues_marker_embeddings_xarray(ds, mapping, "_virtues_marker_embeddings", overwrite=True) is None
    assert ds.identical(before)
    mismatched = mapping.copy()
    mismatched.loc[mismatched.index[0], "protein_id"] = "P9"
    with pytest.raises(ValueError, match="metadata does not match"):
        vt._get_stored_virtues_marker_embeddings_xarray(ds, mismatched, "_virtues_marker_embeddings")
    assert vt._get_stored_virtues_marker_embeddings_xarray(ds, mismatched, "_virtues_marker_embeddings", overwrite=True) is None


def test_add_patch_embeddings():
    """
    Check that patch embeddings and their paired crop coordinates are stored
    with the expected dtype and coordinate metadata, and that existing output
    keys are not overwritten by default.
    """
    ds = _image_dataset()
    patch_embeddings = np.ones((1, 2, 2, 3), dtype=np.float32)
    patch_coords = np.array([[0, 0]], dtype=np.int32)

    out = vt._add_patch_embeddings_xarray(
        ds,
        patch_embeddings,
        patch_coords,
        "_virtues_patch_embeddings",
        "_virtues_crop_coords",
        attrs={"model_name": "virtues-sp32", "source": "segment_tissue", "tile_size_px": 16},
    )

    assert out["_virtues_patch_embeddings"].dtype == np.float16
    assert out["_virtues_crop_coords"].attrs["coordinate_convention"] == "top-left pixel (y, x)"
    assert out["_virtues_crop_coords"].attrs["paired_embedding_key"] == "_virtues_patch_embeddings"

    with pytest.raises(ValueError, match="already exists"):
        vt._add_patch_embeddings_xarray(
            out,
            patch_embeddings,
            patch_coords,
            "_virtues_patch_embeddings",
            "_virtues_crop_coords",
            attrs={"source": "segment_tissue"},
        )

    with pytest.raises(ValueError, match="finite"):
        vt._add_patch_embeddings_xarray(ds, patch_embeddings, np.array([[np.nan, 0]]), "_emb", "_coords", attrs={})


def test_add_virtues_segmentation_outputs():
    """
    Check that VirTues segmentation outputs are added under their own keys,
    without overwriting the canonical spatialproteomics segmentation layer.
    """
    ds = _image_dataset().pp.add_segmentation(np.ones((4, 4), dtype=np.int32))
    segmentation = np.full((4, 4), 2, dtype=np.int32)
    cell_type_prediction = np.full((4, 4), 1, dtype=np.int16)

    out = vt._add_virtues_segmentation_outputs_xarray(
        ds,
        segmentation,
        cell_type_prediction,
        segmentation_key_added="_virtues_segmentation",
        cell_type_prediction_key_added="_virtues_cell_type_prediction",
        attrs={"model_name": "virtues-sp32", "source": "segment_tissue"},
    )

    assert out[Layers.SEGMENTATION].identical(ds[Layers.SEGMENTATION])
    np.testing.assert_array_equal(out["_virtues_segmentation"].values, segmentation)
    np.testing.assert_array_equal(out["_virtues_cell_type_prediction"].values, cell_type_prediction)
    assert out["_virtues_segmentation"].dtype == np.int32
    assert out["_virtues_cell_type_prediction"].dtype == np.int16
    assert out["_virtues_cell_type_prediction"].attrs["cell_type_mapping"] == vt.VIRTUES_CELL_TYPE_MAPPING


def test_project_virtues_cell_types_to_existing_segmentation():
    """
    Check that pixel-level VirTues cell type predictions are projected onto the
    existing spatialproteomics cells by majority vote and stored as a label
    annotation layer.
    """
    cell_type_prediction = np.array(
        [
            [0, 1, 2, 3],
            [1, 1, 3, 2],
            [0, 0, 0, 0],
            [4, 4, 0, 0],
        ],
        dtype=np.int16,
    )

    ds = _segmented_dataset().pp.add_layer(cell_type_prediction, key_added="_virtues_cell_type_prediction")
    out = ds.tl.project_virtues_cell_types_to_existing_segmentation()

    labels = out[Layers.LA_LAYERS].sel(la_features="_virtues_cell_type").values.tolist()
    assert labels == ["B cell", "CD4 T cell", "None"]
    extended = out.tl.project_virtues_cell_types_to_existing_segmentation(cell_type_label_key_added="comparison")
    assert extended[Layers.LA_LAYERS].sel(la_features="_virtues_cell_type").identical(out[Layers.LA_LAYERS].sel(la_features="_virtues_cell_type"))
    with pytest.raises(ValueError, match="already exists"):
        out.tl.project_virtues_cell_types_to_existing_segmentation()
    replaced = extended.pp.add_layer(np.zeros_like(cell_type_prediction), key_added="_other_predictions").tl.project_virtues_cell_types_to_existing_segmentation(cell_type_prediction_key="_other_predictions", overwrite=True)
    assert replaced[Layers.LA_LAYERS].sel(la_features="comparison").values.tolist() == labels
    assert replaced[Layers.LA_LAYERS].sel(la_features="_virtues_cell_type").values.tolist() == ["None"] * 3
    with pytest.raises(KeyError, match="_virtues_cell_type_prediction"):
        ds.drop_vars("_virtues_cell_type_prediction").tl.project_virtues_cell_types_to_existing_segmentation()
    bad = ds.copy()
    bad["_virtues_cell_type_prediction"] = bad["_virtues_cell_type_prediction"].transpose(Dims.X, Dims.Y)
    with pytest.raises(ValueError, match="dimensions"):
        bad.tl.project_virtues_cell_types_to_existing_segmentation()


def test_virtues_aggregate_patch_embeddings():
    """
    Check that patch token embeddings are aggregated into cell embeddings
    using pixel overlap between token windows and the segmentation mask.
    Segmentation and patch embeddings are contrived to produce a simple, known result.
    Specifically: based on the segmentation, cell 1 receives token values 1.0 and 5.0,
    and cell 2 receives token values 3.0 and 7.0, so the expected means are
    cell 1: (1 + 5) / 2 = 3.0; cell 2: (3 + 7) / 2 = 5.0.
    """
    out = _patch_dataset().tl.virtues_aggregate_patch_embeddings()

    np.testing.assert_allclose(out["_virtues_cell_embeddings"].sel(cells=[1, 2]).values[:, 0], [3.0, 5.0])
    assert out["_virtues_cell_embeddings"].attrs["source"] == "aggregate:segment_tissue"
    minimal = _patch_dataset()
    for attr in ["crop_stride_px", "crop_overlap_px", "source"]:
        minimal["_virtues_patch_embeddings"].attrs.pop(attr)
    out = minimal.tl.virtues_aggregate_patch_embeddings()
    np.testing.assert_allclose(out["_virtues_cell_embeddings"].sel(cells=[1, 2]).values[:, 0], [3.0, 5.0])
    assert out["_virtues_cell_embeddings"].attrs["source"] == "aggregate:unknown"
    bad = _patch_dataset()
    bad["_virtues_patch_embeddings"].attrs["token_stride_px"] = 4
    with pytest.raises(ValueError, match="fixed 8-pixel"):
        bad.tl.virtues_aggregate_patch_embeddings()
    bad = _patch_dataset()
    bad["_virtues_crop_coords"].attrs["paired_embedding_key"] = "_other"
    with pytest.raises(ValueError, match="different embedding key"):
        bad.tl.virtues_aggregate_patch_embeddings()


def test_virtues_requires_cuda():
    """
    Check that the public VirTues method rejects CPU model execution.
    """
    with pytest.raises(ValueError, match="Only device='cuda'"):
        _image_dataset().tl.virtues(protein_mapping=_mapping(), device="cpu")


def test_virtues_embed_cells_requires_segmentation_before_optional_imports():
    """
    Check that the embed_cells mode validates the required segmentation layer
    before optional VirTues/Torch imports would be needed.
    """
    with pytest.raises(ValueError, match="requires an existing segmentation layer"):
        _image_dataset().tl.virtues(mode="embed_cells", protein_mapping=_mapping(), device="cuda")


def test_add_marker_embeddings_non_default_index():
    """
    Check that marker embeddings and metadata stay aligned when the protein
    mapping has a non-default index.
    """
    ds = _image_dataset()
    mapping = _mapping(("B", "A", "C"), ("P2", "P1", "P3"))
    mapping.index = [10, 20, 30]
    mapping = vu.validate_and_normalize_protein_mapping(ds.coords[Dims.CHANNELS].values.astype(str).tolist(), mapping, "marker_name", "protein_id", "virtues-sp32")
    out = vt._add_marker_embeddings_xarray(ds, np.array([[20.0], [10.0], [30.0]]), mapping, "_priors")

    np.testing.assert_array_equal(out["_priors"].values[:, 0], [10.0, 20.0, 30.0])
    assert out["_priors_metadata"].sel(virtues_marker_metadata="marker_name").values.tolist() == ["A", "B", "C"]


def test_segmentation_destination_rules():
    """
    Check that only canonical segmentation establishes cells, an existing
    canonical mask cannot be replaced, and alternative masks preserve observations.
    """
    ds = _image_dataset()
    segmentation = np.full((4, 4), 7, dtype=np.int32)
    out = vt._add_virtues_segmentation_outputs_xarray(ds, segmentation, None, Layers.SEGMENTATION, None, {})
    assert out.cells.values.tolist() == [7] and Layers.OBS in out
    assert Layers.LA_LAYERS not in out and "_virtues_cell_type_prediction" not in out
    with pytest.raises(ValueError, match="already exists"):
        vt._add_virtues_segmentation_outputs_xarray(out, segmentation, None, Layers.SEGMENTATION, None, {}, overwrite=True)
    with pytest.raises(ValueError, match="already exists"):
        out.tl.virtues(protein_mapping=_mapping(), overwrite=True)

    custom = vt._add_virtues_segmentation_outputs_xarray(ds, segmentation, None, "_alternative", None, {})
    assert Dims.CELLS not in custom.coords
    replaced = vt._add_virtues_segmentation_outputs_xarray(custom, segmentation + 1, None, "_alternative", None, {}, overwrite=True)
    np.testing.assert_array_equal(replaced["_alternative"], segmentation + 1)
    alternative = vt._add_virtues_segmentation_outputs_xarray(out, segmentation + 1, None, "_alternative", None, {})
    assert alternative[Layers.OBS].identical(out[Layers.OBS])
    with pytest.raises(ValueError, match="distinct noncanonical"):
        vt._add_virtues_segmentation_outputs_xarray(ds, segmentation, segmentation, "_alternative", Layers.SEGMENTATION, {})


def test_virtues_selects_before_loading_and_stores_outputs(monkeypatch):
    """
    Check that mapped channels are selected before image values are loaded,
    outputs are stored, and cell type labels are not added automatically.
    """
    ds = _image_dataset()
    original_values = xr.DataArray.values

    def values(array):
        if array.name == Layers.IMAGE:
            names = array.coords[Dims.CHANNELS].values.tolist()
            assert names == ["C", "A"], "Image was materialized before selecting mapped channels"
        return original_values.fget(array)

    def compute(image, mapping, **kwargs):
        assert kwargs["return_cell_type_prediction"]
        assert image.shape == (2, 4, 4) and mapping["marker_name"].tolist() == ["C", "A"]
        return {"new_marker_embeddings": np.ones((2, 3)), "outputs": {
            "segmentation": np.full((4, 4), 7), "cell_type_prediction": np.ones((4, 4)),
            "segmentation_metadata": {"source": "test", "model_name": "virtues-sp32"},
            "patch_embeddings": None, "crop_coords_yx": None, "patch_metadata": None,
        }}

    monkeypatch.setattr(vu, "_virtues", compute)
    with monkeypatch.context() as patch:
        patch.setattr(xr.DataArray, "values", property(values))
        out = ds.tl.virtues(protein_mapping=_mapping(("C", "A"), ("P3", "P1")), cell_type_prediction_key_added="_types")
    assert out[Layers.SEGMENTATION].attrs["image_key"] == Layers.IMAGE
    assert "_types" in out and "_virtues_marker_embeddings" in out and Layers.LA_LAYERS not in out
    assert Layers.SEGMENTATION not in ds


def test_embedding_wrapper_reuses_priors_and_aligns_cells(monkeypatch):
    """
    Check that cached priors are reused and embeddings are aligned to canonical
    cell IDs, with NaN for cells without returned embeddings.
    """
    ds = _segmented_dataset()
    mapping = vu.validate_and_normalize_protein_mapping(["A", "B", "C"], _mapping(), "marker_name", "protein_id", "virtues-sp32")
    ds = vt._add_marker_embeddings_xarray(ds, np.ones((3, 2)), mapping, "_virtues_marker_embeddings")

    def compute(image, mapping, **kwargs):
        np.testing.assert_array_equal(kwargs["segmentation"], ds[Layers.SEGMENTATION].values)
        np.testing.assert_array_equal(kwargs["marker_embeddings"], np.ones((3, 2)))
        return {"new_marker_embeddings": None, "outputs": {
            "cell_ids": np.array([3, 1]), "cell_embeddings": np.array([[30.0, 300.0], [10.0, 100.0]]),
            "cell_embedding_metadata": {"source": "test"}, "patch_metadata": None,
        }}

    monkeypatch.setattr(vu, "_virtues", compute)
    out = ds.tl.virtues(mode="embed_cells", protein_mapping=_mapping())
    np.testing.assert_allclose(out["_virtues_cell_embeddings"].values, [[10, 100], [np.nan, np.nan], [30, 300]], equal_nan=True)
    assert out["_virtues_cell_embeddings"].attrs["segmentation_key_used"] == Layers.SEGMENTATION
    assert out[Layers.SEGMENTATION].identical(ds[Layers.SEGMENTATION])
    assert out["_virtues_marker_embeddings"].identical(ds["_virtues_marker_embeddings"])
    with pytest.raises(ValueError, match="Canonical cell IDs"):
        out.isel(cells=[0, 1]).tl.virtues(mode="embed_cells", protein_mapping=_mapping(), cell_embedding_key_added="_check")
