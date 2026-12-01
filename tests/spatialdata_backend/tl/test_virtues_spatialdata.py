import numpy as np
import pandas as pd
import pytest

sd = pytest.importorskip("spatialdata")
from anndata import AnnData  # noqa: E402
from spatialdata.models import Image2DModel, Labels2DModel, TableModel  # noqa: E402
from spatialdata.transformations import Translation, get_transformation  # noqa: E402

import spatialproteomics as sp  # noqa: E402
from spatialproteomics.tl import virtues_backends as vb  # noqa: E402
from spatialproteomics.tl import virtues_utils as vu  # noqa: E402


@pytest.fixture
def sdata():
    transforms = {"global": Translation([100, 200], axes=("x", "y"))}
    image = Image2DModel.parse(
        np.ones((3, 16, 24), dtype=np.float32), dims=("c", "y", "x"),
        c_coords=["A", "B", "C"], transformations=transforms
    )
    labels = np.zeros((16, 24), dtype=np.int32)
    labels[:, :10], labels[:, 10:] = 5, 17
    return sd.SpatialData(
        images={"image": image},
        labels={"segmentation": Labels2DModel.parse(labels, dims=("y", "x"), transformations=transforms)}
    )


@pytest.fixture
def mapping():
    return vu.validate_and_normalize_protein_mapping(
        ["A", "B", "C"],
        pd.DataFrame({"marker_name": ["C", "A"], "protein_id": ["P1", "P1"]}),
        "marker_name",
        "protein_id",
        "virtues-sp32"
    )


@pytest.fixture
def patches(sdata):
    values = np.arange(24).reshape(3, 2, 2, 2)
    origins = np.array([[0, 0], [0, 4], [0, 8]])
    attrs = {
        "tile_size_px": 16, "token_patch_size_px": 8, "token_stride_px": 8,
        "source_grid": vb._get_virtues_spatialdata_grid(sdata.images["image"])
    }
    return values, origins, attrs


@pytest.fixture
def cell_table(sdata):
    sdata.labels["other"] = sdata.labels["segmentation"].copy(deep=True)
    obs = pd.DataFrame(
        {
            "instance": [5, 17, 5],
            "area": pd.Categorical(["other", "segmentation", "segmentation"]),
            "annotation": pd.Categorical(["keep", "old", "old"])
        },
        index=["r0", "r1", "r2"]
    )
    return TableModel.parse(
        AnnData(obs=obs), region=["other", "segmentation"], region_key="area", instance_key="instance"
    )


def test_marker_priors(sdata, mapping):
    """
    Check that reordered priors are reused in mapping order, overwrite requests
    new priors, and incompatible model metadata is rejected.
    """
    values = np.arange(6).reshape(2, 3)
    vb._add_marker_embeddings_spatialdata(sdata, values, mapping, "priors")
    sdata.tables["priors"] = sdata.tables["priors"][[1, 0]].copy()
    np.testing.assert_array_equal(
        vb._get_stored_virtues_marker_embeddings_spatialdata(sdata, mapping, "priors"), values
    )
    assert vb._get_stored_virtues_marker_embeddings_spatialdata(sdata, mapping, "priors", overwrite=True) is None
    other = mapping.copy()
    other.attrs["model_name"] = "different"
    with pytest.raises(ValueError, match="metadata"):
        vb._get_stored_virtues_marker_embeddings_spatialdata(sdata, other, "priors")


def test_cell_embedding_outputs(sdata, cell_table):
    """
    Check that embeddings align by region and cell ID, missing cells are set to NaN,
    and that other regions and row order are preserved when overwriting.
    """
    sdata.tables["table"] = cell_table
    cell_table.obsm["embedding"] = np.array([[9, 8], [1, 2], [3, 4]], dtype=np.float32)
    vb._add_virtues_embedding_outputs_spatialdata(
        sdata, np.array([5]), np.array([[5, 6]]), "embedding", {}, overwrite=True
    )
    np.testing.assert_array_equal(cell_table.obsm["embedding"], [[9, 8], [np.nan, np.nan], [5, 6]])
    assert cell_table.obs.index.tolist() == ["r0", "r1", "r2"]
    with pytest.raises(ValueError, match="already exists"):
        vb._add_virtues_embedding_outputs_spatialdata(sdata, np.array([5]), np.array([[5, 6]]), "embedding", {})


@pytest.mark.parametrize("mode", ["segment", "embed_cells"])
def test_virtues_workflow(sdata, mapping, monkeypatch, mode):
    """
    Check that both modes store requested outputs in a copy, leaving the input
    tables unchanged, and that cell fields may share the source image name.
    """
    labels = sdata.labels["segmentation"].values
    if mode == "segment":
        del sdata.labels["segmentation"]

    def run(image, normalized, **kwargs):
        assert image.shape == (2, 16, 24) and normalized.marker_name.tolist() == ["C", "A"]
        outputs = {
            "patch_embeddings": np.ones((1, 2, 2, 3)),
            "crop_coords_yx": np.array([[0, 0]]),
            "patch_metadata": {"tile_size_px": 16, "token_patch_size_px": 8, "token_stride_px": 8}
        }
        if mode == "segment":
            outputs.update(segmentation=labels, cell_type_prediction=np.ones_like(labels), segmentation_metadata={})
        else:
            outputs.update(
                cell_ids=np.array([17, 5]), cell_embeddings=np.array([[3, 4], [1, 2]]), cell_embedding_metadata={}
            )
        return {"outputs": outputs, "new_marker_embeddings": np.ones((2, 3))}

    monkeypatch.setattr(vu, "_virtues", run)
    result = sp.tl.virtues(
        sdata, mode=mode, protein_mapping=mapping,
        store_patch_embeddings=True,
        cell_type_prediction_key_added="prediction",
        cell_embedding_key_added="image",
        copy=True
    )
    assert not sdata.tables
    assert {"_virtues_marker_embeddings", "_virtues_patch_embeddings"} <= result.tables.keys()
    assert ("table" in result.tables) == (mode == "embed_cells")
    if mode == "segment":
        assert "prediction" in result.images and "segmentation" not in sdata.labels
    else:
        np.testing.assert_array_equal(result.tables["table"].obsm["image"], [[1, 2], [3, 4]])


def test_virtues_selects_channels_before_loading(sdata, mapping, monkeypatch):
    """
    Check that unused lazy channels are not loaded, selected channels keep
    mapping order, and no output table is created when inference fails.
    """
    import dask.array as da
    from dask import delayed

    def unused():
        raise AssertionError("unused channel materialized")

    values = da.concatenate([
        da.ones((1, 16, 24)),
        da.from_delayed(delayed(unused)(), shape=(1, 16, 24), dtype=float),
        da.full((1, 16, 24), 3)
    ], axis=0)
    sdata.images["image"].data = values

    def run(image, normalized, **kwargs):
        np.testing.assert_array_equal(image[:, 0, 0], [3, 1])
        raise RuntimeError("inference failed")

    monkeypatch.setattr(vu, "_virtues", run)
    with pytest.raises(RuntimeError, match="inference failed"):
        sp.tl.virtues(sdata, mode="embed_cells", protein_mapping=mapping)
    assert not sdata.tables


def test_existing_segmentation(sdata, mapping):
    """
    Check that an existing segmentation destination raises an error even when
    overwrite=True, before model execution.
    """
    with pytest.raises(ValueError, match="already exists"):
        sp.tl.virtues(sdata, protein_mapping=mapping, overwrite=True)


def test_aggregate_patch_embeddings(sdata, patches):
    """
    Check that complete crops can be filtered and reordered before aggregation,
    with results matching the shared computation, and that incomplete crops
    cause an error.
    """
    values, origins, attrs = patches
    vb._add_patch_embeddings_spatialdata(sdata, values, origins, "tokens", attrs=attrs)
    sdata.tables["tokens"] = sdata.tables["tokens"][[11, 10, 9, 8, 3, 2, 1, 0]].copy()
    result = sp.tl.virtues_aggregate_patch_embeddings(sdata, patch_embedding_key="tokens", copy=True)
    expected = vu._virtues_aggregate_patch_embeddings(
        values[[0, 2]], origins[[0, 2]], sdata.labels["segmentation"].values, np.array([5, 17]), 16
    )
    np.testing.assert_allclose(result.tables["table"].obsm["_virtues_cell_embeddings"], expected)
    assert "table" not in sdata.tables
    sdata.tables["tokens"] = sdata.tables["tokens"][:-1].copy()
    with pytest.raises(ValueError, match="complete"):
        sp.tl.virtues_aggregate_patch_embeddings(sdata, patch_embedding_key="tokens")


def test_project_cell_types(sdata, cell_table):
    """
    Check that majority-vote labels are stored for the selected region, including
    class 0 and ties, while other regions are unchanged, and that trying to write
    cell type labels into the 'instance' column, that links table rows to segmentation cells,
    raises an error.
    """
    prediction = np.ones((16, 24), dtype=np.int16)
    prediction[:8, :10], prediction[:, 10:] = 0, 2
    sdata.images["prediction"] = Image2DModel.parse(
        prediction[None], dims=("c", "y", "x"),
        transformations=get_transformation(sdata.images["image"], get_all=True)
    )
    sdata.tables["table"] = cell_table
    assert sp.tl.project_virtues_cell_types_to_existing_segmentation(
        sdata, cell_type_prediction_key="prediction", cell_type_label_key_added="annotation", overwrite=True
    ) is None
    assert cell_table.obs.annotation.tolist() == ["keep", "CD4 T cell", "None"]
    with pytest.raises(ValueError, match="linkage"):
        sp.tl.project_virtues_cell_types_to_existing_segmentation(
            sdata, cell_type_prediction_key="prediction", cell_type_label_key_added="instance", overwrite=True
        )


def test_grid_mismatch(sdata, mapping, monkeypatch):
    """
    Check that a one-pixel shift at large coordinate offsets is rejected
    before inference, even when image and segmentation shapes match.
    """
    from spatialdata.transformations import set_transformation

    set_transformation(sdata.images["image"], Translation([1e6, 1e6], axes=("x", "y")))
    set_transformation(sdata.labels["segmentation"], Translation([1e6 + 1, 1e6], axes=("x", "y")))
    monkeypatch.setattr(vu, "_virtues", lambda *a, **k: pytest.fail("grid mismatch must fail before inference"))
    with pytest.raises(ValueError, match="pixel grid"):
        sp.tl.virtues(sdata, mode="embed_cells", protein_mapping=mapping)


def test_output_names(sdata, mapping, monkeypatch):
    """
    Check that duplicate output keys are rejected by the wrapper and raster
    writer without leaving partially stored outputs.
    """
    monkeypatch.setattr(vu, "_virtues", lambda *a, **k: pytest.fail("invalid names must fail before inference"))
    with pytest.raises(ValueError):
        sp.tl.virtues(
            sdata, protein_mapping=mapping,
            segmentation_key_added="prediction", cell_type_prediction_key_added="prediction"
        )
    with pytest.raises(ValueError):
        vb._add_virtues_segmentation_outputs_spatialdata(
            sdata, np.ones((16, 24), dtype=np.int32), np.ones((16, 24), dtype=np.int16), "prediction", "prediction", {}
        )
    assert set(sdata.labels) == {"segmentation"} and not sdata.tables and not sdata.attrs
