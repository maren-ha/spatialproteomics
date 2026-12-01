from typing import Optional

import numpy as np
import pandas as pd
import xarray as xr

from ..constants import Dims, Layers, SDFeatures, SDLayers
from .virtues_utils import (
    ESM_MODEL,
    VIRTUES_CELL_TYPE_MAPPING,
)

MARKER_METADATA_DIM = "virtues_marker_metadata"
VIRTUES_MARKERS_DIM = "virtues_markers"
VIRTUES_MARKER_EMBEDDING_DIM = "virtues_marker_embedding"
VIRTUES_CROPS_DIM = "virtues_crops"  # Indexes image crops; patches are indexed by token_y/token_x.
TOKEN_Y_DIM = "token_y"
TOKEN_X_DIM = "token_x"
VIRTUES_EMBEDDING_DIM = "virtues_embedding"
YX_DIM = "yx"


def _check_key_available(obj: xr.Dataset, key: str, overwrite: bool) -> None:
    if key in obj and not overwrite:
        raise ValueError(f"Layer {key} already exists. Use overwrite=True or choose another key.")


def _drop_if_overwrite(obj: xr.Dataset, key: str, overwrite: bool) -> xr.Dataset:
    _check_key_available(obj, key, overwrite)
    if key in obj:
        return obj.drop_vars(key)
    return obj


def _marker_embeddings_from_layer(obj: xr.Dataset, key: str, mapping: pd.DataFrame):
    values = obj[key]
    dim = values.dims[0]
    if dim in {Dims.CHANNELS, VIRTUES_MARKERS_DIM}:
        return values.sel({dim: mapping["marker_name"].tolist()}).values.astype(np.float32)
    raise ValueError(f"Stored marker embeddings {key!r} use unsupported first dimension {values.dims[0]!r}.")


def _get_virtues_canonical_segmentation(obj: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Extract canonical segmentation and ordered IDs, rejecting inconsistent cell populations."""
    if Layers.SEGMENTATION not in obj:
        raise ValueError("VirTues requires an existing segmentation layer '_segmentation'.")
    if Dims.CELLS not in obj.coords or obj.coords[Dims.CELLS].dims != (Dims.CELLS,):
        raise ValueError("VirTues requires a one-dimensional cells coordinate for canonical segmentation.")
    if obj[Layers.SEGMENTATION].dims != (Dims.Y, Dims.X):
        raise ValueError("Canonical segmentation must have dimensions ['y', 'x'].")
    segmentation = obj[Layers.SEGMENTATION].values
    cells = obj.coords[Dims.CELLS].values
    if not np.array_equal(np.sort(cells), np.unique(segmentation[segmentation > 0])):
        raise ValueError("Canonical cell IDs must match the unique positive IDs in '_segmentation'.")
    return segmentation, cells


def _validate_virtues_arguments_xarray(
    obj: xr.Dataset,
    mode: str,
    image_key: str,
    store_patch_embeddings: bool,
    segmentation_key_added: str,
    cell_type_prediction_key_added: Optional[str],
    cell_embedding_key_added: str,
    marker_embedding_key_added: str,
    patch_embedding_key_added: str,
    crop_coord_key_added: str,
    overwrite: bool,
) -> None:
    """Validate VirTues mode and output destinations before computation."""
    if mode not in {"segment", "embed_cells"}:
        raise ValueError("mode must be either 'segment' or 'embed_cells'.")
    expected_dims = (Dims.CHANNELS, Dims.Y, Dims.X)
    if obj[image_key].dims != expected_dims:
        raise ValueError(
            f"Image layer {image_key!r} must have dimensions {list(expected_dims)}; found {list(obj[image_key].dims)}."
        )
    if mode == "segment":
        if segmentation_key_added == Layers.SEGMENTATION and Layers.SEGMENTATION in obj:
            raise ValueError(
                "Canonical segmentation '_segmentation' already exists. Choose a custom segmentation_key_added; overwrite=True cannot replace canonical cells."
            )
        output_keys = [segmentation_key_added]
        if cell_type_prediction_key_added is not None:
            output_keys.append(cell_type_prediction_key_added)
    else:
        output_keys = [cell_embedding_key_added]
    if store_patch_embeddings:
        output_keys.extend([patch_embedding_key_added, crop_coord_key_added])
    prior_keys = [marker_embedding_key_added, f"{marker_embedding_key_added}_metadata"]
    active_keys = output_keys + prior_keys
    if len(active_keys) != len(set(active_keys)):
        raise ValueError("Requested output keys must be distinct.")
    if image_key in active_keys:
        raise ValueError("Output keys cannot replace the source image.")
    if Layers.SEGMENTATION in active_keys and not (mode == "segment" and segmentation_key_added == Layers.SEGMENTATION):
        raise ValueError("Only the instance-segmentation output may use canonical '_segmentation'.")
    for key in output_keys:
        _check_key_available(obj, key, overwrite)
    if marker_embedding_key_added not in obj:
        _check_key_available(obj, prior_keys[1], overwrite)


def _validate_virtues_arguments_spatialdata(
    obj,
    mode: str,
    image_key: str,
    store_patch_embeddings: bool,
    segmentation_key_added: str,
    cell_type_prediction_key_added: Optional[str],
    cell_embedding_key_added: str,
    marker_embedding_key_added: str,
    patch_embedding_key_added: str,
    overwrite: bool,
    segmentation_key: str = SDLayers.SEGMENTATION,
    table_key: str = SDLayers.TABLE,
) -> None:
    """Validate VirTues mode and output destinations before computation."""
    from spatialdata._core.validation import (
        check_key_is_case_insensitively_unique,
        check_valid_name,
    )

    # check correct mode
    if mode not in {"segment", "embed_cells"}:
        raise ValueError("mode must be either 'segment' or 'embed_cells'.")

    # collect requested top-level output destinations
    destinations = [(marker_embedding_key_added, obj.tables)]
    if mode == "segment":
        if segmentation_key_added in obj:
            raise ValueError(f"Segmentation destination {segmentation_key_added!r} already exists; choose another key.")
        destinations.append((segmentation_key_added, obj.labels))
        if cell_type_prediction_key_added is not None:
            destinations.append((cell_type_prediction_key_added, obj.images))
    else:
        # cell embeddings are fields within the linked table
        check_valid_name(cell_embedding_key_added)
        if table_key in obj.tables and cell_embedding_key_added in obj.tables[table_key].obsm and not overwrite:
            raise ValueError(
                f"Cell embedding {cell_embedding_key_added!r} already exists. Use overwrite=True or choose another key."
            )
    if store_patch_embeddings:
        destinations.append((patch_embedding_key_added, obj.tables))

    if len(destinations) != len({key for key, _ in destinations}):
        raise ValueError("Requested output keys must be distinct.")
    if any(key == image_key for key, _ in destinations):
        raise ValueError("Output keys cannot replace the source image.")

    # collect existing element names and check that they don't conflict with requested output keys
    names = {name.lower() for _, name, _ in obj.gen_elements()}
    if mode == "embed_cells" and table_key not in obj.tables:
        check_valid_name(table_key)
        check_key_is_case_insensitively_unique(table_key, names)
        names.add(table_key.lower())
    for key, collection in destinations:
        check_valid_name(key)
        if mode == "embed_cells" and key in {segmentation_key, table_key}:
            raise ValueError("Output keys cannot replace the segmentation or linked cell table.")
        check_key_is_case_insensitively_unique(key, names - ({key.lower()} if key in collection else set()))
        names.add(key.lower())
        if key in collection:
            if not overwrite and key != marker_embedding_key_added:
                raise ValueError(f"Output {key!r} already exists. Use overwrite=True or choose another key.")
            if collection is obj.tables and "spatialdata_attrs" in collection[key].uns:
                raise ValueError("Standalone outputs cannot replace a linked cell table.")


def _get_virtues_spatialdata_grid(element: xr.DataArray) -> dict:
    """Read a serializable pixel-grid descriptor without materializing raster values."""
    from spatialdata.transformations import get_transformation

    if not isinstance(element, xr.DataArray) or element.dims not in {("y", "x"), ("c", "y", "x")}:
        raise ValueError("VirTues requires a single-resolution raster with dimensions (y, x) or (c, y, x).")
    axes = ("x", "y")
    return {
        "shape_yx": np.asarray([element.sizes["y"], element.sizes["x"]]),
        "axes": list(axes),
        "transformations": {
            name: transform.to_affine_matrix(input_axes=axes, output_axes=axes)
            for name, transform in get_transformation(element, get_all=True).items()
        },
    }


def _virtues_spatialdata_grids_match(grid_a: dict, grid_b: dict) -> bool:
    """Compare pixel-grid descriptors in every directly shared coordinate system."""
    shared = grid_a["transformations"].keys() & grid_b["transformations"].keys()
    return (
        tuple(grid_a["axes"]) == tuple(grid_b["axes"])
        and np.array_equal(grid_a["shape_yx"], grid_b["shape_yx"])
        and bool(shared)
        and all(
            np.allclose(grid_a["transformations"][name], grid_b["transformations"][name], rtol=0, atol=1e-8)
            for name in shared
        )
    )


def _prepare_virtues_spatialdata_cell_table(
    sdata,
    segmentation_key: str,
    table_key: str,
    segmentation_cell_ids: np.ndarray,
):
    """Prepare a linked table and original selected-row positions without attaching or modifying it."""
    from anndata import AnnData
    from spatialdata import join_spatialelement_table
    from spatialdata.models import TableModel, get_table_keys

    from ..sd.utils import _process_adata

    if table_key not in sdata.tables:
        from spatialdata._core.validation import (
            check_key_is_case_insensitively_unique,
            check_valid_name,
        )

        check_valid_name(table_key)
        check_key_is_case_insensitively_unique(table_key, {name.lower() for _, name, _ in sdata.gen_elements()})
        cells = np.unique(segmentation_cell_ids[segmentation_cell_ids > 0])
        obs = pd.DataFrame(
            {SDFeatures.ID: cells, SDFeatures.REGION: pd.Categorical([segmentation_key] * len(cells))},
            index=cells.astype(str),
        )
        table = TableModel.parse(
            AnnData(obs=obs), region=segmentation_key, region_key=SDFeatures.REGION, instance_key=SDFeatures.ID
        )
        return table, np.arange(len(cells)), cells

    table = _process_adata(sdata, table_key=table_key)
    regions, region_key, instance_key = get_table_keys(table)
    regions = [regions] if isinstance(regions, str) else list(regions)
    if segmentation_key not in regions:
        raise ValueError(f"Table {table_key!r} does not annotate segmentation {segmentation_key!r}.")
    rows = np.flatnonzero((table.obs[region_key] == segmentation_key).to_numpy())
    cells = table.obs[instance_key].to_numpy()[rows]
    if pd.Index(cells).has_duplicates:
        raise ValueError("Cell table contains duplicate instance IDs within the selected region.")
    _, matched = join_spatialelement_table(
        sdata=sdata, spatial_element_names=segmentation_key, table_name=table_key, how="left", match_rows="no"
    )
    if matched is None or len(matched) != len(rows):
        raise ValueError("Cell table contains instance IDs absent from the selected segmentation.")
    return table, rows, cells


def _add_marker_embeddings_xarray(
    obj: xr.Dataset,
    embeddings: np.ndarray,
    mapping: pd.DataFrame,
    key_added: str,
    overwrite: bool = False,
) -> xr.Dataset:
    """Store float32 ESM priors and their marker/protein metadata.

    Full panels use image-channel order on ``channels``; subsets use mapping order on
    ``virtues_markers``. The companion ``{key_added}_metadata`` layer records each marker.
    """
    metadata_key = f"{key_added}_metadata"
    obj = _drop_if_overwrite(obj, key_added, overwrite)
    obj = _drop_if_overwrite(obj, metadata_key, overwrite)

    channels = obj.coords[Dims.CHANNELS].values.astype(str).tolist()
    if len(mapping) == len(channels):
        order = pd.Index(mapping["marker_name"]).get_indexer(channels)
        stored_embeddings = embeddings[order]
        stored_mapping = mapping.iloc[order]
        dim_name = Dims.CHANNELS
        dim_values = obj.coords[Dims.CHANNELS].values
    else:
        stored_embeddings = embeddings
        stored_mapping = mapping
        dim_name = VIRTUES_MARKERS_DIM
        dim_values = mapping["marker_name"].to_numpy()

    attrs = {
        "model_name": mapping.attrs.get("model_name", "virtues-sp32"),
        "esm_model": mapping.attrs.get("esm_model", ESM_MODEL),
        "model_marker_order": mapping["marker_name"].tolist(),
        "model_protein_id_order": mapping["protein_id"].tolist(),
        "stored_marker_order": stored_mapping["marker_name"].tolist(),
        "stored_protein_id_order": stored_mapping["protein_id"].tolist(),
    }
    fields = ["marker_name", "protein_id", "channel_index", "marker_embedding_index"]
    outputs = xr.Dataset(
        {
            key_added: ([dim_name, VIRTUES_MARKER_EMBEDDING_DIM], stored_embeddings.astype(np.float32), attrs),
            metadata_key: ([dim_name, MARKER_METADATA_DIM], stored_mapping.loc[:, fields].astype(str).to_numpy()),
        },
        coords={
            dim_name: dim_values,
            VIRTUES_MARKER_EMBEDDING_DIM: np.arange(stored_embeddings.shape[1]),
            MARKER_METADATA_DIM: fields,
        },
    )
    return xr.merge([obj, outputs], join="outer", compat="no_conflicts")


def _add_marker_embeddings_spatialdata(
    obj,
    embeddings: np.ndarray,
    mapping: pd.DataFrame,
    key_added: str,
    overwrite: bool = False,
):
    """Store float32 ESM priors and their marker/protein metadata.

    A standalone table stores one row per marker in mapping order, including repeated
    proteins. Marker metadata lives in .obs; model and stored order live in .uns["virtues"].
    """
    from anndata import AnnData

    if key_added in obj and key_added not in obj.tables:
        raise ValueError(f"Key {key_added!r} belongs to another element type.")
    if key_added in obj.tables and not overwrite:
        raise ValueError(f"Table {key_added!r} already exists. Use overwrite=True or choose another key.")
    if key_added in obj.tables and "spatialdata_attrs" in obj.tables[key_added].uns:
        raise ValueError("ESM priors cannot replace a linked cell table.")
    attrs = {
        "model_name": mapping.attrs.get("model_name", "virtues-sp32"),
        "esm_model": mapping.attrs.get("esm_model", ESM_MODEL),
        "model_marker_order": mapping["marker_name"].tolist(),
        "model_protein_id_order": mapping["protein_id"].tolist(),
        "stored_marker_order": mapping["marker_name"].tolist(),
        "stored_protein_id_order": mapping["protein_id"].tolist(),
    }
    fields = ["marker_name", "protein_id", "channel_index", "marker_embedding_index"]
    obs = mapping.loc[:, fields].copy()
    obs.index = pd.Index(mapping["marker_name"].astype(str))
    table = AnnData(
        X=embeddings.astype(np.float32),
        obs=obs,
        var=pd.DataFrame(index=np.arange(embeddings.shape[1]).astype(str)),
        uns={"virtues": attrs},
    )
    obj.tables[key_added] = table
    return obj


def _get_stored_virtues_marker_embeddings_xarray(
    obj: xr.Dataset,
    mapping: pd.DataFrame,
    marker_embedding_key: str,
    overwrite: bool = False,
) -> Optional[np.ndarray]:
    """Return matching stored priors in mapping order, or None when new priors are needed.

    overwrite=True bypasses stored priors; otherwise incompatible metadata raises.
    Lookup never modifies the object, computes priors, or imports model dependencies.
    """
    if overwrite or marker_embedding_key not in obj:
        return None
    layer = obj[marker_embedding_key]
    attrs = layer.attrs
    metadata_matches = (
        attrs.get("model_marker_order") == mapping["marker_name"].tolist()
        and attrs.get("model_protein_id_order") == mapping["protein_id"].tolist()
        and attrs.get("model_name") == mapping.attrs.get("model_name")
        and attrs.get("esm_model") == mapping.attrs.get("esm_model")
    )
    if metadata_matches:
        return _marker_embeddings_from_layer(obj, marker_embedding_key, mapping)
    raise ValueError(
        f"Marker embedding layer {marker_embedding_key!r} exists but metadata does not match the "
        "requested protein mapping. Use overwrite=True or choose another key."
    )


def _get_stored_virtues_marker_embeddings_spatialdata(
    obj,
    mapping: pd.DataFrame,
    marker_embedding_key: str,
    overwrite: bool = False,
) -> Optional[np.ndarray]:
    """Return matching stored priors in mapping order, or None when new priors are needed.

    overwrite=True bypasses stored priors; otherwise incompatible metadata raises.
    Lookup never modifies the object, computes priors, or imports model dependencies.
    """
    if overwrite or marker_embedding_key not in obj:
        return None
    if marker_embedding_key not in obj.tables:
        raise ValueError(f"Key {marker_embedding_key!r} belongs to another element type.")
    table = obj.tables[marker_embedding_key]
    attrs = table.uns.get("virtues", {})
    metadata_matches = (
        np.asarray(attrs.get("model_marker_order", [])).tolist() == mapping["marker_name"].tolist()
        and np.asarray(attrs.get("model_protein_id_order", [])).tolist() == mapping["protein_id"].tolist()
        and attrs.get("model_name") == mapping.attrs.get("model_name")
        and attrs.get("esm_model") == mapping.attrs.get("esm_model")
    )
    if metadata_matches:
        order = pd.Index(table.obs["marker_name"]).get_indexer(mapping["marker_name"])
        if (
            len(table) == len(mapping)
            and np.all(order >= 0)
            and table.obs["protein_id"].iloc[order].tolist() == mapping["protein_id"].tolist()
        ):
            return np.asarray(table.X[order]).astype(np.float32)
    raise ValueError(
        f"Marker embedding table {marker_embedding_key!r} exists but metadata does not match the "
        "requested protein mapping. Use overwrite=True or choose another key."
    )


def _add_patch_embeddings_xarray(
    obj: xr.Dataset,
    patch_embeddings: np.ndarray,
    crop_coords_yx: np.ndarray,
    patch_embedding_key_added: str,
    crop_coord_key_added: str,
    attrs: dict,
    overwrite: bool = False,
) -> xr.Dataset:
    """Store float16 crop-local tokens and their top-left pixel (y, x) coordinates.

    Tokens retain [crop, token_y, token_x, embedding] dimensions. A separate int32 origin
    layer points back to the embeddings. Overlapping crops are not stitched.
    """
    if patch_embedding_key_added == crop_coord_key_added:
        raise ValueError("Patch embeddings and crop coordinates must use distinct output keys.")
    if patch_embeddings.ndim != 4:
        raise ValueError("patch_embeddings must have shape [crop, token_y, token_x, embedding].")

    if crop_coords_yx.shape != (patch_embeddings.shape[0], 2):
        raise ValueError("crop_coords_yx must have shape [crop, 2] with one top-left coordinate per crop.")
    if (
        not np.isfinite(crop_coords_yx).all()
        or np.any(crop_coords_yx < 0)
        or not np.array_equal(crop_coords_yx, np.rint(crop_coords_yx))
    ):
        raise ValueError("crop_coords_yx must contain finite non-negative integer top-left coordinates.")

    n_crops, token_y, token_x, embedding_dim = patch_embeddings.shape
    coord_values = {
        VIRTUES_CROPS_DIM: np.arange(n_crops),
        TOKEN_Y_DIM: np.arange(token_y),
        TOKEN_X_DIM: np.arange(token_x),
        VIRTUES_EMBEDDING_DIM: np.arange(embedding_dim),
        YX_DIM: np.asarray(["y", "x"]),
    }

    obj = _drop_if_overwrite(obj, patch_embedding_key_added, overwrite)
    obj = _drop_if_overwrite(obj, crop_coord_key_added, overwrite)
    for coord in coord_values:
        if coord in obj.coords and not any(coord in obj[var].dims for var in obj.data_vars):
            obj = obj.drop_vars(coord)

    coord_attrs = {
        "coordinate_convention": "top-left pixel (y, x)",
        "paired_embedding_key": patch_embedding_key_added,
    }
    outputs = xr.Dataset(
        {
            patch_embedding_key_added: (
                [VIRTUES_CROPS_DIM, TOKEN_Y_DIM, TOKEN_X_DIM, VIRTUES_EMBEDDING_DIM],
                patch_embeddings.astype(np.float16),
                attrs,
            ),
            crop_coord_key_added: ([VIRTUES_CROPS_DIM, YX_DIM], crop_coords_yx.astype(np.int32), coord_attrs),
        },
        coords=coord_values,
    )
    return xr.merge([obj, outputs], join="outer", compat="no_conflicts")


def _add_patch_embeddings_spatialdata(
    obj,
    patch_embeddings: np.ndarray,
    crop_coords_yx: np.ndarray,
    patch_embedding_key_added: str,
    attrs: dict,
    overwrite: bool = False,
):
    """Store float16 crop-local tokens and their top-left pixel (y, x) coordinates.

    A standalone table stores one token per row with crop_id/token_y/token_x in .obs.
    Its .uns["virtues"] holds int32 origins and metadata. Overlapping crops are not stitched.
    """
    from anndata import AnnData

    if patch_embeddings.ndim != 4:
        raise ValueError("patch_embeddings must have shape [crop, token_y, token_x, embedding].")
    if crop_coords_yx.shape != (patch_embeddings.shape[0], 2):
        raise ValueError("crop_coords_yx must have shape [crop, 2] with one top-left coordinate per crop.")
    if (
        not np.isfinite(crop_coords_yx).all()
        or np.any(crop_coords_yx < 0)
        or not np.array_equal(crop_coords_yx, np.rint(crop_coords_yx))
    ):
        raise ValueError("crop_coords_yx must contain finite non-negative integer top-left coordinates.")
    if patch_embedding_key_added in obj and patch_embedding_key_added not in obj.tables:
        raise ValueError("Token destination belongs to another element type.")
    if patch_embedding_key_added in obj.tables:
        if not overwrite:
            raise ValueError(
                f"Table {patch_embedding_key_added!r} already exists. Use overwrite=True or choose another key."
            )
        if "spatialdata_attrs" in obj.tables[patch_embedding_key_added].uns:
            raise ValueError("Token embeddings cannot replace a linked cell table.")
    n_crops, token_y, token_x, embedding_dim = patch_embeddings.shape
    crop_id, local_y, local_x = np.indices((n_crops, token_y, token_x)).reshape(3, -1)
    obs = pd.DataFrame(
        {"crop_id": crop_id, "token_y": local_y, "token_x": local_x},
        index=np.arange(len(crop_id)).astype(str),
    )
    metadata = {**attrs, "crop_coords_yx": crop_coords_yx.astype(np.int32)}
    table = AnnData(
        X=patch_embeddings.reshape(-1, embedding_dim).astype(np.float16),
        obs=obs,
        var=pd.DataFrame(index=np.arange(embedding_dim).astype(str)),
        uns={"virtues": metadata},
    )
    obj.tables[patch_embedding_key_added] = table
    return obj


def _add_virtues_segmentation_outputs_xarray(
    obj: xr.Dataset,
    segmentation: np.ndarray,
    cell_type_prediction: Optional[np.ndarray],
    segmentation_key_added: str,
    cell_type_prediction_key_added: Optional[str],
    attrs: dict,
    overwrite: bool = False,
) -> xr.Dataset:
    """Store instance segmentation and optional pixel-wise cell type predictions.

    A new canonical ``_segmentation`` establishes cells and geometric observations;
    an existing canonical layer cannot be replaced. Custom keys store only raster
    alternatives. Predictions retain the class mapping; no cell labels are added.
    """
    if segmentation_key_added == Layers.SEGMENTATION and Layers.SEGMENTATION in obj:
        raise ValueError(
            "Canonical segmentation '_segmentation' already exists. Choose a custom segmentation_key_added; overwrite=True cannot replace canonical cells."
        )
    _check_key_available(obj, segmentation_key_added, overwrite)
    if cell_type_prediction_key_added is not None:
        if cell_type_prediction_key_added in {Layers.SEGMENTATION, segmentation_key_added}:
            raise ValueError("Cell type prediction output must use a distinct noncanonical key.")
        if cell_type_prediction is None or cell_type_prediction.shape != segmentation.shape:
            raise ValueError(
                "cell_type_prediction must be supplied with the same shape as segmentation when a prediction key is requested."
            )
        _check_key_available(obj, cell_type_prediction_key_added, overwrite)

    if segmentation_key_added == Layers.SEGMENTATION:
        obj = obj.pp.add_segmentation(segmentation.astype(np.int32), reindex=False, keep_labels=False)
    else:
        obj = _drop_if_overwrite(obj, segmentation_key_added, overwrite)
        obj = obj.pp.add_layer(segmentation.astype(np.int32), key_added=segmentation_key_added)
    obj[segmentation_key_added].attrs = dict(attrs)
    if cell_type_prediction_key_added is not None:
        obj = _drop_if_overwrite(obj, cell_type_prediction_key_added, overwrite)
        obj = obj.pp.add_layer(cell_type_prediction.astype(np.int16), key_added=cell_type_prediction_key_added)
        obj[cell_type_prediction_key_added].attrs = {**attrs, "cell_type_mapping": VIRTUES_CELL_TYPE_MAPPING}
    return obj


def _add_virtues_segmentation_outputs_spatialdata(
    obj,
    segmentation: np.ndarray,
    cell_type_prediction: Optional[np.ndarray],
    segmentation_key_added: str,
    cell_type_prediction_key_added: Optional[str],
    attrs: dict,
    overwrite: bool = False,
    image_key: str = SDLayers.IMAGE,
    data_key: Optional[str] = None,
):
    """Store instance segmentation and optional pixel-wise cell type predictions.

    Labels and prediction images retain the source grid; existing labels cannot be
    replaced. Metadata and class mappings live in obj.attrs["virtues"]["rasters"].
    No cell table or cell labels are added.
    """
    from spatialdata._core.validation import (
        check_key_is_case_insensitively_unique,
        check_valid_name,
    )
    from spatialdata.models import Image2DModel, Labels2DModel
    from spatialdata.transformations import get_transformation

    from ..sd.utils import _process_image

    image = _process_image(obj, image_key=image_key, data_key=data_key, return_values=False, key_added=None)
    grid = _get_virtues_spatialdata_grid(image)
    if segmentation.shape != tuple(grid["shape_yx"]):
        raise ValueError("VirTues segmentation shape must match image y/x shape.")
    if segmentation_key_added in obj:
        raise ValueError(f"Segmentation destination {segmentation_key_added!r} already exists; choose another key.")
    destinations = [(segmentation_key_added, obj.labels)]
    if cell_type_prediction_key_added is not None:
        if cell_type_prediction_key_added == image_key:
            raise ValueError("Cell type predictions cannot replace the source image.")
        if cell_type_prediction is None or cell_type_prediction.shape != segmentation.shape:
            raise ValueError(
                "cell_type_prediction must be supplied with the same shape as segmentation when a prediction key is requested."
            )
        destinations.append((cell_type_prediction_key_added, obj.images))
    names = {name.lower() for _, name, _ in obj.gen_elements()}
    for key, collection in destinations:
        check_valid_name(key)
        check_key_is_case_insensitively_unique(key, names - ({key.lower()} if key in collection else set()))
        names.add(key.lower())
        if key in collection and not overwrite:
            raise ValueError(f"Output {key!r} already exists. Use overwrite=True or choose another key.")

    transforms = get_transformation(image, get_all=True)
    labels = Labels2DModel.parse(
        segmentation.astype(np.int32),
        dims=("y", "x"),
        transformations=transforms,
    )
    if cell_type_prediction_key_added is not None:
        prediction = Image2DModel.parse(
            cell_type_prediction[None].astype(np.int16),
            dims=("c", "y", "x"),
            c_coords=["cell_type_prediction"],
            transformations=transforms,
        )
    metadata = obj.attrs.setdefault("virtues", {}).setdefault("rasters", {})
    obj.labels[segmentation_key_added] = labels
    metadata[segmentation_key_added] = dict(attrs)
    if cell_type_prediction_key_added is not None:
        obj.images[cell_type_prediction_key_added] = prediction
        metadata[cell_type_prediction_key_added] = {
            **attrs,
            "cell_type_mapping": {str(k): v for k, v in VIRTUES_CELL_TYPE_MAPPING.items()},
        }
    return obj


def _add_virtues_embedding_outputs_xarray(
    obj: xr.Dataset,
    cell_ids: np.ndarray,
    cell_embeddings: np.ndarray,
    key_added: str,
    attrs: dict,
    overwrite: bool = False,
) -> xr.Dataset:
    """Store float32 cell embeddings aligned to the target cell IDs.

    Rows follow canonical ``cells`` IDs. Cells without a returned embedding receive NaN;
    the embedding layer holds the supplied metadata.
    """
    if Dims.CELLS not in obj.coords:
        raise ValueError("Cannot store VirTues cell embeddings without a cells coordinate.")
    obj = _drop_if_overwrite(obj, key_added, overwrite)
    cells = obj.coords[Dims.CELLS].values
    values = np.full((len(cells), cell_embeddings.shape[1]), np.nan, dtype=np.float32)
    positions = pd.Index(cell_ids).get_indexer(cells)
    found = positions >= 0
    values[found] = cell_embeddings[positions[found]]

    da = xr.DataArray(
        values,
        dims=[Dims.CELLS, VIRTUES_EMBEDDING_DIM],
        coords={
            Dims.CELLS: cells,
            VIRTUES_EMBEDDING_DIM: np.arange(cell_embeddings.shape[1]),
        },
        attrs=attrs,
        name=key_added,
    )
    return xr.merge([obj, da], join="outer", compat="no_conflicts")


def _add_virtues_embedding_outputs_spatialdata(
    obj,
    cell_ids: np.ndarray,
    cell_embeddings: np.ndarray,
    key_added: str,
    attrs: dict,
    overwrite: bool = False,
    segmentation_key: str = SDLayers.SEGMENTATION,
    table_key: str = SDLayers.TABLE,
):
    """Store float32 cell embeddings aligned to the target cell IDs.

    Rows match region/instance IDs in the linked table, created if missing. Selected cells
    without embeddings receive NaN; other regions are preserved. Metadata is per field/region.
    """
    from ..sd.utils import _process_segmentation

    segmentation = _process_segmentation(obj, segmentation_key=segmentation_key)
    table, rows, cells = _prepare_virtues_spatialdata_cell_table(
        obj, segmentation_key, table_key, np.unique(segmentation[segmentation > 0])
    )
    if key_added in table.obsm:
        if not overwrite:
            raise ValueError(f"Cell embedding {key_added!r} already exists. Use overwrite=True or choose another key.")
        if table.obsm[key_added].shape[1] != cell_embeddings.shape[1]:
            raise ValueError("Existing cell embedding dimension does not match the returned dimension.")
        values = np.asarray(table.obsm[key_added], dtype=np.float32).copy()
    else:
        values = np.full((table.n_obs, cell_embeddings.shape[1]), np.nan, dtype=np.float32)
    values[rows] = np.nan
    positions = pd.Index(cell_ids).get_indexer(cells)
    found = positions >= 0
    values[rows[found]] = cell_embeddings[positions[found]]
    table.obsm[key_added] = values
    table.uns.setdefault("virtues", {}).setdefault("cell_embeddings", {}).setdefault(key_added, {})[
        segmentation_key
    ] = dict(attrs)
    if table_key not in obj.tables:
        obj.tables[table_key] = table
    return obj
