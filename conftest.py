"""Shared setup for the docstring examples executed via `pytest --doctest-modules`."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
import spatialdata as sd
from pylibCZIrw import czi as pyczi
from spatialdata.models import PointsModel, ShapesModel


def _example_shapes() -> gpd.GeoDataFrame:
    """Create the two annotated cells that docstring examples use as `shapes`."""
    return ShapesModel.parse(
        gpd.GeoDataFrame(
            {"name": ["001", "002"], "well": ["A1", "A2"], "area": [0.5, 1.0], "cell_type": ["T cell", "B cell"]},
            geometry=[shapely.Polygon([[0, 0], [0, 1], [1, 0]]), shapely.box(2, 2, 3, 3)],
        )
    )


def _write_example_czi(path: Path) -> None:
    """Write a CZI image with 2 scenes and 2 channels. Each scene measures 32 x 64 (y, x) pixels."""
    with pyczi.create_czi(str(path)) as czi:
        for scene in range(2):
            for channel in range(2):
                czi.write(
                    np.full((32, 64, 1), fill_value=10 * scene + channel, dtype=np.uint16),
                    plane={"C": channel},
                    location=(100 * scene, 0),
                    scene=scene,
                )
        czi.write_metadata(
            document_name=path.stem, channel_names={0: "DAPI", 1: "GFP"}, scale_x=2e-7, scale_y=2e-7, scale_z=1e-6
        )


def _write_example_precursor_report(path: Path) -> None:
    """Write a DIANN precursor report with 2 samples and 2 proteins. One protein is missing in `sample2`."""
    pd.DataFrame(
        {
            "File.Name": ["sample1", "sample1", "sample2"],
            "Protein.Names": ["P1", "P2", "P1"],
            "Modified.Sequence": ["PEPTIDEK", "SAMPLER", "PEPTIDEK"],
            "Precursor.Charge": [2, 2, 2],
            "Precursor.Normalised": [10.0, 20.0, 30.0],
        }
    ).to_csv(path, sep="\t", index=False)


def _write_example_pg_report(path: Path) -> None:
    """Write a MaxQuant protein group report with raw and LFQ intensities for 2 samples and 3 proteins."""
    pd.DataFrame(
        {
            "Protein IDs": ["P1", "P2", "P3"],
            "Intensity sample1": [10.0, 20.0, 30.0],
            "Intensity sample2": [40.0, 50.0, 60.0],
            "LFQ intensity sample1": [11.0, 21.0, 31.0],
            "LFQ intensity sample2": [41.0, 51.0, 61.0],
        }
    ).to_csv(path, sep="\t", index=False)


@pytest.fixture(autouse=True)
def _docstring_example_setup(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide common imports and example data to docstring examples and isolate their side effects."""
    if not isinstance(request.node, pytest.DoctestItem):
        return

    # Examples may write files, keep them out of the repository
    monkeypatch.chdir(tmp_path)

    # Relative paths keep the examples independent of the temporary directory
    czi_path, precursor_path, pg_path = Path("image.czi"), Path("precursors.tsv"), Path("protein_groups.tsv")
    _write_example_czi(czi_path)
    _write_example_precursor_report(precursor_path)
    _write_example_pg_report(pg_path)

    request.getfixturevalue("doctest_namespace").update(
        {
            "np": np,
            "pd": pd,
            "sd": sd,
            "sdata": sd.datasets.blobs(length=64),
            "shapes": _example_shapes(),
            "calibration_points": PointsModel.parse(np.array([[0, 0], [10, 10], [0, 10]])),
            "czi_path": str(czi_path),
            "precursor_path": str(precursor_path),
            "pg_path": str(pg_path),
        }
    )
