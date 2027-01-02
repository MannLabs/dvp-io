from pathlib import Path

import numpy as np
import openslide
import pytest
import spatialdata as sd
import tifffile
from spatialdata.testing import assert_elements_are_identical

from dvpio.read.image import read_openslide
from dvpio.read.image.openslide import _get_img


@pytest.fixture()
def pyramidal_tiff_path(tmp_path: Path) -> Path:
    """Small two-level slide, as writing the full mirax test slide would require ~90 GB of uncompressed data"""
    path = tmp_path / "slide.tiff"
    image = np.random.default_rng(42).integers(0, 256, size=(512, 1024, 3), dtype=np.uint8)

    # Openslide only recognizes tiled tiffs, and lower resolutions only if they are flagged as reduced images
    with tifffile.TiffWriter(path) as tiff:
        tiff.write(image, tile=(256, 256), photometric="rgb")
        tiff.write(image[::2, ::2], tile=(256, 256), photometric="rgb", subfiletype=1)

    return path


@pytest.mark.parametrize(
    ("dataset", "xmin", "ymin", "width", "height"),
    [
        # Asymmetric
        ("./data/openslide-mirax/Mirax2.2-4-PNG.mrxs", 0, 0, 500, 1000),
    ],
)
def test_get_image_openslide(dataset, xmin: int, ymin: int, width: int, height: int) -> None:
    slide = openslide.OpenSlide(dataset)
    ground_truth_shape = (4, height, width)

    img = _get_img(slide, x0=xmin, y0=ymin, width=width, height=height, level=0)

    assert all(img_dim == ref_dim for img_dim, ref_dim in zip(img.shape, ground_truth_shape, strict=True))


# @pytest.mark.skipif(sys.platform != "darwin", reason="Tests fail online due to limited resources")
@pytest.mark.parametrize(
    ("dataset", "xmin", "ymin", "xmax", "ymax"),
    [
        ("./data/openslide-mirax/Mirax2.2-4-PNG.mrxs", 0, 0, 1000, 1000),
        # Asymmetric
        ("./data/openslide-mirax/Mirax2.2-4-PNG.mrxs", 0, 0, 500, 1000),
    ],
)
def test_read_openslide(dataset: str, xmin: int, xmax: int, ymin: int, ymax: int) -> None:
    """Test whether image can be loaded"""
    image_model = read_openslide(dataset, pyramidal=True)

    # Get a subset of the image
    test_image = image_model.scale0.image[:, ymin:ymax, xmin:xmax].transpose("y", "x", "c").to_numpy()

    # Read image directly with openslide
    slide = openslide.OpenSlide(dataset)
    ref_image = np.array(slide.read_region((xmin, ymin), level=0, size=(xmax - xmin, ymax - ymin)))

    assert (test_image == ref_image).all()


@pytest.mark.parametrize("pyramidal", [True, False])
def test_read_openslide__roundtrip(pyramidal_tiff_path: Path, pyramidal: bool, tmp_path: Path) -> None:
    """Test that read_openslide output is preserved when writing and reading it with spatialdata"""
    sdata_path = tmp_path / "openslide.zarr"
    image = read_openslide(str(pyramidal_tiff_path), chunk_size=(256, 256), pyramidal=pyramidal)

    sd.SpatialData(images={"image": image}).write(sdata_path)

    assert_elements_are_identical(sd.read_zarr(sdata_path)["image"], image)
