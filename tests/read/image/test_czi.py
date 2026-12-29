import numpy as np
import pytest
from pylibCZIrw import czi as pyczi

from dvpio.read.image import read_czi


@pytest.mark.parametrize(
    ("dataset", "xmin", "ymin", "width", "height"),
    [
        # Artificial data: Single gray scale, Multi gray scale, BGR
        ("./data/zeiss/zeiss/rect-upper-left.czi", 0, 0, 10, 10),
        ("./data/zeiss/zeiss/rect-upper-left.multi-channel.czi", 0, 0, 10, 10),
        ("./data/zeiss/zeiss/rect-upper-left.rgb.czi", 0, 0, 10, 10),
        # Kabatnik et al (RGB)
        ("./data/zeiss/zeiss/kabatnik2023_20211129_C1.czi", -150080, 56320, 5000, 4000),
        # Zeiss example data (Grayscale)
        ("./data/zeiss/zeiss/zeiss_multi-channel.czi", 0, 0, 2752, 2208),
    ],
)
def test_read_czi(dataset: str, xmin: int, ymin: int, width: int, height: int) -> None:
    # Get reference with CZI reader
    czidoc_r = pyczi.CziReader(dataset)

    # CZI returns numpy array in (y, x, c) shape
    xmin_czi, ymin_czi, total_width, total_height = czidoc_r.total_bounding_rectangle
    img_ref = czidoc_r.read(plane={"C": 0, "T": 0, "Z": 0}, roi=(xmin, ymin, width, height))

    # Test function
    array = read_czi(dataset, channels=0)

    # # Coordinate systems are not aligned, modify roi so that its coordinate system starts at (0, 0)
    x, y = xmin - xmin_czi, ymin - ymin_czi
    img_test = array[:, y : y + height, x : x + width].transpose("y", "x", "c")

    assert array.shape[1:] == (total_height, total_width)
    assert (img_test == img_ref).all()


@pytest.mark.parametrize(
    ("dataset", "channels", "result_dim"),
    [
        ("./data/zeiss/zeiss/rect-upper-left.multi-channel.czi", 0, 1),
        ("./data/zeiss/zeiss/rect-upper-left.multi-channel.czi", [0], 1),
        ("./data/zeiss/zeiss/rect-upper-left.multi-channel.czi", [0, 1], 2),
        ("./data/zeiss/zeiss/zeiss_multi-channel.czi", [0, 1], 2),
    ],
)
def test_read_czi_multichannel(
    dataset: str,
    channels: int | list[int],
    result_dim: int,
) -> None:
    # Test function
    img_test = read_czi(dataset, channels=channels)

    # Get reference with CZI reader
    czidoc_r = pyczi.CziReader(dataset)
    _, _, total_width, total_height = czidoc_r.total_bounding_rectangle

    if isinstance(channels, int):
        channels = [channels]

    # Reader returns (y, x, c=1) array
    # Stack all channels
    img_ref = np.concatenate([czidoc_r.read(plane={"C": channel}) for channel in range(result_dim)], axis=-1)

    assert img_test.shape == (result_dim, total_height, total_width)
    assert (img_test.transpose("y", "x", "c") == img_ref).all()


@pytest.mark.parametrize(
    ("dataset", "scene", "result_shape"),
    [
        ("./data/zeiss/zeiss/zeiss_multi-scenes.czi", None, (2, 1440, 21718)),
        ("./data/zeiss/zeiss/zeiss_multi-scenes.czi", 0, (2, 1416, 1960)),
        ("./data/zeiss/zeiss/zeiss_multi-scenes.czi", 1, (2, 1416, 1960)),
    ],
)
def test_read_czi_scene(dataset: str, scene: int | None, result_shape: tuple[int]) -> None:
    """Test to read a single scene from a multi-scene czi image"""
    img_test = read_czi(dataset, scene=scene)

    assert img_test.shape == result_shape


@pytest.mark.parametrize(
    ("dataset", "scene"),
    [
        ("./data/zeiss/zeiss/zeiss_multi-scenes.czi", 2),
    ],
)
def test_read_czi_scene_error(dataset: str, scene: int | None) -> None:
    """Test to read a non-existent scene from a multi-scene czi image"""
    with pytest.raises(ValueError, match="not found in CZI file"):
        read_czi(dataset, scene=scene)


def test_read_czi__dtype_mixed_channels(tmp_path) -> None:
    """The declared data type matches the pixel type of the selected channels"""
    path = str(tmp_path / "mixed.czi")
    with pyczi.create_czi(path) as czi:
        czi.write(np.full((10, 12, 1), 200, dtype=np.uint8), plane={"C": 0})
        czi.write(np.full((10, 12, 1), 60000, dtype=np.uint16), plane={"C": 1})

    gray8, mixed = read_czi(path, channels=0), read_czi(path, channels=[0, 1])

    assert gray8.dtype == gray8.compute().dtype == np.uint8
    assert mixed.dtype == mixed.compute().dtype == np.uint16
    assert mixed[:, 0, 0].compute().values.tolist() == [200, 60000]
