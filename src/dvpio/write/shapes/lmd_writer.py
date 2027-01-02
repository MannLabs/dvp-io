import os

import lmd.lib as pylmd
import numpy as np
import spatialdata as sd

from dvpio.read.shapes.geometry import affine_matrix_to_shapely, apply_transformation
from dvpio.read.shapes.lmd_reader import LMD_COORD_NAME


def write_lmd(
    path: str,
    annotation: sd.models.ShapesModel,
    calibration_points: sd.models.PointsModel,
    affine_transformation: np.ndarray | None = None,
    annotation_name_column: str | None = None,
    annotation_well_column: str | None = None,
    custom_attribute_columns: str | list[str] | None = None,
    overwrite: bool = True,
) -> None:
    """Write cell annotations to Leica-compatible .xml file

    Parameters
    ----------
    path:
        Export path for .xml
    annotation
        Shapes to export with pyLMD
    calibration_points
        Calibration points in image coordinates
    affine_transformation
        Optional. Affine transformation to apply to the data to recover Leica coordinate system. If `None`,
        tries to recover the `to_lmd` coordinate transformation from the `annotation`
        :class:`spatialdata.models.ShapesModel` object
    annotation_name_column
        Optional. Provide column that specifies a (unique) cell name in `annotation`
        :class:`spatialdata.models.ShapesModel` object. Will be stored as the tag of
        the Shape.
    annotation_well_column
        Optional. Provide column that specifies a well in the `annotation`
        :class:`spatialdata.models.ShapesModel` object. Will be stored in as the `CapID` attribute of
        the Shape.
    custom_attribute_columns
        Columns in `annotation` that should be exported as custom tags in the `xml` file. The column name
        will become the tag name in the respective shape element. Users must assure themselves that they
        pass valid arguments.
    overwrite
        Default `True`. Whether to overwrite existing data.

    Returns
    -------
    Saves to path

    Examples
    --------
    Export shapes that are already in the Leica coordinate system, i.e. with an identity transformation.
    The calibration points are printed during the export:

    >>> from dvpio.write.shapes import write_lmd
    >>> write_lmd(
    ...     path="shapes.xml",
    ...     annotation=shapes,
    ...     calibration_points=calibration_points,
    ...     affine_transformation=np.eye(3),
    ...     annotation_name_column="name",
    ...     annotation_well_column="well",
    ...     custom_attribute_columns=["area", "cell_type"],
    ...     overwrite=True,
    ... )
    [0. 0.]
    [10. 10.]
    [ 0. 10.]

    The exported shapes can be read again:

    >>> from dvpio.read.shapes import read_lmd
    >>> read_lmd("shapes.xml", calibration_points_image=calibration_points)["well"].tolist()
    ['A1', 'A2']
    """
    # Validate input
    sd.models.ShapesModel.validate(annotation)
    sd.models.PointsModel.validate(calibration_points)

    if len(calibration_points) < 3:
        raise ValueError(f"There must be at least 3 points, currently only {len(calibration_points)}")

    if os.path.exists(path) and not overwrite:
        raise ValueError(f"Path {path} exists and overwrite is False")

    # Create pylmd collection
    collection = pylmd.Collection(orientation_transform=np.eye(2), scale=1)

    # Transform annotation to leica coordinate system based on transformation
    if affine_transformation is None:
        affine_transformation = sd.transformations.get_transformation(
            annotation, to_coordinate_system=LMD_COORD_NAME
        ).to_affine_matrix(("x", "y"), ("x", "y"))

    # Convert calibration points dataframe to (N, 2) array for pylmd
    calibration_points_transformed = apply_transformation(
        calibration_points[["x", "y"]].to_dask_array().compute(), affine_transformation
    )

    shapely_affine_transformation = affine_matrix_to_shapely(affine_matrix=affine_transformation)
    transformed_shapes = annotation.geometry.affine_transform(shapely_affine_transformation)

    annotation_transformed = annotation.assign(geometry=transformed_shapes)

    # Load annotation and optional columns
    collection.load_geopandas(
        annotation_transformed,
        geometry_column="geometry",
        name_column=annotation_name_column,
        well_column=annotation_well_column,
        calibration_points=calibration_points_transformed,
        custom_attribute_columns=custom_attribute_columns,
    )

    # Save
    collection.save(path)
