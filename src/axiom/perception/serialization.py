"""Convert perception models to versioned JSON data without a GUI dependency."""

from collections.abc import Iterable
from dataclasses import asdict

from .correspondence import Correspondence
from .models import Scene
from .relationships import ObjectRelationship
from .shapes import classify_shape, shape_symmetry


def _json_value(value):
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def scene_to_dict(
    scene: Scene, *, relationships: Iterable[ObjectRelationship] | None = None,
    correspondence: Correspondence | None = None, include_shapes: bool = False,
) -> dict:
    """Serialize a scene and any analyses already supplied by the caller."""
    objects = []
    for index, obj in enumerate(scene.objects):
        record = {
            "id": index, "bbox": list(obj.bbox), "centroid": list(obj.centroid),
            "area": obj.area, "height": obj.height, "width": obj.width,
            "aspect_ratio": obj.aspect_ratio, "fill_ratio": obj.fill_ratio,
            "colours": list(obj.colours), "colour_counts": list(obj.colour_counts),
            "dominant_colours": list(obj.dominant_colours),
            "mask": obj.mask.tolist(), "pixels": obj.pixels.tolist(),
        }
        if include_shapes:
            record["shape_kind"] = classify_shape(obj)
            record["symmetry"] = _json_value(asdict(shape_symmetry(obj)))
        objects.append(record)

    data = {
        "schema_version": 1, "shape": list(scene.shape), "grid": scene.raw_grid.tolist(),
        "segmentation": {
            "background": scene.background, "connectivity": scene.connectivity,
            "grouping": scene.grouping,
            "background_candidates": _json_value(asdict(scene.background_candidates)),
        },
        "objects": objects,
    }
    if relationships is not None:
        data["relationships"] = [
            {
                **asdict(pair), "row_position": pair.row_position,
                "column_position": pair.column_position,
                "horizontally_aligned": pair.horizontally_aligned,
                "vertically_aligned": pair.vertically_aligned,
            }
            for pair in relationships
        ]
    if correspondence is not None:
        data["correspondence"] = _json_value(asdict(correspondence))
    return data
