"""The exported scene is independent of the desktop renderer."""

import json
import subprocess
import sys

import numpy as np

from axiom.perception import correspond_objects, extract_scene, iter_relationships, scene_to_dict


def test_scene_json_roundtrip_and_reconstruction() -> None:
    grid = np.array([[7, 0, 7, 2], [7, 3, 7, 2]], dtype=np.uint8)
    scene = extract_scene(grid, background=7, grouping="foreground")
    payload = scene_to_dict(
        scene, relationships=iter_relationships(scene),
        correspondence=correspond_objects(scene, scene), include_shapes=True,
    )
    restored = json.loads(json.dumps(payload, allow_nan=False))
    assert restored == payload
    assert payload == scene_to_dict(scene, relationships=iter_relationships(scene),
                                    correspondence=correspond_objects(scene, scene), include_shapes=True)
    assert restored["schema_version"] == 1
    rendered = np.full(restored["shape"], restored["segmentation"]["background"], dtype=np.uint8)
    for index, obj in enumerate(restored["objects"]):
        top, left, bottom, right = obj["bbox"]
        rendered[top:bottom, left:right][np.array(obj["mask"])] = obj["pixels"]
        assert obj["id"] == index
    assert restored["objects"][0]["pixels"] == [0, 3]
    assert restored["relationships"][0]["column_position"] == "right"
    assert restored["correspondence"]["verified"][0]["orientations"]
    np.testing.assert_array_equal(rendered, grid)


def test_serialization_import_does_not_import_matplotlib() -> None:
    subprocess.run([
        sys.executable, "-B", "-c",
        "import sys; from axiom.perception.serialization import scene_to_dict; "
        "assert 'matplotlib' not in sys.modules",
    ], check=True)
