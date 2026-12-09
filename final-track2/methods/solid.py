"""Baseline reconstruction followed by solid repair and table plane placement."""
import json

from methods import placement
from methods.repair import close_textured

STEPS = {'fragments': False, 'flatten': True, 'rest': True, 'duplicates': True, 'separate': False}


def refine_folder(folder, scene_uid):
    """Close and place the meshes of one finished pipeline run."""
    from baselines.mesh_output import load_textured_meshes
    meshes = {entry['instance_id']: mesh for entry, mesh in load_textured_meshes(folder / 'evaluation/mesh_manifest.json')}
    print(f'solid {scene_uid}: {len(meshes)} meshes from {folder.parent.name}')
    closed = {}
    for key, mesh in meshes.items():
        try:
            closed[key] = close_textured(mesh)
        except Exception as error:
            # a mesh that cannot be repaired is passed through unchanged
            print(f'  repair      id {key} kept as it was: {error!r}')
            closed[key] = mesh
    records, points = placement.load_fusion(folder)
    refined, report = placement.refine(closed, records, points, steps=STEPS)
    print('  report      ' + json.dumps(report))
    return refined


def predict(scene):
    """Accept RGBScene and return {instance_id: world-space Trimesh}."""
    return refine_folder(placement.baseline_scene(scene.scene_uid), scene.scene_uid)
