"""Final step after mesh generation: drop background meshes and fit the scene into the export size limit."""
import os
from pathlib import Path

import numpy as np

from methods.repair import reduce_faces

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {'orbit_extent_ratio': 1.0, 'scene_bytes': 18_500_000, 'texture_bytes': 450_000,
            'vertex_bytes': 20, 'face_bytes': 12, 'reduced_face_bytes': 50, 'minimum_faces': 8000}


def orbit_diameter(calibration):
    """Diameter of the ring that the camera centres trace around the scene, in metres."""
    centres = np.asarray(calibration['camera_to_world_cv'], float)[:, :2, 3]
    return 2.0 * float(np.median(np.linalg.norm(centres - centres.mean(axis=0), axis=1)))


def generated_meshes(folder):
    """Every per object mesh the generator wrote for this scene, in the dataset world frame."""
    import trimesh
    meshes = {}
    for path in sorted((folder / 'intermediates/reconstruction/objects').glob('obj_*/mesh_textured_world.glb')):
        mesh = trimesh.load(path, process=False, force='mesh')
        if mesh.visual.kind == 'texture' and len(mesh.faces):
            meshes[int(path.parent.name.split('_')[1])] = mesh
    return meshes


def face_targets(meshes, cfg=SETTINGS):
    """Face count per mesh when the scene would exceed the export size limit, shared out by surface area."""
    count = len(meshes)
    size = sum(len(m.vertices) * cfg['vertex_bytes'] + len(m.faces) * cfg['face_bytes'] for m in meshes.values())
    if size + count * cfg['texture_bytes'] <= cfg['scene_bytes']:
        return {}
    total = (cfg['scene_bytes'] - count * cfg['texture_bytes']) / cfg['reduced_face_bytes']
    area = {key: float(mesh.area) for key, mesh in meshes.items()}
    targets, free, left = {}, dict(area), total
    # small meshes keep a floor, the rest is shared in proportion to surface area, never above the current count
    for _ in range(len(meshes)):
        share = {key: left * value / sum(free.values()) for key, value in free.items()}
        fixed = {key: min(len(meshes[key].faces), max(cfg['minimum_faces'], int(share[key]))) for key in free
                 if share[key] < cfg['minimum_faces'] or share[key] > len(meshes[key].faces)}
        if not fixed:
            targets.update({key: int(value) for key, value in share.items()})
            break
        targets.update(fixed)
        left = max(left - sum(fixed.values()), 0)
        free = {key: value for key, value in free.items() if key not in fixed}
        if not free:
            break
    return targets


def tidy(meshes, calibration, cfg=SETTINGS, log=print):
    # a mesh wider than the camera ring is floor or background, not something the camera went around
    limit = cfg['orbit_extent_ratio'] * orbit_diameter(calibration)
    kept = {}
    for key, mesh in meshes.items():
        width = float(np.max(mesh.bounds[1][:2] - mesh.bounds[0][:2]))
        if width > limit:
            log(f'  background  id {key} dropped: {width:.2f} m wide, camera ring is {limit:.2f} m')
        else:
            kept[key] = mesh
    if not kept:
        kept = dict(meshes)
    targets = face_targets(kept, cfg)
    out = {}
    for key, mesh in kept.items():
        if key in targets and targets[key] < len(mesh.faces):
            reduced = reduce_faces(mesh, targets[key])
            log(f'  simplify    id {key}: {len(mesh.faces)} to {len(reduced.faces)} faces')
            out[key] = reduced
        else:
            out[key] = mesh
    return out


def predict(scene):
    """Accept RGBScene and return {instance_id: world-space Trimesh} for the variant named in TRACK2_SOURCE."""
    source = os.environ.get('TRACK2_SOURCE', 'free_size_f12')
    folder = ROOT / 'outputs' / source / scene.scene_uid
    meshes = generated_meshes(folder)
    print(f'tidy {scene.scene_uid}: {len(meshes)} meshes from {source}')
    return tidy(meshes, scene.calibration)
