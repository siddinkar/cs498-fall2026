"""Placement step after mesh completion.

The baseline meshes are kept. This step removes stray fragments, flattens the table to
its measured plane, rests objects on that plane, removes duplicate objects and separates
objects that still overlap. It uses only the baseline outputs, which come from RGB and
calibration, and it needs no GPU.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

SETTINGS = {
    'fragment_area_share': 0.01,
    'plane_bin_m': 0.002,
    'rest_band_m': 0.03,
    'clearance_m': 0.001,
    'duplicate_iou': 0.3,
    'duplicate_shared_frames': 0.05,
    'nested_volume_ratio': 0.3,
    'nested_containment': 0.8,
    'table_min_footprint_m2': 0.25,
    'table_dominance': 3.0,
    'step_m': 0.001,
    'max_move_m': 0.02,
}

# each switch turns one part of the step on or off for ablation runs
STEPS = {'fragments': True, 'flatten': True, 'rest': True, 'duplicates': True, 'separate': True}


def face_pieces(vertices, faces):
    """Label each face with its connected piece, using the same rule as the collision scorer."""
    _, inverse = np.unique(np.round(vertices, 8), axis=0, return_inverse=True)
    welded = inverse.reshape(-1)[faces]
    corners = vertices[faces]
    area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    valid = 2 * area > 1e-14
    kept = welded[valid]
    edges = np.sort(np.vstack([kept[:, [0, 1]], kept[:, [1, 2]], kept[:, [2, 0]]]), axis=1)
    _, edge_id, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(edge_id.reshape(-1), kind='stable')
    starts = np.cumsum(counts) - counts
    paired = starts[counts == 2]
    owner = np.tile(np.arange(len(kept)), 3)
    first, second = owner[order[paired]], owner[order[paired + 1]]
    graph = coo_matrix((np.ones(len(first), np.uint8), (first, second)), shape=(len(kept), len(kept))).tocsr()
    _, found = connected_components(graph, directed=False)
    labels = np.full(len(faces), -1)
    labels[valid] = found
    return labels, area


def drop_fragments(mesh, share):
    """Keep the pieces that hold at least this share of the surface area, and always the largest."""
    labels, area = face_pieces(np.asarray(mesh.vertices, float), np.asarray(mesh.faces))
    valid = labels >= 0
    piece_area = np.bincount(labels[valid], weights=area[valid])
    keep = piece_area >= share * piece_area.sum()
    keep[np.argmax(piece_area)] = True
    mask = valid & keep[np.maximum(labels, 0)]
    cleaned = mesh.copy()
    cleaned.update_faces(mask)
    cleaned.remove_unreferenced_vertices()
    return cleaned, int(len(piece_area)), int(keep.sum())


def plane_height(z, bin_m):
    """Height of the most populated horizontal layer of the fused table points."""
    edges = np.arange(z.min(), z.max() + 2 * bin_m, bin_m)
    counts, _ = np.histogram(z, bins=edges)
    centre = edges[np.argmax(counts)] + 0.5 * bin_m
    near = z[np.abs(z - centre) <= 2 * bin_m]
    return float(np.median(near))


def box_overlap(a, b):
    """Overlap ratio of two axis aligned boxes, and the share of the smaller box that is covered."""
    inter = np.maximum(0, np.minimum(a[1], b[1]) - np.maximum(a[0], b[0])).prod()
    volume_a, volume_b = (a[1] - a[0]).prod(), (b[1] - b[0]).prod()
    union = volume_a + volume_b - inter
    smaller = min(volume_a, volume_b)
    return (inter / union if union > 0 else 0.0), (inter / smaller if smaller > 0 else 0.0)


def solid(mesh):
    """Occupied and core voxel cells of one mesh, built by the public collision rule."""
    from evaluation.local_features import voxelize
    from evaluation.local_geometry import sample_surface
    from evaluation.portable_metric import PROTOCOL, stable_seed
    vertices, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    samples = sample_surface(vertices, faces, PROTOCOL['object_points'], stable_seed('object'))
    return voxelize({'vertices': vertices, 'faces': faces}, samples)


def collide(mesh_a, solid_a, mesh_b, solid_b):
    """Pair test of the public rule: the core of one mesh meets the occupied cells of the other."""
    from evaluation.portable_metric import overlap_witness
    a, b = mesh_a.bounds, mesh_b.bounds
    if np.any(np.minimum(a[1], b[1]) < np.maximum(a[0], b[0])):
        return False
    return (overlap_witness(solid_a['core'], solid_b['occupied']) is not None
            or overlap_witness(solid_b['core'], solid_a['occupied']) is not None)


def nested(a, b, cfg):
    """True when the smaller box lies inside the larger one, as a ball inside a bowl does."""
    _, covered = box_overlap(a, b)
    volume_a, volume_b = (a[1] - a[0]).prod(), (b[1] - b[0]).prod()
    ratio = min(volume_a, volume_b) / max(volume_a, volume_b)
    return covered >= cfg['nested_containment'] and ratio <= cfg['nested_volume_ratio']


def choose_table(meshes, records, cfg):
    """The instance labelled table with the largest footprint. Without a label, only a clearly dominant mesh."""
    def footprint(key):
        size = meshes[key].bounds[1] - meshes[key].bounds[0]
        return size[0] * size[1]
    labelled = [key for key in meshes if records.get(key, {}).get('family') == 'table']
    if labelled:
        return max(labelled, key=footprint)
    ranked = sorted(meshes, key=footprint, reverse=True)
    runner_up = footprint(ranked[1]) if len(ranked) > 1 else 0.0
    # an unlabelled mesh is accepted as the table only when it is large and far larger than the rest
    if footprint(ranked[0]) >= cfg['table_min_footprint_m2'] and footprint(ranked[0]) >= cfg['table_dominance'] * runner_up:
        return ranked[0]
    return None


def refine(meshes, records, points, cfg=SETTINGS, steps=STEPS, log=print):
    """Apply the placement step to {id: mesh}. records and points come from the fusion stage."""
    meshes = {key: mesh.copy() for key, mesh in meshes.items()}
    report = {'removed': [], 'moved': {}, 'left_colliding': []}

    if steps['fragments']:
        for key in meshes:
            meshes[key], before, after = drop_fragments(meshes[key], cfg['fragment_area_share'])
            log(f'  fragments   id {key}: kept {after} of {before} pieces')

    table = choose_table(meshes, records, cfg)
    height = None
    if table is None:
        # with no table there is no plane to flatten to or rest on, the other parts still run
        log('  table       none found, flatten and rest are skipped')
    else:
        if table in points and len(points[table]):
            height = plane_height(points[table][:, 2], cfg['plane_bin_m'])
        else:
            height = float(meshes[table].bounds[1, 2])
        log(f'  table       id {table}, plane height {height:.4f} m, mesh top was {meshes[table].bounds[1, 2]:.4f} m')
    report['table'], report['plane_height_m'] = table, height

    if steps['flatten'] and table is not None:
        # nothing on the table mesh may rise above the measured plane
        vertices = np.asarray(meshes[table].vertices).copy()
        vertices[:, 2] = np.minimum(vertices[:, 2], height)
        meshes[table].vertices = vertices

    others = [key for key in meshes if key != table]

    if steps['duplicates']:
        # two tracks that never share a frame but fill the same space are one object seen twice
        frames = {key: set(records.get(key, {}).get('observed_frames', [])) for key in others}
        for a in sorted(others, key=lambda key: -len(frames[key])):
            for b in sorted(others, key=lambda key: -len(frames[key])):
                if a == b or a not in meshes or b not in meshes or len(frames[a]) < len(frames[b]):
                    continue
                ratio, _ = box_overlap(meshes[a].bounds, meshes[b].bounds)
                shared = len(frames[a] & frames[b]) / max(1, min(len(frames[a]), len(frames[b])))
                if ratio >= cfg['duplicate_iou'] and shared <= cfg['duplicate_shared_frames'] and frames[b]:
                    log(f'  duplicate   id {b} removed, same object as id {a}: overlap {ratio:.2f}, shared frames {shared:.2f}')
                    report['removed'].append(b)
                    del meshes[b]
        others = [key for key in others if key in meshes]

    if steps['rest'] and table is not None:
        # an object whose lowest point is near the plane is standing on the table
        for key in others:
            bottom = float(meshes[key].bounds[0, 2])
            if bottom - height < cfg['rest_band_m']:
                shift = height + cfg['clearance_m'] - bottom
                meshes[key].apply_translation([0, 0, shift])
                report['moved'][key] = [0.0, 0.0, shift]
                log(f'  rest        id {key}: moved {1000 * shift:+.1f} mm in z')

    if steps['separate']:
        solids = {key: solid(meshes[key]) for key in meshes}
        limit = int(round(cfg['max_move_m'] / cfg['step_m']))
        for i, a in enumerate(others):
            for b in others[i + 1:]:
                if not collide(meshes[a], solids[a], meshes[b], solids[b]):
                    continue
                if nested(meshes[a].bounds, meshes[b].bounds, cfg):
                    log(f'  separate    ids {a} and {b} are nested, left in place')
                    report['left_colliding'].append([a, b])
                    continue
                lower, upper = sorted([a, b], key=lambda key: meshes[key].bounds[0, 2])
                stacked = meshes[upper].bounds[0, 2] > meshes[lower].bounds.mean(0)[2]
                if stacked:
                    # the upper object is lifted until it only touches the lower one
                    moves = {upper: np.array([0.0, 0.0, cfg['step_m']])}
                else:
                    # side by side objects are pushed apart along the line between their centres
                    gap = meshes[b].bounds.mean(0)[:2] - meshes[a].bounds.mean(0)[:2]
                    unit = gap / max(np.linalg.norm(gap), 1e-9)
                    half = 0.5 * cfg['step_m'] * np.array([unit[0], unit[1], 0.0])
                    moves = {a: -half, b: half}
                trial = {key: meshes[key].copy() for key in moves}
                done = False
                for count in range(1, limit + 1):
                    for key, move in moves.items():
                        trial[key].apply_translation(move)
                    test = {key: solid(trial[key]) for key in moves}
                    mesh_a, mesh_b = trial.get(a, meshes[a]), trial.get(b, meshes[b])
                    if not collide(mesh_a, test.get(a, solids[a]), mesh_b, test.get(b, solids[b])):
                        done = True
                        break
                if done:
                    for key, move in moves.items():
                        meshes[key], solids[key] = trial[key], test[key]
                        total = np.array(report['moved'].get(key, [0.0, 0.0, 0.0])) + count * move
                        report['moved'][key] = total.tolist()
                    kind = 'lifted' if stacked else 'pushed apart'
                    log(f'  separate    ids {a} and {b} {kind} by {1000 * count * cfg["step_m"]:.0f} mm')
                else:
                    log(f'  separate    ids {a} and {b} still collide after {1000 * cfg["max_move_m"]:.0f} mm, left in place')
                    report['left_colliding'].append([a, b])

    return meshes, report


def baseline_scene(scene_uid):
    """Folder with the baseline result for this scene. The baseline is run first when it is missing."""
    root = Path(os.environ.get('TRACK2_BASELINE_OUTPUTS', ROOT / 'outputs/baseline'))
    folder = root / scene_uid
    if not (folder / 'evaluation/mesh_manifest.json').is_file():
        subprocess.run([sys.executable, str(ROOT / 'scripts/student/run_baseline.py'), '--scene', scene_uid,
                        '--algorithm-name', root.name, '--output-root', str(root.parent)], cwd=ROOT, check=True)
    return folder


def load_fusion(folder):
    """Per object records and fused world points written by the fusion stage."""
    listing = next(iter(sorted(folder.glob('intermediates/**/objects.json'))), None)
    if listing is None:
        return {}, {}
    records = {row['object_id']: row for row in json.loads(listing.read_text())['objects']}
    points = {}
    for key in records:
        path = listing.parent / 'objects' / f'obj_{key:03d}' / 'points.npz'
        if path.is_file():
            with np.load(path, allow_pickle=False) as data:
                points[key] = data['xyz'].astype(float)
    return records, points


def predict(scene):
    """Accept RGBScene and return {instance_id: world-space Trimesh}."""
    from baselines.mesh_output import load_textured_meshes
    folder = baseline_scene(scene.scene_uid)
    meshes = {entry['instance_id']: mesh for entry, mesh in load_textured_meshes(folder / 'evaluation/mesh_manifest.json')}
    records, points = load_fusion(folder)
    print(f'placement {scene.scene_uid}: {len(meshes)} baseline meshes')
    refined, report = refine(meshes, records, points)
    print('  report      ' + json.dumps(report))
    return refined
