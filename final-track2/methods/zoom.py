"""Second pass at higher effective resolution: crop every frame to the region the first pass found and rerun the pipeline."""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

SETTINGS = {'margin': 0.06, 'height_allowance_m': 0.25, 'minimum_side_px': 256, 'skip_above_share': 0.92}


def box_corners(bounds):
    lo, hi = np.asarray(bounds, float)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def region_of_interest(boxes, cfg=SETTINGS):
    """World points that the crop must keep: every first pass box, each raised by a height allowance."""
    points = []
    for bounds in boxes:
        raised = np.array(bounds, float)
        raised[1, 2] += cfg['height_allowance_m']
        points.append(box_corners(raised))
    return np.concatenate(points)


def choose_window(points, K, world_to_camera, size, cfg=SETTINGS):
    """One square pixel window, shared by all frames, that contains the region of interest in every frame."""
    width, height = float(size[0]), float(size[1])
    lo, hi = np.array([np.inf, np.inf]), np.array([-np.inf, -np.inf])
    for pose in world_to_camera:
        cam = points @ pose[:3, :3].T + pose[:3, 3]
        if cam[:, 2].min() <= 0.05:
            return None
        uv = cam @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        lo, hi = np.minimum(lo, uv.min(0)), np.maximum(hi, uv.max(0))
    lo, hi = np.clip(lo, 0, [width, height]), np.clip(hi, 0, [width, height])
    side = float((hi - lo).max()) * (1 + 2 * cfg['margin'])
    side = float(np.clip(np.ceil(side), cfg['minimum_side_px'], min(width, height)))
    if side > cfg['skip_above_share'] * min(width, height):
        return None
    centre = (lo + hi) / 2
    x0 = float(np.clip(np.round(centre[0] - side / 2), 0, width - side))
    y0 = float(np.clip(np.round(centre[1] - side / 2), 0, height - side))
    return x0, y0, side


def zoomed_intrinsics(K, window, size):
    """Intrinsics of the cropped and enlarged image. The camera poses do not change."""
    x0, y0, side = window
    scale = np.array([size[0] / side, size[1] / side])
    out = np.array(K, float)
    out[0, 0], out[1, 1] = K[0, 0] * scale[0], K[1, 1] * scale[1]
    out[0, 2], out[1, 2] = (K[0, 2] - x0) * scale[0], (K[1, 2] - y0) * scale[1]
    out[0, 1] = K[0, 1] * scale[0]
    return out


def first_pass_boxes(folder):
    listing = next(iter(sorted(Path(folder).glob('intermediates/**/objects.json'))), None)
    if listing is None:
        return []
    return [row['bbox_world'] for row in json.loads(listing.read_text())['objects']]


def prepare(scene_uid, data_root, first_pass_root, zoom_root, cfg=SETTINGS):
    """Write a cropped copy of one scene: enlarged frames and matching intrinsics."""
    from PIL import Image
    from track2_io import load_scene, scene_path
    scene = load_scene(data_root, scene_uid)
    target = scene_path(zoom_root, scene_uid)
    report_path = target / 'zoom.json'
    if report_path.is_file() and all((target / 'rgb' / path.name).is_file() for path in scene.rgb_paths):
        return json.loads(report_path.read_text())
    calibration = dict(scene.calibration)
    K, size = calibration['K'].astype(float), calibration['image_size_wh'].astype(float)
    boxes = first_pass_boxes(Path(first_pass_root) / scene_uid)
    window = None
    if boxes and K.shape == (3, 3):
        world_to_camera = np.linalg.inv(calibration['camera_to_world_cv'].astype(float))
        window = choose_window(region_of_interest(boxes, cfg), K, world_to_camera, size, cfg)
    (target / 'rgb').mkdir(parents=True, exist_ok=True)
    if window is None:
        # no usable first pass: the copy equals the original and the second pass equals the first
        for path in scene.rgb_paths:
            shutil.copyfile(path, target / 'rgb' / path.name)
        report = {'scene': scene_uid, 'zoom': 1.0, 'window': None, 'first_pass_boxes': len(boxes)}
    else:
        x0, y0, side = window
        for path in scene.rgb_paths:
            with Image.open(path) as image:
                crop = image.convert('RGB').crop((int(x0), int(y0), int(x0 + side), int(y0 + side)))
                crop.resize((int(size[0]), int(size[1])), Image.Resampling.LANCZOS).save(target / 'rgb' / path.name)
        calibration['K'] = zoomed_intrinsics(K, window, size).astype(calibration['K'].dtype)
        report = {'scene': scene_uid, 'zoom': float(size[0] / side), 'window': [x0, y0, side], 'first_pass_boxes': len(boxes)}
    np.savez_compressed(target / 'cameras.npz', **calibration)
    report_path.write_text(json.dumps(report))
    return report


def second_pass(scene_uid):
    return Path(os.environ.get('TRACK2_ZOOM_OUTPUTS', ROOT / 'outputs/zoom')) / scene_uid


def predict(scene):
    """Accept RGBScene and return {instance_id: world-space Trimesh} from the second pass."""
    from baselines.mesh_output import load_textured_meshes
    manifest = second_pass(scene.scene_uid) / 'evaluation/mesh_manifest.json'
    return {entry['instance_id']: mesh for entry, mesh in load_textured_meshes(manifest)}


def predict_refined(scene):
    """Second pass meshes followed by the solid repair and table plane steps, for comparison on Val."""
    from methods import solid
    return solid.refine_folder(second_pass(scene.scene_uid), scene.scene_uid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', required=True)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/scenes')
    parser.add_argument('--first-pass', type=Path, default=ROOT / 'outputs/baseline')
    parser.add_argument('--zoom-root', type=Path, default=ROOT / 'data/zoom')
    args = parser.parse_args()
    print('ZOOM_PREPARED', json.dumps(prepare(args.scene, args.data_root, args.first_pass, args.zoom_root)))


if __name__ == '__main__':
    main()
