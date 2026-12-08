"""Print what each baseline stage did for finished scenes, read from the files it saved."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np


def find(scene_dir, name):
    """Return the first file with this name under the scene folder, or None."""
    hits = sorted(scene_dir.rglob(name))
    return hits[0] if hits else None


def load(scene_dir, name):
    path = find(scene_dir, name)
    return json.loads(path.read_text()) if path else None


def depth_report(scene_dir):
    """Spread of the per batch metric scale that stage 1 fitted from the camera centres."""
    batches = [json.loads(p.read_text()) for p in sorted(scene_dir.rglob('batch_*.json'))]
    scales = [b['scale_from_camera_centers'] for b in batches if 'scale_from_camera_centers' in b]
    errors = [b['anchor_center_rmse_m'] for b in batches if 'anchor_center_rmse_m' in b]
    if not scales:
        return None
    spread = (max(scales) - min(scales)) / (sum(scales) / len(scales))
    print(f'  depth     {len(scales)} batches, scale {min(scales):.4f} to {max(scales):.4f}, '
          f'spread {100 * spread:.1f}%, worst anchor error {1000 * max(errors):.1f} mm')
    return spread


def track_report(scene_dir):
    """Which tracks stage 3 kept, and which it dropped for too few frames."""
    support = load(scene_dir, 'track_support.json')
    if not support:
        return None
    need = support['minimum_distinct_frames']
    tracks = support['tracks']
    kept = [t for t in tracks if t['selected_for_fusion']]
    # a dropped track seen in at least 12 frames is a plausible real object
    near = [t for t in tracks if not t['selected_for_fusion'] and t['distinct_frames'] >= 12]
    families = sorted(t['family'] for t in kept)
    print(f'  tracks    {len(tracks)} raw, {len(kept)} kept at {need} frames or more, '
          f'{len(near)} dropped with 12 to {need - 1} frames')
    print(f'            kept families {families}')
    for t in sorted(near, key=lambda t: -t['distinct_frames']):
        top = max(t['label_votes'], key=t['label_votes'].get) if t['label_votes'] else 'none'
        print(f'            dropped track {t["raw_track_id"]}: {t["distinct_frames"]} frames, '
              f'family {t["family"]}, top label {top}')
    return dict(kept=len(kept), near=len(near), table='table' in families)


def object_report(scene_dir):
    """Objects removed after fusion and the objects that reached stage 4."""
    skipped = load(scene_dir, 'skipped_objects.json')
    objects = load(scene_dir, 'objects.json')
    if not objects:
        return None
    rows = skipped['objects'] if skipped else []
    merged = sum(1 for r in rows if r.get('stage') == 'nms_3d')
    print(f'  objects   {len(objects["objects"])} sent to completion, '
          f'{len(rows) - merged} removed for few points, {merged} merged by box overlap')
    for o in objects['objects']:
        low, high = o['bbox_world']
        size = [round(100 * (b - a), 1) for a, b in zip(low, high)]
        print(f'            obj {o["object_id"]:>2} {o["family"]:<8} {len(o["observed_frames"]):>3} frames, '
              f'{o["points"]:>7} points, size {size} cm, bottom z {low[2]:.3f} m')
    return len(objects['objects'])


def read_boxes(features_path):
    """Decode the world boxes the scorer cached, as {id: array of shape 2 by 3}."""
    boxes = {}
    for row in json.loads(features_path.read_text())['objects']:
        raw = base64.b64decode(row['bounds']['data'])
        boxes[row['id']] = np.frombuffer(raw, dtype='<f8').reshape(2, 3)
    return boxes


def box_iou(a, b):
    """Same axis aligned box overlap ratio the scorer uses for matching."""
    inter = np.maximum(0, np.minimum(a[1], b[1]) - np.maximum(a[0], b[0])).prod()
    union = (a[1] - a[0]).prod() + (b[1] - b[0]).prod() - inter
    return float(inter / union) if union > 0 else 0.0


def box_report(scene_dir):
    """For every true object, the predicted box that overlaps it most and by how much."""
    truth_path = next(iter(sorted(scene_dir.rglob('gt_renders/features_v3/features.json'))), None)
    guess_path = next(iter(sorted(scene_dir.rglob('pred_renders/features_v3/features.json'))), None)
    if not truth_path or not guess_path:
        return None
    truth, guess = read_boxes(truth_path), read_boxes(guess_path)
    near = 0
    print('  boxes     true id 1 is the table, a match needs overlap 0.25 or more')
    for gid, g in sorted(truth.items()):
        best = max(guess, key=lambda pid: box_iou(g, guess[pid]))
        iou = box_iou(g, guess[best])
        p = guess[best]
        shift = 1000 * (p.mean(0) - g.mean(0))
        g_size, p_size = 100 * (g[1] - g[0]), 100 * (p[1] - p[0])
        # an overlap between 0.05 and 0.25 means the object was found but placed or sized badly
        near += 0.05 <= iou < 0.25
        print(f'            true {gid:>3} size {np.round(g_size, 1)} cm, best predicted {best:>3} '
              f'size {np.round(p_size, 1)} cm, overlap {iou:.2f}, centre shift {np.round(shift)} mm, '
              f'bottom z true {g[0, 2]:.3f} predicted {p[0, 2]:.3f}')
    receipt = guess_path.with_name('receipt.json')
    if receipt.exists():
        for row in json.loads(receipt.read_text())['collision_diagnostics']:
            print(f'            predicted {row["id"]:>3} solid: {row["status"]}, '
                  f'{row.get("component_count", "?")} pieces, '
                  f'{row.get("convex_fallback_count", 0)} open pieces replaced by convex hulls')
    return near


def score_report(scene_dir):
    """Matching, per object geometry and collision evidence from the local scorer."""
    metrics = load(scene_dir, 'metrics.json')
    if not metrics or metrics.get('status') != 'complete':
        return None
    groups, match, collision = metrics['groups'], metrics['matching'], metrics['collision']
    print(f'  score     {metrics["final_score"]:.2f}   '
          + '  '.join(f'{k} {100 * v:.1f}' for k, v in groups.items()))
    print(f'  matching  {match["tp"]} matched, {match["fn"]} missed, {match["fp"]} extra, '
          f'of {match["gt_objects"]} true objects, table matched: {match["support_complete"]}')
    for row in metrics['object_geometry']:
        print(f'            true {row["gt_id"]:>3} with predicted {row["pred_id"]:>3}: '
              f'chamfer {1000 * row["cd_m"]:.1f} mm, F1 {row["f1"]:.2f}, score {row["score"]:.2f}')
    print(f'  collision {len(collision["collisions"])} colliding pairs, '
          f'predicted ids not collision free {collision["nonfree_ids"]}')
    for pair in collision['collisions']:
        print(f'            {pair["first"]} with {pair["second"]}')
    return dict(score=metrics['final_score'], table=match['support_complete'],
                missed=match['fn'], extra=match['fp'], pairs=len(collision['collisions']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True, help='for example outputs/baseline')
    parser.add_argument('--scenes', nargs='*', help='scene names, default is every scene folder found')
    args = parser.parse_args()
    names = args.scenes or sorted(p.name for p in args.predictions.iterdir() if '_scene_' in p.name)
    scored = []
    for name in names:
        scene_dir = args.predictions / name
        print(name)
        depth_report(scene_dir)
        track_report(scene_dir)
        object_report(scene_dir)
        box_report(scene_dir)
        row = score_report(scene_dir)
        if row:
            scored.append(row)
        print()
    if scored:
        n = len(scored)
        print(f'{n} scored scenes: mean score {sum(r["score"] for r in scored) / n:.2f}, '
              f'table matched in {sum(r["table"] for r in scored)}, '
              f'missed objects {sum(r["missed"] for r in scored)}, extra objects {sum(r["extra"] for r in scored)}, '
              f'scenes with a colliding pair {sum(r["pairs"] > 0 for r in scored)}')


if __name__ == '__main__':
    main()
