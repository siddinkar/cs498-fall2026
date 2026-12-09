"""Survey every finished scene of a method: where each true object is lost, whether meshes are solid, and what repair changes."""
import argparse
import base64
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

HIT_IOU = 0.3
FEW_FRAMES = 10


def find(scene_dir, name):
    hits = sorted(scene_dir.rglob(name))
    return hits[0] if hits else None


def read(path):
    return json.loads(Path(path).read_text()) if path and Path(path).is_file() else None


def array(record, dtype, width=3):
    return np.frombuffer(base64.b64decode(record['data']), dtype=dtype).reshape(-1, width).copy()


def box_iou(a, b):
    inter = np.maximum(0, np.minimum(a[1], b[1]) - np.maximum(a[0], b[0])).prod()
    union = (a[1] - a[0]).prod() + (b[1] - b[0]).prod() - inter
    return float(inter / union) if union > 0 else 0.0


def load_truth(scene_dir):
    """True boxes, sample points and voxels, taken from the files the scorer saved for this scene."""
    base = scene_dir / 'evaluation/reports/evaluation/default/gt_renders'
    feats, receipt = read(base / 'features_v3/features.json'), read(base / 'receipt.json')
    if not feats or not receipt:
        return None
    rows = []
    for o in feats['objects']:
        rows.append(dict(id=o['id'], bounds=array(o['bounds'], '<f8').reshape(2, 3), points=array(o['points'], '<f4'),
                         collision=dict(status=o['collision']['status'], occupied=array(o['collision']['occupied'], '<i4', 4),
                                        core=array(o['collision']['core'], '<i4', 4))))
    return dict(objects=rows, scene_points=array(feats['scene_points'], '<f4'), floor_z=float(receipt['floor_z']))


def project_box(bounds, K, world_to_camera, size):
    """Image box of a world box in one frame, or None when it is behind the camera or mostly out of view."""
    corners = np.array([[bounds[i][0], bounds[j][1], bounds[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    cam = corners @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    if cam[:, 2].min() <= 0.05:
        return None
    uv = cam @ K.T
    uv = uv[:, :2] / uv[:, 2:]
    lo, hi = uv.min(0), uv.max(0)
    clo, chi = np.clip(lo, 0, size - 1), np.clip(hi, 0, size - 1)
    full, seen = (hi - lo).prod(), np.maximum(chi - clo, 0).prod()
    if full <= 0 or seen < 0.5 * full:
        return None
    return np.r_[clo, chi]


def iou_2d(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def place_of(obj, objects):
    """Where a true object sits: on the table, inside another object's box, or stacked on something."""
    table = next(o for o in objects if o['id'] == 1)
    lo, hi = obj['bounds']
    for other in objects:
        if other['id'] in (1, obj['id']):
            continue
        inter = np.maximum(0, np.minimum(hi, other['bounds'][1]) - np.maximum(lo, other['bounds'][0])).prod()
        if inter / max((hi - lo).prod(), 1e-12) > 0.5:
            return 'inside'
    return 'stacked' if lo[2] - table['bounds'][1][2] > 0.03 else 'on table'


def funnel(scene_dir, truth, predicted, pairs, fused):
    """Follow each true object through proposals, linking and fusion, and name the step that lost it."""
    cameras_path = scene_dir / 'evaluation/inputs/cameras.npz'
    frames = sorted(scene_dir.rglob('proposals/frame_*.json'))
    association = read(find(scene_dir, 'association.json'))
    support = read(find(scene_dir, 'track_support.json'))
    skipped = read(find(scene_dir, 'skipped_objects.json')) or {'objects': []}
    if not cameras_path.is_file() or not frames or not association:
        return None
    with np.load(cameras_path) as cams:
        K, w2c, size = cams['K'].astype(float), cams['world_to_camera_cv'].astype(float), cams['image_size_wh'].astype(float)
        frame_row = {int(f): i for i, f in enumerate(cams['frame_indices'])}
    proposals = {}
    for path in frames:
        record = json.loads(path.read_text())
        proposals[int(record['frame_index'])] = [(p['proposal_id'], p['label'], p['bbox_xyxy']) for p in record['objects']]
    linked = {int(f['frame_index']): f for f in association['frames']}
    track_frames = {t['raw_track_id']: t['distinct_frames'] for t in support['tracks']} if support else {}
    gone = {}
    for row in skipped['objects']:
        gone[row['object_id']] = ('merged', row['merged_into']) if 'merged_into' in row else ('few_points', None)
    matched = dict(pairs)
    owner_of_pred = {p: g for g, p in pairs}
    rows = []
    for obj in truth['objects']:
        if obj['id'] == 1:
            continue
        hits, widths, labels, where, tracks = 0, [], Counter(), Counter(), Counter()
        for index, items in proposals.items():
            if index not in frame_row:
                continue
            box = project_box(obj['bounds'], K, w2c[frame_row[index]], size)
            if box is None:
                continue
            widths.append(max(box[2] - box[0], box[3] - box[1]))
            scored = [(iou_2d(box, b), pid, label) for pid, label, b in items]
            best = max(scored, default=(0.0, None, None))
            if best[0] < HIT_IOU:
                continue
            hits += 1
            labels[best[2]] += 1
            link = linked.get(index, {})
            target = link.get('proposal_to_object', {}).get(str(best[1]))
            track = link.get('proposal_to_track', {}).get(str(best[1]))
            if target is None:
                where['no_depth'] += 1
            elif int(target) == 0:
                where['short_track'] += 1
                tracks[int(track)] += 1
            else:
                target = int(target)
                if target in gone and gone[target][0] == 'merged':
                    target = int(gone[target][1])
                where[target] += 1
        size_cm = 100 * float((obj['bounds'][1] - obj['bounds'][0]).max())
        best_iou, best_pred = max(((box_iou(obj['bounds'], b), k) for k, b in predicted.items()), default=(0.0, None))
        fused_iou = max((box_iou(obj['bounds'], b) for b in fused.values()), default=0.0)
        top = where.most_common(1)[0][0] if where else None
        if obj['id'] in matched:
            verdict = 'found'
        elif hits < FEW_FRAMES:
            verdict = 'never proposed'
        elif top == 'no_depth':
            verdict = 'no depth points'
        elif top == 'short_track':
            verdict = 'too few frames' if hits < 48 else 'track split'
        elif top in gone:
            verdict = 'too few fused points'
        elif top in owner_of_pred:
            verdict = 'absorbed'
        else:
            verdict = 'built, box off'
        longest = max((track_frames.get(t, 0) for t in tracks), default=0)
        rows.append(dict(id=obj['id'], size_cm=size_cm, place=place_of(obj, truth['objects']), pixels=float(np.median(widths)) if widths else 0.0,
                         visible=len(widths), hits=hits, label=labels.most_common(1)[0][0] if labels else '-',
                         where={str(k): v for k, v in where.most_common(3)}, split_tracks=len(tracks), longest_track=longest,
                         best_iou=best_iou, best_pred=best_pred, fused_iou=fused_iou, verdict=verdict))
    return rows


def solid_stats(meshes):
    """Run the scorer's own solid test on each mesh."""
    from evaluation.local_geometry import _solid_components
    out = {}
    for key, mesh in meshes.items():
        _, info = _solid_components(dict(vertices=np.asarray(mesh.vertices, float), faces=np.asarray(mesh.faces)))
        out[key] = (info.get('component_count', 0), info.get('convex_fallback_count', 0), bool(info.get('invalid_collision_solid', False)))
    return out


def repair(mesh):
    """Close the mesh with the repair step of the method."""
    import trimesh
    from methods.repair import close_mesh
    vertices, faces = close_mesh(mesh.vertices, mesh.faces)
    return trimesh.Trimesh(vertices, faces, process=False)


def numeric_score(truth, meshes):
    """The four score groups that need no rendering, computed with the scorer's own functions."""
    from evaluation.local_features import voxelize
    from evaluation.local_geometry import sample_surface, union_samples
    from evaluation.portable_metric import PROTOCOL, collision_free, geometry_metrics, match_instances, stable_seed
    rows = [dict(id=k, vertices=np.asarray(m.vertices, float), faces=np.asarray(m.faces)) for k, m in sorted(meshes.items())]
    pred = []
    for row in rows:
        points = sample_surface(row['vertices'], row['faces'], PROTOCOL['object_points'], stable_seed('object'))
        pred.append(dict(id=row['id'], bounds=np.array([row['vertices'].min(0), row['vertices'].max(0)]),
                         points=points.astype('<f4'), collision=voxelize(row, points)))
    scene_points = union_samples(rows, PROTOCOL['scene_points'])[0].astype('<f4')
    gt = truth['objects']
    match = match_instances(gt, pred, {1})
    diagonal = float(np.linalg.norm(np.max([r['bounds'][1] for r in gt], 0) - np.min([r['bounds'][0] for r in gt], 0)))
    scene = geometry_metrics(truth['scene_points'], scene_points, diagonal)
    by_gt, by_pred = {r['id']: r for r in gt}, {r['id']: r for r in pred}
    per_object = [geometry_metrics(by_gt[g]['points'], by_pred[p]['points'],
                                   float(np.linalg.norm(by_gt[g]['bounds'][1] - by_gt[g]['bounds'][0])))['score'] for g, p in match['pairs']]
    hits = collision_free(pred, truth['floor_z'])
    ready = all(r['collision']['status'] == 'complete' for r in pred)
    free = sum(p not in hits['nonfree_ids'] for _, p in match['foreground_pairs'])
    groups = dict(matching=match['instance_f1'], scene_geometry=scene['score'],
                  object_geometry=match['recall'] * float(np.mean(per_object)) if per_object else 0.0,
                  collision_free=free / match['gt_objects'] if match['gt_objects'] and match['support_complete'] and ready else 0.0)
    groups['partial'] = 0.2 * groups['matching'] + 0.2 * groups['scene_geometry'] + 0.2 * groups['object_geometry'] + 0.1 * groups['collision_free']
    groups['colliding_pairs'] = len(hits['collisions'])
    groups['table_matched'] = bool(match['support_complete'])
    return groups


def stage_seconds(scene_dir):
    """Run time of each stage, from the timing files the stages saved."""
    times = {}
    for name in ('rgbd', 'proposals'):
        summary = read(next(iter(sorted(scene_dir.rglob(name + '/summary.json'))), None))
        if summary and 'seconds' in summary:
            times[name] = summary['seconds']
    listing = read(find(scene_dir, 'objects.json'))
    if listing and 'seconds' in listing:
        times['fusion'] = listing['seconds']
    for path in sorted(scene_dir.rglob('*.json')):
        if 'profil' in path.name or path.name == 'pipeline.json':
            record = read(path) or {}
            for key, value in (record.get('stages_seconds') or {}).items():
                if isinstance(value, (int, float)):
                    times['profile ' + key] = value
    return times


def survey_scene(job):
    scene_dir, do_repair = job
    from baselines.mesh_output import load_textured_meshes
    from evaluation.portable_metric import match_instances
    out = dict(scene=scene_dir.name, errors=[])
    manifest_path = scene_dir / 'evaluation/mesh_manifest.json'
    manifest = read(manifest_path)
    predicted = {row['instance_id']: np.asarray(row['bbox_dataset_world_m'], float) for row in manifest['meshes']}
    out['categories'] = [row.get('category', '?') for row in manifest['meshes']]
    support = read(find(scene_dir, 'track_support.json'))
    if support:
        out['tracks'] = [(t['distinct_frames'], t['family'], bool(t['selected_for_fusion'])) for t in support['tracks']]
    try:
        meshes = {entry['instance_id']: mesh for entry, mesh in load_textured_meshes(manifest_path)}
        out['solid'] = solid_stats(meshes)
        out['faces'] = {key: len(mesh.faces) for key, mesh in meshes.items()}
    except Exception as error:
        meshes = None
        out['errors'].append(f'mesh load: {error!r}')
    out['seconds'] = stage_seconds(scene_dir)
    truth = load_truth(scene_dir)
    out['metrics'] = (read(scene_dir / 'evaluation/reports/evaluation/default/metrics.json') or {}).get('groups')
    if truth:
        gt = [dict(id=o['id'], bounds=o['bounds']) for o in truth['objects']]
        pred = [dict(id=k, bounds=b) for k, b in sorted(predicted.items())]
        match = match_instances(gt, pred, {1})
        out['match'] = dict(tp=match['tp'], fp=match['fp'], fn=match['fn'], table=bool(match['support_complete']))
        try:
            listing = read(find(scene_dir, 'objects.json')) or {'objects': []}
            fused = {row['object_id']: np.asarray(row['bbox_world'], float) for row in listing['objects']}
            out['funnel'] = funnel(scene_dir, truth, predicted, match['pairs'], fused)
            table = next(o['bounds'] for o in truth['objects'] if o['id'] == 1)
            overlap, key = max(((box_iou(table, b), k) for k, b in predicted.items()), default=(0.0, None))
            out['table'] = dict(overlap=overlap, true_cm=(100 * (table[1] - table[0])).round(0).tolist(),
                                mesh_cm=(100 * (predicted[key][1] - predicted[key][0])).round(0).tolist() if key else None,
                                fused_cm=(100 * (fused[key][1] - fused[key][0])).round(0).tolist() if key in fused else None,
                                mesh_bottom_m=round(float(predicted[key][0][2]), 3) if key else None, true_bottom_m=round(float(table[0][2]), 3))
        except Exception as error:
            out['errors'].append(f'funnel: {error!r}')
    if do_repair and meshes:
        try:
            start = time.time()
            fixed = {key: repair(mesh) for key, mesh in meshes.items()}
            out['repair_seconds'] = time.time() - start
            out['repaired_solid'] = solid_stats(fixed)
            out['shift_mm'] = {k: 1000 * float(np.abs(np.asarray(fixed[k].bounds) - np.asarray(meshes[k].bounds)).max()) for k in meshes}
            out['bounds_shift_mm'] = max(out['shift_mm'].values())
            if truth:
                out['variants'] = {'baseline': numeric_score(truth, meshes), 'repaired': numeric_score(truth, fixed)}
                try:
                    from methods import placement
                    records, points = placement.load_fusion(scene_dir)
                    steps = dict(fragments=False, flatten=True, rest=True, duplicates=False, separate=False)
                    placed, _ = placement.refine(fixed, records, points, steps=steps, log=lambda *_: None)
                    out['variants']['repaired+plane'] = numeric_score(truth, placed)
                    steps['duplicates'] = True
                    placed, _ = placement.refine(fixed, records, points, steps=steps, log=lambda *_: None)
                    out['variants']['repaired+plane+dedup'] = numeric_score(truth, placed)
                except Exception as error:
                    out['errors'].append(f'placement variants: {error!r}')
        except Exception as error:
            out['errors'].append(f'repair: {error!r}')
    return out


def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else float('nan')


def report(results, detail):
    if detail:
        for r in results:
            print(f"\n{r['scene']}  objects {len(r['categories'])}  {r.get('match', '')}")
            if r.get('table'):
                print(f"   table  {r['table']}")
            if r.get('solid'):
                print('   meshes ' + '  '.join(f"{k}:{r['categories'][i] if i < len(r['categories']) else '?'} pieces {s[0]}{' INVALID' if s[2] else ''}"
                                               + (f" shift {r['shift_mm'][k]:.0f} mm" if r.get('shift_mm') and r['shift_mm'][k] > 5 else '')
                                               for i, (k, s) in enumerate(sorted(r['solid'].items()))))
            for row in r.get('funnel') or []:
                print(f"   true {row['id']:>2}  {row['size_cm']:5.1f} cm  {row['place']:<8}  {row['pixels']:5.1f} px  "
                      f"proposed {row['hits']:>3} of {row['visible']:>3}  as {row['label'][:14]:<14}  went {row['where']}  "
                      f"split {row['split_tracks']} longest {row['longest_track']}  box overlap mesh {row['best_iou']:.2f} fused {row['fused_iou']:.2f}  -> {row['verdict']}")
            for error in r['errors']:
                print('   ERROR', error)

    print('\nSUMMARY')
    print(f'scenes surveyed {len(results)}: ' + ', '.join(f"{k} {v}" for k, v in sorted(Counter(r['scene'].split('_')[0] for r in results).items())))

    print('\n[1] Are the meshes solid? All splits, no ground truth needed.')
    for split in ('dev', 'val', 'test'):
        stats = [s for r in results if r['scene'].startswith(split) for s in r.get('solid', {}).values()]
        if not stats:
            continue
        scenes = [r for r in results if r['scene'].startswith(split) and 'solid' in r]
        print(f"   {split:<4} meshes {len(stats):>4}  replaced by hull {sum(s[1] > 0 for s in stats):>4}  "
              f"median pieces {int(np.median([s[0] for s in stats])):>4}  at the 512 limit {sum(s[0] >= 512 for s in stats):>3}  "
              f"over the 512 limit {sum(s[2] for s in stats):>3}  scenes with a mesh over the limit {sum(any(s[2] for s in r['solid'].values()) for r in scenes)} of {len(scenes)}  scenes with any hull {sum(any(s[1] > 0 for s in r['solid'].values()) for r in scenes)} of {len(scenes)}")

    print('\n[2] What happens to each true object? Dev and Val scenes that have been scored.')
    for split in ('dev', 'val'):
        rows = [dict(row, scene=r['scene']) for r in results if r['scene'].startswith(split) for row in (r.get('funnel') or [])]
        if not rows:
            continue
        total = len(rows)
        print(f"   {split}: {total} true objects besides tables in {len({row['scene'] for row in rows})} scenes")
        for verdict, count in Counter(row['verdict'] for row in rows).most_common():
            print(f'      {verdict:<22} {count:>4}  {100 * count / total:5.1f}%')
        print('      by largest side:')
        for name, low, high in (('under 7 cm', 0, 7), ('7 to 12 cm', 7, 12), ('over 12 cm', 12, 1e9)):
            part = [row for row in rows if low <= row['size_cm'] < high]
            if part:
                print(f"         {name:<11} {len(part):>4} objects  found {100 * mean(row['verdict'] == 'found' for row in part):5.1f}%  "
                      f"median width {np.median([row['pixels'] for row in part]):5.1f} px  median frames proposed {int(np.median([row['hits'] for row in part])):>3}  "
                      f"lost as {dict(Counter(row['verdict'] for row in part if row['verdict'] != 'found').most_common(3))}")
        print('      by position:')
        for place in ('on table', 'inside', 'stacked'):
            part = [row for row in rows if row['place'] == place]
            if part:
                print(f"         {place:<11} {len(part):>4} objects  found {100 * mean(row['verdict'] == 'found' for row in part):5.1f}%  "
                      f"lost as {dict(Counter(row['verdict'] for row in part if row['verdict'] != 'found').most_common(3))}")
        missed = [row for row in rows if row['verdict'] != 'found']
        if missed:
            print(f"      missed objects: median frames proposed {int(np.median([row['hits'] for row in missed]))}, "
                  f"share with 48 or more frames proposed {100 * mean(row['hits'] >= 48 for row in missed):.1f}%, "
                  f"median best box overlap {np.median([row['best_iou'] for row in missed]):.2f}")
            off = [row for row in rows if row['verdict'] == 'built, box off']
            if off:
                print(f"      built, box off: median overlap of the mesh box {np.median([row['best_iou'] for row in off]):.2f}, "
                      f"of the fused point box {np.median([row['fused_iou'] for row in off]):.2f}, "
                      f"fused box would match in {sum(row['fused_iou'] >= 0.25 for row in off)} of {len(off)}")
            found = [row for row in rows if row['verdict'] == 'found']
            if found:
                print(f"      found objects: median overlap of the mesh box {np.median([row['best_iou'] for row in found]):.2f}, "
                      f"of the fused point box {np.median([row['fused_iou'] for row in found]):.2f}")
            print(f"      labels given to all true objects: {dict(Counter(row['label'] for row in rows).most_common(12))}")

    print('\n[3] Matching totals and table.')
    for split in ('dev', 'val'):
        part = [r for r in results if r['scene'].startswith(split) and 'match' in r]
        if part:
            print(f"   {split}: found {sum(r['match']['tp'] for r in part)}  missed {sum(r['match']['fn'] for r in part)}  "
                  f"extra {sum(r['match']['fp'] for r in part)}  table matched in {sum(r['match']['table'] for r in part)} of {len(part)} scenes")
    for split in ('dev', 'val', 'test'):
        part = [r for r in results if r['scene'].startswith(split)]
        if part:
            print(f"   {split}: meshes per scene {mean(len(r['categories']) for r in part):.1f}, scenes with a mesh labelled table "
                  f"{sum('table' in r['categories'] for r in part)} of {len(part)}, "
                  f"tracks dropped by the frame rule per scene {mean(sum(not t[2] and t[0] >= 12 for t in r.get('tracks', [])) for r in part):.1f}")

    for split in ('dev', 'val'):
        for r in results:
            if r['scene'].startswith(split) and r.get('table') and r['table']['overlap'] < 0.25:
                print(f"   table not matched in {r['scene']}: {r['table']}")
    keys = sorted({k for r in results for k in r.get('seconds', {})})
    if keys:
        print('\n[3b] Mean seconds per stage: ' + ', '.join(f"{k} {mean(r['seconds'][k] for r in results if k in r.get('seconds', {})):.0f}" for k in keys))
    with_variants = [r for r in results if r.get('variants')]
    if any('repaired_solid' in r for r in results):
        print('\n[4] Does repair close every mesh? All splits.')
        for split in ('dev', 'val', 'test'):
            part = [r for r in results if r['scene'].startswith(split) and 'repaired_solid' in r]
            stats = [s for r in part for s in r['repaired_solid'].values()]
            if stats:
                print(f"   {split:<4} meshes {len(stats):>4}  still replaced by hull {sum(s[1] > 0 for s in stats):>3}  more than one piece {sum(s[0] > 1 for s in stats):>3}  "
                      f"largest bounds change {max(r['bounds_shift_mm'] for r in part):.2f} mm  seconds per scene {mean(r['repair_seconds'] for r in part):.1f}")
    if with_variants:
        print('\n[5] Score groups without rendering, mean over scored scenes, out of 100. partial is out of 70.')
        for split in ('dev', 'val'):
            part = [r for r in with_variants if r['scene'].startswith(split)]
            if not part:
                continue
            print(f'   {split}: {len(part)} scenes')
            official = [r['metrics'] for r in part if r.get('metrics')]
            if official:
                print('      official scorer      ' + '  '.join(f"{k} {100 * mean(m[k] for m in official):5.1f}" for k in ('matching', 'scene_geometry', 'object_geometry', 'collision_free')))
            for name in ('baseline', 'repaired', 'repaired+plane', 'repaired+plane+dedup'):
                rows = [r['variants'][name] for r in part if name in r['variants']]
                if rows:
                    print(f'      {name:<20} ' + '  '.join(f"{k} {100 * mean(v[k] for v in rows):5.1f}" for k in ('matching', 'scene_geometry', 'object_geometry', 'collision_free', 'partial'))
                          + f"  colliding pairs per scene {mean(v['colliding_pairs'] for v in rows):.1f}  scenes {len(rows)}")
            better = sum(r['variants']['repaired']['partial'] > r['variants']['baseline']['partial'] + 1e-9 for r in part)
            worse = sum(r['variants']['repaired']['partial'] < r['variants']['baseline']['partial'] - 1e-9 for r in part)
            print(f'      repaired against baseline, scene by scene: better in {better}, worse in {worse}, equal in {len(part) - better - worse}')
    errors = [(r['scene'], e) for r in results for e in r['errors']]
    if errors:
        print('\nERRORS')
        for scene, error in errors:
            print(f'   {scene}: {error}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', default='outputs/baseline')
    parser.add_argument('--scenes', nargs='*')
    parser.add_argument('--repair', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()
    root = Path(args.predictions)
    scenes = [p.parent.parent for p in sorted(root.glob('*/evaluation/mesh_manifest.json'))]
    if args.scenes:
        scenes = [s for s in scenes if s.name in set(args.scenes)]
    jobs = [(scene, args.repair) for scene in scenes]
    if args.workers > 1 and len(jobs) > 1:
        with Pool(args.workers) as pool:
            results = pool.map(survey_scene, jobs, chunksize=1)
    else:
        results = [survey_scene(job) for job in jobs]
    report(results, not args.quiet)


if __name__ == '__main__':
    main()
