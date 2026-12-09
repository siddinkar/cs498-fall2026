"""Count found, missed and extra objects at the fused box level for each fusion variant, before any mesh is generated."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import survey


def scene_rows(run, truth):
    """Match the fused boxes of one run to the true boxes with the scorer's own matching."""
    from evaluation.portable_metric import match_instances
    listing = json.loads((run / 'objects.json').read_text())
    pred = [dict(id=row['object_id'], bounds=np.asarray(row['bbox_world'], float)) for row in listing['objects']]
    gt = [dict(id=o['id'], bounds=o['bounds']) for o in truth['objects']]
    match = match_instances(gt, pred, {1})
    found = {g for g, _ in match['foreground_pairs']}
    rows = []
    for obj in truth['objects']:
        if obj['id'] == 1:
            continue
        rows.append(dict(found=obj['id'] in found, size_cm=100 * float((obj['bounds'][1] - obj['bounds'][0]).max()),
                         place=survey.place_of(obj, truth['objects'])))
    support = json.loads((run / 'track_support.json').read_text())
    return dict(rows=rows, tp=match['tp'], fp=match['fp'], fn=match['fn'], f1=match['instance_f1'],
                table=bool(match['support_complete']), objects=len(pred), raw_tracks=len(support['tracks']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview', default='outputs/preview')
    parser.add_argument('--truth', default='outputs/baseline')
    parser.add_argument('--split', default='val')
    args = parser.parse_args()
    truths = {}
    print(f"{'variant':<16} scenes  found missed extra  mean F1  tables  objects/scene | found by size: <7cm  7-12cm  >12cm | by place: table  inside  stacked")
    for folder in sorted(Path(args.preview).iterdir()):
        results = []
        for scene in sorted(folder.glob(f'{args.split}_scene_*')):
            run = scene / 'intermediates/perception'
            if not (run / 'objects.json').is_file():
                continue
            if scene.name not in truths:
                truths[scene.name] = survey.load_truth(Path(args.truth) / scene.name)
            if truths[scene.name] is None:
                continue
            results.append(scene_rows(run, truths[scene.name]))
        if not results:
            continue
        rows = [row for r in results for row in r['rows']]

        def share(keep):
            part = [row for row in rows if keep(row)]
            return f"{sum(row['found'] for row in part):>2}/{len(part):<2}"

        print(f"{folder.name:<16} {len(results):>6}  {sum(r['tp'] for r in results):>5} {sum(r['fn'] for r in results):>6} {sum(r['fp'] for r in results):>5}"
              f"  {100 * np.mean([r['f1'] for r in results]):>7.1f}  {sum(r['table'] for r in results):>3}/{len(results):<2}  {np.mean([r['objects'] for r in results]):>13.1f} |"
              f"               {share(lambda r: r['size_cm'] < 7)}   {share(lambda r: 7 <= r['size_cm'] < 12)}   {share(lambda r: r['size_cm'] >= 12)} |"
              f"           {share(lambda r: r['place'] == 'on table')}   {share(lambda r: r['place'] == 'inside')}   {share(lambda r: r['place'] == 'stacked')}")
    print('FUSION_RECALL_DONE')


if __name__ == '__main__':
    main()
