"""Second detector pass on enlarged tiles of every frame, added to the proposals of the baseline run."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

STORE = 'tiles'
SETTINGS = {'tile_grid': 2, 'tile_size': 320, 'tile_tasks': ['<OD>', '<REGION_PROPOSAL>'],
            'edge_margin_px': 3, 'maximum_tile_share': 0.5}


def proposal_settings(baseline_settings):
    """Proposal section of the run config once the tile pass is added."""
    return dict(baseline_settings, tiles=SETTINGS)


def tile_windows(width, height, cfg=SETTINGS):
    """Square windows that cover the frame with overlap, each as x0, y0, x1, y1."""
    size, grid = cfg['tile_size'], cfg['tile_grid']
    xs = np.linspace(0, width - size, grid).round().astype(int)
    ys = np.linspace(0, height - size, grid).round().astype(int)
    return [(int(x), int(y), int(x) + size, int(y) + size) for y in ys for x in xs]


def tile_boxes(image, run_tasks, cfg=SETTINGS):
    """Boxes the detector finds on the enlarged tiles, in full frame pixels."""
    size, margin = cfg['tile_size'], cfg['edge_margin_px']
    found = []
    for x0, y0, x1, y1 in tile_windows(image.width, image.height, cfg):
        results = run_tasks(image.crop((x0, y0, x1, y1)), cfg['tile_tasks'])
        for task in cfg['tile_tasks']:
            for box, label in results[task]:
                box = np.asarray(box, float)
                if np.any(box[2:] - box[:2] < 2):
                    continue
                # a box on an inner tile edge is a cut object, and the overlapping neighbour tile sees it whole
                cut = ((box[0] <= margin and x0 > 0) or (box[1] <= margin and y0 > 0)
                       or (box[2] >= size - 1 - margin and x1 < image.width)
                       or (box[3] >= size - 1 - margin and y1 < image.height))
                # tiles are there for small objects, the full frame pass already covers large ones
                large = float(np.prod(box[2:] - box[:2])) > cfg['maximum_tile_share'] * size * size
                if cut or large:
                    continue
                found.append({'source': 'tile ' + task, 'label': label.strip() or 'unknown',
                              'bbox_xyxy': (box + [x0, y0, x0, y0]).tolist()})
    return found


def florence_runner(florence, processor, cfg, half=True):
    """Function that runs detector tasks on one image and returns boxes with labels per task."""
    from baselines.pi3x_fusion.proposals import cached_image_encoding
    device = next(florence.parameters()).device

    def run_tasks(image, tasks):
        found = {}
        with cached_image_encoding(florence):
            for task in tasks:
                inputs = processor(text=task, images=image, return_tensors='pt').to(device)
                if half:
                    inputs['pixel_values'] = inputs['pixel_values'].half()
                tokens = florence.generate(**inputs, max_new_tokens=cfg['max_new_tokens'],
                                           num_beams=cfg['num_beams'], do_sample=False)
                response = processor.batch_decode(tokens, skip_special_tokens=False)[0]
                parsed = processor.post_process_generation(response, task=task, image_size=image.size)[task]
                boxes = parsed.get('bboxes', [])
                found[task] = list(zip(boxes, parsed.get('labels') or ['unknown'] * len(boxes)))
        return found
    return run_tasks


def new_boxes(candidates, existing, threshold):
    """Candidates that do not repeat an existing box or an earlier candidate."""
    from baselines.pi3x_fusion.proposals import box_iou
    kept, seen = [], [np.asarray(box, float) for box in existing]
    for candidate in candidates:
        box = np.asarray(candidate['bbox_xyxy'], float)
        if any(box_iou(box, old) >= threshold for old in seen):
            continue
        kept.append(candidate)
        seen.append(box)
    return kept


def store_run(scene_uid):
    return ROOT / 'outputs' / STORE / scene_uid / 'intermediates/perception'


def augment(scene_uid):
    """Write a proposal folder holding the baseline proposals plus the tile proposals. Needs a GPU."""
    import torch
    from PIL import Image
    from baselines.pi3x_fusion.common import read_json, read_masks, sha256, write_json, write_masks
    from baselines.pi3x_fusion import proposals as stage
    source = ROOT / 'outputs/baseline' / scene_uid / 'intermediates/perception'
    run = store_run(scene_uid)
    out = run / 'proposals'
    if (out / 'summary.json').is_file():
        return run
    (run / 'input').mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)
    config = read_json(source / 'config.json')
    cfg = proposal_settings(config['proposals'])
    config['proposals'] = cfg
    write_json(run / 'config.json', config)
    for item in ('frames.json', 'cameras.npz'):
        shutil.copyfile(source / 'input' / item, run / 'input' / item)
    if not (run / 'rgbd').exists():
        (run / 'rgbd').symlink_to(source / 'rgbd', target_is_directory=True)
    # the same signature the proposal stage writes, so a later run accepts this folder as finished
    write_json(out / 'settings.json', {'settings': cfg, 'source_sha256': sha256(stage.__file__),
                                       'loading_sha256': sha256(Path(stage.__file__).parents[1] / 'loading.py')})
    start = time.monotonic()
    torch.set_num_threads(4)
    florence, processor, sam = stage.load_models(cfg)
    run_tasks = florence_runner(florence, processor, cfg)
    frames = read_json(run / 'input/frames.json')['frames']
    total_before = total_added = 0
    with torch.inference_mode():
        for frame in frames:
            name = f"frame_{frame['frame_index']:04d}"
            saved, masks_path = out / (name + '.json'), out / (name + '.npz')
            if saved.exists() and masks_path.exists():
                continue
            record = read_json(source / 'proposals' / (name + '.json'))
            masks = list(read_masks(source / 'proposals' / record['mask_file']))
            kept = list(record['objects'])
            before = len(kept)
            image = Image.open(frame['rgb_path']).convert('RGB')
            rgb = np.asarray(image)
            candidates = new_boxes(tile_boxes(image, run_tasks), [x['bbox_xyxy'] for x in kept], cfg['box_dedup_iou'])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                sam.set_image(rgb)
                for candidate in candidates:
                    proposed, quality, _ = sam.predict(box=np.asarray(candidate['bbox_xyxy']), multimask_output=True)
                    best = int(np.argmax(quality))
                    mask = proposed[best].astype(bool)
                    count = int(mask.sum())
                    if count < cfg['min_mask_pixels'] or count > cfg['max_mask_fraction'] * mask.size:
                        continue
                    if any(stage.mask_iou(mask, old) >= cfg['mask_dedup_iou'] for old in masks):
                        continue
                    candidate.update(proposal_id=len(kept), sam_quality=float(quality[best]), mask_pixels=count)
                    kept.append(candidate)
                    masks.append(mask)
            write_masks(masks_path, masks if masks else np.empty((0, rgb.shape[0], rgb.shape[1]), bool))
            write_json(saved, dict(record, objects=kept, mask_file=masks_path.name))
            total_before += before
            total_added += len(kept) - before
            print(f'TILES {name} boxes={len(candidates)} added={len(kept) - before} total={len(kept)}', flush=True)
    write_json(out / 'summary.json', {'frames': len(frames), 'baseline_proposals': total_before,
                                      'tile_proposals': total_added, 'seconds': time.monotonic() - start,
                                      'tiles': SETTINGS, 'input_contract': 'RGB only, no GT object labels or masks'})
    print(f'TILES_DONE {scene_uid} baseline={total_before} added={total_added} seconds={time.monotonic() - start:.0f}', flush=True)
    return run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', required=True)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.worker:
        augment(args.scene)
        return
    # the detector lives in the perception environment, so the work runs under that interpreter
    from baselines.pi3x_fusion.common import environment
    config = json.loads((ROOT / 'outputs/baseline/perception_config.json').read_text())
    env = environment()
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + env['PYTHONPATH']
    python = Path(config['python'])
    subprocess.run([str(python if python.is_absolute() else ROOT / python), '-m', 'methods.tiles', '--scene', args.scene, '--worker'], cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    main()
