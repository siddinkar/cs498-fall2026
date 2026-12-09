"""Run the pipeline with changed fusion settings, reusing saved depth and proposals."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

# each variant overrides keys of the fusion section, everything else stays as in the baseline
# proposals_from names the folder under outputs/ whose saved proposals are used, the baseline run by default
VARIANTS = {
    'base': {},
    'f24': {'minimum_track_fraction': 0.125},
    'f12': {'minimum_track_fraction': 0.0625},
    'free': {'label_free': True, 'merge_box_iou': 0.3},
    'free_f24': {'label_free': True, 'merge_box_iou': 0.3, 'minimum_track_fraction': 0.125},
    'free_f12': {'label_free': True, 'merge_box_iou': 0.3, 'minimum_track_fraction': 0.0625},
    'free_size_f24': {'label_free': True, 'merge_box_iou': 0.3, 'size_ratio_gate': 2.5, 'minimum_track_fraction': 0.125},
    'free_size_f12': {'label_free': True, 'merge_box_iou': 0.3, 'size_ratio_gate': 2.5, 'minimum_track_fraction': 0.0625},
    'size_f24': {'size_ratio_gate': 2.5, 'minimum_track_fraction': 0.125},
    'size_f12': {'size_ratio_gate': 2.5, 'minimum_track_fraction': 0.0625},
    'free_size2_f12': {'label_free': True, 'merge_box_iou': 0.3, 'size_ratio_gate': 2.0, 'minimum_track_fraction': 0.0625},
    'free_size3_f12': {'label_free': True, 'merge_box_iou': 0.3, 'size_ratio_gate': 3.0, 'minimum_track_fraction': 0.0625},
    'free_size_f8': {'label_free': True, 'merge_box_iou': 0.3, 'size_ratio_gate': 2.5, 'minimum_track_fraction': 0.04},
    'free_size_f6': {'label_free': True, 'merge_box_iou': 0.3, 'size_ratio_gate': 2.5, 'minimum_track_fraction': 0.03},
    'tiles_free_size_f12': {'proposals_from': 'tiles', 'label_free': True, 'merge_box_iou': 0.3, 'size_ratio_gate': 2.5, 'minimum_track_fraction': 0.0625},
}


def first_pass(scene_uid, name='base'):
    store = VARIANTS[name].get('proposals_from', 'baseline')
    return ROOT / 'outputs' / store / scene_uid / 'intermediates/perception'


def variant_config(name):
    config = json.loads((ROOT / 'outputs/baseline/perception_config.json').read_text())
    settings = dict(VARIANTS[name])
    if settings.pop('proposals_from', 'baseline') == 'tiles':
        from methods import tiles
        config['proposals'] = tiles.proposal_settings(config['proposals'])
    config['fusion'] = dict(config['fusion'], **settings)
    return config


def environment():
    from baselines.pi3x_fusion.common import environment as stage_environment
    return stage_environment()


def preview(name, scene_uid):
    """Fusion only, on CPU, in a folder of its own. Returns the run folder."""
    source = first_pass(scene_uid, name)
    run = ROOT / 'outputs/preview' / name / scene_uid / 'intermediates/perception'
    if (run / 'objects.json').is_file():
        return run
    (run / 'input').mkdir(parents=True, exist_ok=True)
    config = variant_config(name)
    (run / 'config.json').write_text(json.dumps(config, indent=2))
    for item in ('frames.json', 'cameras.npz'):
        shutil.copyfile(source / 'input' / item, run / 'input' / item)
    for folder in ('rgbd', 'proposals'):
        link = run / folder
        if not link.exists():
            link.symlink_to(source / folder, target_is_directory=True)
    (run / 'logs').mkdir(exist_ok=True)
    with (run / 'logs/fuse.log').open('w') as log:
        subprocess.run([config['python'], '-m', 'baselines.pi3x_fusion.fuse', '--run-dir', str(run)],
                       cwd=ROOT, env=environment(), stdout=log, stderr=subprocess.STDOUT, check=True)
    return run


def full(name, scene_uid):
    """Fusion and mesh generation for one scene, with depth and proposals taken from a saved run."""
    from track2_io import scene_path, validate_scene
    data_root = ROOT / 'data/scenes'
    output_root = ROOT / 'outputs'
    config_path = output_root / name / 'perception_config.json'
    config = variant_config(name)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Variant settings changed; choose another name')
    config_path.write_text(json.dumps(config, indent=2))
    relative = scene_path(data_root, scene_uid).relative_to(data_root.resolve()).as_posix()
    command = [config['python'], str(ROOT / 'scripts/baseline/run.py'), '--config', str(config_path),
               '--scene', relative, '--algorithm-name', name, '--output-root', str(output_root),
               '--reuse-stages-from', str(first_pass(scene_uid, name)), '--fire3d-stage', 'infer']
    subprocess.run(command, cwd=ROOT, env=dict(os.environ), check=True)
    manifest = output_root / name / scene_uid / 'evaluation/mesh_manifest.json'
    validate_scene(manifest, data_root)
    return manifest


def predict(scene):
    """Accept RGBScene and return {instance_id: world-space Trimesh} of the variant named in TRACK2_VARIANT."""
    from baselines.mesh_output import load_textured_meshes
    name = os.environ['TRACK2_VARIANT']
    manifest = ROOT / 'outputs' / name / scene.scene_uid / 'evaluation/mesh_manifest.json'
    if not manifest.is_file():
        full(name, scene.scene_uid)
    return {entry['instance_id']: mesh for entry, mesh in load_textured_meshes(manifest)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['preview', 'full'])
    parser.add_argument('--name', required=True, choices=sorted(VARIANTS))
    parser.add_argument('--scene', required=True)
    args = parser.parse_args()
    if args.mode == 'preview':
        print('PREVIEW_DONE', args.name, args.scene, preview(args.name, args.scene))
    else:
        print('VARIANT_DONE', args.name, args.scene, full(args.name, args.scene))


if __name__ == '__main__':
    main()
