"""Sample, render, inspect and check static scenes using the existing fixed pair lists."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import math
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import yaml

from .cli import lock, output_sources, output_summary, summary, write_csv, write_text
from .lists import SOURCE_FIELDS, SPLITS, load, output_pair, read_csv
from .render import DETAIL_FIELDS, METADATA_FIELDS, generate_one, output_names, read_outputs, render_arrays, verify_waves
from .spatial import protocol, read_scenes, sample_scene, scene_summary, settings

PROJECT = Path(__file__).resolve().parents[1]


def rows_for(args, pairs, split):
    return pairs[split][:args.limit] if args.limit else pairs[split]


def require_config(root, conf):
    if yaml.safe_load((root / 'config.yaml').read_text(encoding='utf-8')) != conf:
        raise ValueError('Output configuration differs; use a new output directory')


def spatial_summary(root, spec, pairs):
    summaries = []
    for split in SPLITS:
        path = root / split / 'spatial.jsonl'
        if path.exists():
            # An independent smoke directory may intentionally contain only a prefix.
            with path.open(encoding='utf-8') as stream:
                count = sum(1 for _ in stream)
            scenes = read_scenes(path, pairs[split][:count], spec)
            if scenes:
                summaries.append(scene_summary(split, scenes))
    if summaries:
        write_csv(root / 'spatial_summary.csv', summaries, list(summaries[0]))


def sample_locked(args, spec, conf, sources, pairs):
    root = args.output_root
    require_config(root, conf)
    source_path = root / 'sources.csv'
    used = set(output_sources(root, sources)) if source_path.exists() else set()
    for split in args.splits:
        rows = rows_for(args, pairs, split)
        folder = root / split
        path = folder / 'spatial.jsonl'
        if path.exists():
            if not args.resume:
                raise ValueError('Existing spatial manifest; use --resume or a new output directory')
            read_scenes(path, rows, spec)
        else:
            if folder.exists() and any(folder.iterdir()):
                raise ValueError(f'Nonempty split has no spatial manifest: {folder}')
            scenes = [sample_scene(row, spec) for row in rows]
            folder.mkdir(parents=True, exist_ok=True)
            write_text(path, ''.join(json.dumps(s, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n' for s in scenes))
        used.update(r[k] for r in rows for k in ('source_1_id', 'source_2_id'))
        print(f'{split}: spatial manifest ready ({len(rows)} scenes)', flush=True)
    write_csv(source_path, [row for key, row in sources.items() if key in used], SOURCE_FIELDS)
    spatial_summary(root, spec, pairs)


def writable_output(args, conf):
    root = args.output_root
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'config.yaml').exists():
        require_config(root, conf)
    elif any(root.iterdir()):
        raise ValueError('Choose an empty output directory')


def sample(args, spec, conf, sources, pairs):
    writable_output(args, conf)
    with lock(args.output_root):
        if not (args.output_root / 'config.yaml').exists():
            write_text(args.output_root / 'config.yaml', yaml.safe_dump(conf, sort_keys=False))
        sample_locked(args, spec, conf, sources, pairs)


def prepare_audio(folder, rows, conf, resume):
    metadata = folder / 'metadata.csv'
    if metadata.exists():
        previous = read_csv(metadata)
        if not resume:
            raise ValueError('Existing metadata; use --resume')
        if len(previous) > len(rows) or any(
                set(record) != set(METADATA_FIELDS) or any(record.get(k) != v for k, v in row.items())
                for record, row in zip(previous, rows)):
            raise ValueError('Output metadata differs from requested pairing')
    allowed = {row['filename'] for row in rows}
    for name in output_names(conf['outputs']):
        path = folder / name
        if path.exists():
            found = {p.name for p in path.iterdir()}
            if found - allowed:
                raise ValueError(f'Unexpected output files in {path}')
            if found and not resume:
                raise ValueError('Existing audio; use --resume')
        path.mkdir(parents=True, exist_ok=True)


def generate(args, spec, conf, sources, pairs):
    # Import only when the user explicitly requests rendering, before writing output.
    try:
        import gpuRIR  # noqa: F401
        import scipy.signal  # noqa: F401
    except ImportError as exc:
        raise RuntimeError('Install requirements-spatial.txt before rendering') from exc
    writable_output(args, conf)
    with lock(args.output_root):
        if not (args.output_root / 'config.yaml').exists():
            write_text(args.output_root / 'config.yaml', yaml.safe_dump(conf, sort_keys=False))
        sample_locked(args, spec, conf, sources, pairs)
        for split in args.splits:
            rows = rows_for(args, pairs, split)
            folder = args.output_root / split
            scenes = read_scenes(folder / 'spatial.jsonl', rows, spec)
            prepare_audio(folder, rows, conf, args.resume)
            jobs = ((str(args.lrs3_root), str(folder), row,
                     {row[k]: sources[row[k]] for k in ('source_1_id', 'source_2_id')},
                     scene, conf, args.resume) for row, scene in zip(rows, scenes))
            pool = None
            try:
                if args.workers == 1:
                    results = map(generate_one, jobs)
                else:
                    pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'))
                    results = pool.map(generate_one, jobs, chunksize=1)
                records = []
                for index, record in enumerate(results, 1):
                    records.append(record)
                    if index % 100 == 0 or index == len(rows):
                        print(f'{split}: rendered {index}/{len(rows)}', flush=True)
                write_csv(folder / 'metadata.csv', records, METADATA_FIELDS)
                output_summary(args.output_root, sources)
            finally:
                if pool is not None:
                    pool.shutdown(wait=True, cancel_futures=True)


def check_one(job):
    folder, row, scene, record, conf, source_root, sources = job
    if set(record) != set(METADATA_FIELDS) or any(record.get(k) != v for k, v in row.items()):
        raise ValueError('Metadata fields/pairing differ')
    for key in DETAIL_FIELDS:
        value = float(record[key])
        if not math.isfinite(value) or (key.endswith('_gain') and value <= 0):
            raise ValueError(f'Invalid metadata {key}')
    waves = read_outputs(folder, row, conf)
    verify_waves(waves, record, conf)
    if source_root is not None:
        reference, details = render_arrays(source_root, row, sources, scene, conf)
        if any(not np.array_equal(wave, reference[name]) for name, wave in waves.items()):
            raise ValueError('WAV differs from original-source rendering')
        if any(record[k] != details[k] for k in details):
            raise ValueError('Gain/SIR metadata differs from recomputed rendering')


def check(args, spec, conf, sources, pairs):
    root = args.output_root
    require_config(root, conf)
    stored = output_sources(root, sources)
    context = (ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'))
               if args.workers > 1 else nullcontext(None))
    with context as pool:
        for split in args.splits:
            rows = rows_for(args, pairs, split)
            folder = root / split
            scenes = read_scenes(folder / 'spatial.jsonl', rows, spec)
            records = read_csv(folder / 'metadata.csv')
            if len(rows) != len(records):
                raise ValueError(f'Metadata count differs: {split}')
            if any(row[k] not in stored for row in rows for k in ('source_1_id', 'source_2_id')):
                raise ValueError('Output source mapping misses a source')
            allowed = {row['filename'] for row in rows}
            for name in output_names(conf['outputs']):
                if {p.name for p in (folder / name).iterdir()} != allowed:
                    raise ValueError(f'Missing/unexpected WAV files: {split}/{name}')
            jobs = ((str(folder), row, scene, record, conf, args.lrs3_root,
                     {row[k]: sources[row[k]] for k in ('source_1_id', 'source_2_id')})
                    for row, scene, record in zip(rows, scenes, records))
            results = pool.map(check_one, jobs, chunksize=1) if pool else map(check_one, jobs)
            for index, _ in enumerate(results, 1):
                if index % 1000 == 0 or index == len(rows):
                    print(f'{split}: checked {index}/{len(rows)}', flush=True)
    if args.lrs3_root is None:
        print('CPU checks only; pass --lrs3-root to recompute RIRs and verify all PCM from sources. '
              'Full-source SIR/additivity are independently measured only when those source WAVs are saved.')


def statistics(args, spec, conf, sources, pairs):
    for split in args.splits:
        rows = rows_for(args, pairs, split)
        print(json.dumps(summary(split, rows, sources), ensure_ascii=False))
        path = args.output_root / split / 'spatial.jsonl'
        if path.exists():
            require_config(args.output_root, conf)
            print(json.dumps(scene_summary(split, read_scenes(path, rows, spec)), ensure_ascii=False))
        else:
            print(f'{split}: no spatial manifest yet; no scenes were sampled or written')


def main(command):
    parser = argparse.ArgumentParser(description=f'{command}: fixed LRS3 pairs with static multichannel scenes')
    parser.add_argument('--config', type=Path, default=PROJECT / 'conf/mc_static.yaml')
    parser.add_argument('--lists', type=Path, help='Override input.lists')
    parser.add_argument('--output-root', type=Path, help='Override output.root')
    parser.add_argument('--splits', nargs='+', choices=SPLITS, help='Override run.splits')
    parser.add_argument('--limit', type=int, help='First N pairs; use an independent smoke output only')
    if command in ('sample', 'generate'):
        parser.add_argument('--resume', action='store_true', help='Validate and reuse the existing matching manifest/output')
    if command in ('generate', 'check'):
        parser.add_argument('--lrs3-root', type=Path, help='Override input.root; with check, enables GPU RIR/PCM recomputation')
    if command in ('generate', 'check'):
        parser.add_argument('--workers', type=int, help='Override run.workers; GPU rendering/recomputation uses one CUDA context per worker')
    args = parser.parse_args()
    try:
        spec = settings(args.config)
        conf = protocol(spec)
        args.splits = args.splits if args.splits is not None else spec['run']['splits']
        if len(set(args.splits)) != len(args.splits):
            raise ValueError('Duplicate --splits')
        if args.limit is not None and args.limit < 1:
            raise ValueError('--limit must be positive')
        def relative(value):
            path = Path(value)
            return path if path.is_absolute() else (args.config.resolve().parent / path).resolve()
        args.lists = args.lists if args.lists is not None else relative(spec['input']['lists'])
        args.output_root = args.output_root if args.output_root is not None else relative(spec['output']['root'])
        if command == 'generate':
            args.lrs3_root = args.lrs3_root if args.lrs3_root is not None else relative(spec['input']['root'])
        if command in ('generate', 'check'):
            args.workers = args.workers if args.workers is not None else spec['run']['workers']
            if args.workers < 1:
                raise ValueError('--workers must be positive')
        if (args.output_root / '.generating.lock').exists():
            raise ValueError('Output is locked by generation; do not inspect/change it concurrently')
        sources, pairs = load(args.lists, conf)
        pairs = {split: [output_pair(row, sources[row['source_1_id']], sources[row['source_2_id']],
                                    conf['length']) for row in rows] for split, rows in pairs.items()}
        {'sample': sample, 'generate': generate, 'check': check, 'statistics': statistics}[command](
            args, spec, conf, sources, pairs)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, yaml.YAMLError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        raise SystemExit(2)
