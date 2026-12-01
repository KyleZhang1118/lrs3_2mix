import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import csv
import multiprocessing
import os
from pathlib import Path
import sys
import uuid

import numpy as np
import yaml

from .audio import measure, read_outputs, render_one, render_pair
from .lists import METADATA_FIELDS, SOURCE_FIELDS, SPLITS, config, load, output_pair, read_csv, settings

PROJECT = Path(__file__).resolve().parents[1]


def write_text(path, text):
    path = Path(path)
    temp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temp.write_text(text, encoding='utf-8')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_csv(path, rows, fields):
    import io
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
    write_text(path, stream.getvalue())


@contextmanager
def lock(root):
    path = root/'.generating.lock'
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(str(os.getpid())+'\n')
        yield
    finally:
        path.unlink(missing_ok=True)


def summary(split, rows, sources):
    lengths = np.array([int(r['num_samples'])/16000 for r in rows])
    counts = Counter(sources[r[k]]['speaker_id'] for r in rows for k in ('source_1_id','source_2_id'))
    original = sum(int(sources[r[k]]['num_samples']) for r in rows for k in ('source_1_id','source_2_id'))
    result = {'split':split, 'mixes':len(rows), 'speakers':len(counts), 'source_utterances':2*len(rows),
              'hours':round(float(lengths.sum()/3600),6),
              'utterances_per_speaker_min':min(counts.values()),
              'utterances_per_speaker_max':max(counts.values()),
              'unused_source_percent':round(100*(1-sum(
                  min(int(r['num_samples']), int(sources[r[f'source_{slot}_id']]['num_samples']))
                  for r in rows for slot in (1,2))/original),3)}
    for name, values in [('length_s', lengths), ('sir_db', [float(r['sir_db']) for r in rows]),
                         ('overall_gain_db',[float(r['overall_gain_db']) for r in rows])]:
        for label, q in [('min',0),('p10',10),('median',50),('p90',90),('max',100)]:
            result[name+'_'+label] = round(float(np.percentile(values,q)),6)
    return result


def output_summary(root, sources):
    rows = []
    for split in SPLITS:
        path = root/split/'metadata.csv'
        if path.exists():
            records = read_csv(path)
            if records:
                rows.append(summary(split, records, sources))
    if rows:
        write_csv(root/'summary.csv', rows, list(rows[0]))


def output_sources(root, sources):
    rows = read_csv(root/'sources.csv')
    stored = {row['source_id']:row for row in rows}
    if len(stored) != len(rows) or any(sources.get(key) != row for key,row in stored.items()):
        raise ValueError('Output source mapping differs from repository sources')
    return stored


def prepare_output(args, conf, sources, pairs):
    root = args.output_root
    config_path = root/'config.yaml'
    if config_path.exists():
        if yaml.safe_load(config_path.read_text(encoding='utf-8')) != conf:
            raise ValueError('Output configuration differs; use a new output directory')
    elif any(p.name != '.generating.lock' for p in root.iterdir()):
        raise ValueError('Nonempty output has no config.yaml; use an empty output directory')
    source_path = root/'sources.csv'
    stored = output_sources(root,sources) if source_path.exists() else {}
    needed = set(stored)
    for split in args.splits:
        expected = pairs[split][:args.limit] if args.limit else pairs[split]
        needed.update(row[key] for row in expected for key in ('source_1_id','source_2_id'))
        path = root/split/'metadata.csv'
        if path.exists():
            old = read_csv(path)
            if not args.resume:
                raise ValueError('Existing metadata; use --resume or a new output directory')
            if len(old) > len(expected):
                raise ValueError('--limit would truncate existing metadata; use a separate smoke directory')
            for record, pair in zip(old, expected):
                planned = output_pair(pair, sources[pair['source_1_id']],
                                      sources[pair['source_2_id']], conf['length'])
                if any(record.get(k) != v for k,v in planned.items()):
                    raise ValueError('Output pairing or length differs from input protocol')
        for name in ('mix','s1','s2'):
            folder = root/split/name
            if folder.exists():
                found = {p.name for p in folder.iterdir()}
                allowed = {r['filename'] for r in expected}
                if found - allowed:
                    raise ValueError(f'Unexpected output files in {folder}')
                if found and not args.resume:
                    raise ValueError('Existing audio; use --resume')
    write_text(config_path, yaml.safe_dump(conf, sort_keys=False))
    write_csv(source_path, [row for key,row in sources.items() if key in needed], SOURCE_FIELDS)


def generate(args, conf, sources, pairs):
    root = args.output_root
    root.mkdir(parents=True, exist_ok=True)
    with lock(root):
        prepare_output(args, conf, sources, pairs)
        for split in args.splits:
            rows = pairs[split][:args.limit] if args.limit else pairs[split]
            folder = root/split
            for name in ('mix','s1','s2'):
                (folder/name).mkdir(parents=True, exist_ok=True)
            jobs = ((str(args.lrs3_root), str(folder), row, sources[row['source_1_id']],
                     sources[row['source_2_id']], conf, args.resume) for row in rows)
            pool = None
            try:
                if args.workers == 1:
                    iterator = map(render_one,jobs)
                else:
                    pool = ProcessPoolExecutor(max_workers=args.workers,
                                               mp_context=multiprocessing.get_context('spawn'))
                    iterator = pool.map(render_one,jobs,chunksize=1)
                records=[]
                for i, record in enumerate(iterator,1):
                    records.append(record)
                    if i % 100 == 0 or i == len(rows):
                        print(f'{split}: {i}/{len(rows)}',flush=True)
                write_csv(folder/'metadata.csv', records, METADATA_FIELDS)
                output_summary(root,sources)
            finally:
                if pool is not None:
                    pool.shutdown(wait=True,cancel_futures=True)


def check_one(job):
    folder,row,record,conf,source_root,first,second=job
    planned = output_pair(row, first, second, conf['length'])
    if set(record) != set(METADATA_FIELDS) or any(record[k] != v for k,v in planned.items()):
        raise ValueError('Metadata pairing or length mismatch')
    for key in ('source_1_gain','source_2_gain'):
        if not np.isfinite(float(record[key])) or float(record[key]) <= 0:
            raise ValueError('Invalid effective gain')
    waves=read_outputs(folder,record)
    sir,peak,error=measure(waves)
    nmin = int(record['min_num_samples'])
    min_sir,_,_ = measure({k:v[:nmin] for k,v in waves.items()})
    if (abs(min_sir-float(row['sir_db'])) > .05 or error > 1 or
            peak > conf['peak_limit']*10**(float(row['overall_gain_db'])/20)+1/32768):
        raise ValueError(f'Audio SIR/peak/additivity check failed: {row["filename"]}')
    if abs(sir-float(record['actual_sir_db'])) > 1e-8:
        raise ValueError('Stored actual SIR differs from audio')
    if abs(min_sir-float(record['min_actual_sir_db'])) > 1e-8:
        raise ValueError('Stored min-window SIR differs from audio')
    for slot, source in enumerate((first, second), 1):
        valid = int(source['num_samples'])
        if np.any(waves[f's{slot}'][valid:] != 0):
            raise ValueError('Nonzero samples in padded source tail')
    if source_root:
        reference,details=render_pair(source_root,row,first,second,conf)
        if not all(np.array_equal(waves[k],reference[k]) for k in waves):
            raise ValueError('Audio does not reproduce from the original source')
        if any(record[k] != details[k] for k in details):
            raise ValueError('Stored gain differs from original-source rendering')
    return abs(min_sir-float(row['sir_db'])),error


def check(args, conf, sources, pairs):
    root = args.output_root
    if yaml.safe_load((root/'config.yaml').read_text(encoding='utf-8')) != conf:
        raise ValueError('Output configuration mismatch')
    stored = output_sources(root,sources)
    for split in args.splits:
        expected = pairs[split][:args.limit] if args.limit else pairs[split]
        if any(row[key] not in stored for row in expected for key in ('source_1_id','source_2_id')):
            raise ValueError(f'Output source mapping misses sources needed by {split}')
        records = read_csv(root/split/'metadata.csv')
        if len(records) != len(expected):
            raise ValueError(f'Metadata count mismatch: {split}; use --limit only for a separate smoke output')
        allowed = {r['filename'] for r in expected}
        for name in ('mix','s1','s2'):
            if {p.name for p in (root/split/name).iterdir()} != allowed:
                raise ValueError(f'Missing/unexpected output files: {split}/{name}')
        jobs=((root/split,row,record,conf,args.lrs3_root,sources[row['source_1_id']],sources[row['source_2_id']])
              for row,record in zip(expected,records))
        pool=None
        try:
            workers=min(args.workers,len(expected))
            if workers==1:
                iterator=map(check_one,jobs)
            else:
                pool=ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'))
                iterator=pool.map(check_one,jobs,chunksize=1)
            max_sir_error=0.;max_sum=0.
            for i,(sir_error,error) in enumerate(iterator,1):
                max_sir_error=max(max_sir_error,sir_error);max_sum=max(max_sum,error)
                if i % 1000 == 0 or i == len(expected):
                    print(f'{split}: checked {i}/{len(expected)}; max SIR error {max_sir_error:.6f} dB; sum error {max_sum:.0f} LSB',flush=True)
        finally:
            if pool is not None:
                pool.shutdown(wait=True,cancel_futures=True)


def statistics(args, sources, pairs, conf):
    planned = {s:[output_pair(row,sources[row['source_1_id']],sources[row['source_2_id']],conf['length'])
                  for row in pairs[s]] for s in args.splits}
    summaries=[summary(s,planned[s],sources) for s in args.splits]
    writer=csv.DictWriter(sys.stdout,fieldnames=list(summaries[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(summaries)
    if args.speakers:
        rows=[]
        for split in args.splits:
            groups=defaultdict(list)
            for pair in planned[split]:
                for key in ('source_1_id','source_2_id'):
                    source=sources[pair[key]]
                    used = min(int(source['num_samples']), int(pair['num_samples']))
                    groups[source['speaker_id']].append((int(source['num_samples'])/16000,used/16000))
            for speaker, values in sorted(groups.items()):
                original,used=np.array(values).T
                rows.append({'split':split,'speaker_id':speaker,'utterances':len(values),
                    'source_min_s':float(original.min()),'source_median_s':float(np.median(original)),
                    'source_max_s':float(original.max()),'used_min_s':float(used.min()),
                    'used_median_s':float(np.median(used)),'used_max_s':float(used.max())})
        write_csv(args.speakers,rows,list(rows[0]))


def main(command):
    # Spatial rendering retains its existing independent protocol.
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument('--config', type=Path, default=PROJECT/'conf/mono.yaml')
    selected, _ = probe.parse_known_args()
    if selected.config.is_file():
        try:
            candidate = yaml.safe_load(selected.config.read_text(encoding='utf-8'))
        except (OSError, yaml.YAMLError):
            candidate = None  # Existing mono error handling reports malformed config.
        if isinstance(candidate, dict) and candidate.get('mode') == 'mc_static':
            from .static_cli import main as static_main
            return static_main(command)
    parser=argparse.ArgumentParser(description={'generate':'Generate fixed LRS3 two-speaker mono mixtures',
        'check':'Check generated WAVs and CSVs; no report files are created',
        'statistics':'Print fixed-list statistics without reading audio'}[command])
    parser.add_argument('--lists',type=Path,help='Override input.lists from config')
    parser.add_argument('--config',type=Path,default=PROJECT/'conf/mono.yaml')
    parser.add_argument('--splits',nargs='+',choices=SPLITS,
                        help='Override the subset selection from run.splits')
    if command != 'statistics':
        parser.add_argument('--output-root',type=Path,help='Override output.root from config')
        parser.add_argument('--lrs3-root',type=Path,help='Override input.root; also enables original-source checks with check.py')
        parser.add_argument('--limit',type=int,help='First N pairs per split; use only a separate smoke directory')
    if command in ('generate','check'):
        parser.add_argument('--workers',type=int,help='Override generation/check process count from run.workers')
    if command == 'generate':
        parser.add_argument('--resume',action='store_true',help='Reproduce and compare complete triplets; regenerate missing/incomplete triplets')
    if command == 'statistics':
        parser.add_argument('--speakers',type=Path,help='Optional per-directory usage/duration CSV')
    args=parser.parse_args()
    if (getattr(args,'workers',None) is not None and args.workers<1) or (getattr(args,'limit',None) is not None and args.limit<1):
        parser.error('--workers and --limit must be positive')
    try:
        spec=settings(args.config)
        args.splits=list(dict.fromkeys(args.splits if args.splits is not None else spec['run']['splits']))
        def relative(value):
            path=Path(value)
            return path if path.is_absolute() else (args.config.resolve().parent/path).resolve()
        args.lists=args.lists if args.lists is not None else relative(spec['input']['lists'])
        if command != 'statistics':
            args.output_root=args.output_root if args.output_root is not None else relative(spec['output']['root'])
        if command == 'generate':
            args.lrs3_root=args.lrs3_root if args.lrs3_root is not None else relative(spec['input']['root'])
        if command in ('generate','check'):
            args.workers=args.workers if args.workers is not None else spec['run']['workers']
        conf=config(args.config);sources,pairs=load(args.lists,conf)
        if command=='generate':generate(args,conf,sources,pairs)
        elif command=='check':check(args,conf,sources,pairs)
        else:statistics(args,sources,pairs,conf)
    except (OSError,ValueError,KeyError,yaml.YAMLError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);raise SystemExit(2)
