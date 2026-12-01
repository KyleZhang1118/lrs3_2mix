"""Read the fixed source/pair CSVs and validate identity and length constraints."""
import csv
from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import math
from pathlib import Path, PurePosixPath
import re

import yaml

PAIR_FIELDS = ['mix_id', 'filename', 'source_1_id', 'source_2_id',
               'num_samples', 'sir_db', 'overall_gain_db']
SOURCE_FIELDS = ['source_id', 'speaker_id', 'num_samples', 'sample_rate', 'wav_path']
METADATA_FIELDS = PAIR_FIELDS + ['min_num_samples',
    'source_1_gain', 'source_2_gain', 'actual_sir_db', 'min_actual_sir_db']
SPLITS = ('train', 'train_large', 'val', 'test')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def output_pair(pair, first, second, length):
    """Describe output length while preserving the fixed pair's identity."""
    lengths = [int(source['num_samples']) for source in (first, second)]
    nmin = min(lengths)
    return pair | {'min_num_samples': str(nmin),
                   'num_samples': str(nmin if length == 'min' else max(lengths))}


def overall_gain(mix_id, seed):
    token = f'lrs3_2mix-overall-gain:{seed}:{mix_id}'.encode()
    u = (int.from_bytes(hashlib.sha256(token).digest()[:8], 'big') >> 11)/(1 << 53)
    return round(-6.+6.*u, 6)


def filename(pair):
    names = []
    for field in ('source_1_id', 'source_2_id'):
        parts = pair[field].split('/')
        if (len(parts) != 3 or parts[0] != 'pretrain' or
                re.fullmatch('[A-Za-z0-9]+', parts[1]) is None or
                re.fullmatch('[0-9]+', parts[2]) is None):
            raise ValueError(f'Invalid source ID: {pair[field]}')
        names.append(parts[1]+'_'+parts[2])
    sir = Decimal(pair['sir_db']).quantize(Decimal('0.0001'), rounding=ROUND_HALF_EVEN)
    if sir == 0:
        sir = abs(sir)
    return f'{names[0]}-{names[1]}_{sir:.4f}.wav'


FIXED_MIXING = {'peak_limit':0.95,
                'overall_gain':{'min_db':-6., 'max_db':0., 'seed':42}}


def settings(path):
    conf = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(conf, dict) or set(conf) != {'mode','input','output','mixing','run'}:
        raise ValueError('Expected mode/input/output/mixing/run in config')
    if conf['mode'] != 'mono':
        raise ValueError('Only mono is implemented')
    mixing = dict(conf['mixing']) if isinstance(conf['mixing'], dict) else {}
    length = mixing.pop('length', 'min')
    if length not in ('min', 'max'):
        raise ValueError('mixing.length must be min or max')
    if mixing != FIXED_MIXING:
        raise ValueError('mixing is the fixed dataset protocol and must not be changed')
    for section, fields in [('input',{'root','lists'}), ('output',{'root'})]:
        value = conf[section]
        if (not isinstance(value,dict) or set(value) != fields or
                any(not isinstance(v,str) or not v.strip() for v in value.values())):
            raise ValueError(f'Invalid {section} paths')
    run = conf['run']
    if not isinstance(run,dict) or set(run) != {'workers','splits'}:
        raise ValueError('run must contain workers and splits')
    if type(run['workers']) is not int or run['workers'] < 1:
        raise ValueError('run.workers must be a positive process count')
    splits = run['splits']
    if (not isinstance(splits,list) or not splits or
            any(not isinstance(s,str) or s not in SPLITS for s in splits)):
        raise ValueError('run.splits must be a nonempty list of train/train_large/val/test')
    if len(splits) != len(set(splits)):
        raise ValueError('run.splits must not contain duplicates')
    return conf


def config(path):
    spec = settings(path)
    mixing = spec['mixing']
    return {'mode':'mono',
            'sample_rate':16000, 'subtype':'PCM_16', 'length':mixing.get('length','min'),
            'sir_reference':'min_window', 'peak_reference':'output_window',
            'peak_limit':mixing['peak_limit'], 'sir_min_db':-5., 'sir_max_db':5.,
            'overall_gain_min_db':mixing['overall_gain']['min_db'],
            'overall_gain_max_db':mixing['overall_gain']['max_db'],
            'overall_gain_seed':mixing['overall_gain']['seed'],
            'minimum_source_rms_dbfs':-80.}


def load(folder, conf):
    sources = read_csv(Path(folder)/'sources.csv')
    lookup = {s['source_id']:s for s in sources}
    if len(lookup) != len(sources):
        raise ValueError('Duplicate source IDs')
    for source in sources:
        p = PurePosixPath(source['wav_path'])
        if (not source['wav_path'] or p.is_absolute() or '..' in p.parts or
                '\\' in source['wav_path'] or ':' in source['wav_path']):
            raise ValueError('Unsafe source path')
        parts = source['source_id'].split('/')
        if (len(parts) != 3 or source['speaker_id'] != parts[1] or
                source['wav_path'] != 'wav/'+source['source_id']+'.wav' or
                int(source['num_samples']) <= 0 or int(source['sample_rate']) != 16000):
            raise ValueError('Invalid source metadata')
    pairs = {s:read_csv(Path(folder)/(s+'.csv')) for s in SPLITS}
    identities = {}; memberships = {}; all_sources = set(); all_mix_ids = {}; all_names = {}
    for split, rows in pairs.items():
        if not rows:
            raise ValueError(f'Empty split: {split}')
        used = set(); speakers = set(); ids = set()
        for row in rows:
            if set(row) != set(PAIR_FIELDS):
                raise ValueError('Unexpected pair CSV columns')
            key = row['mix_id']
            if (key in ids or (key in all_mix_ids and all_mix_ids[key] != row) or
                    (row['filename'] in all_names and all_names[row['filename']] != key)):
                raise ValueError('Duplicate mix ID or output filename')
            ids.add(key); all_mix_ids[key] = row; all_names[row['filename']] = key
            first, second = [lookup[row[k]] for k in ('source_1_id', 'source_2_id')]
            if first['speaker_id'] == second['speaker_id']:
                raise ValueError('Same-directory mixture')
            for source in (first, second):
                key = source['source_id']
                if key in used:
                    raise ValueError('Source reused within a split')
                used.add(key); speakers.add(source['speaker_id'])
                if split.startswith('train') and int(source['num_samples']) < 64000:
                    raise ValueError('Training source shorter than four seconds')
            if int(row['num_samples']) != min(int(s['num_samples']) for s in (first, second)):
                raise ValueError('Incorrect min length')
            sir, gain = float(row['sir_db']), float(row['overall_gain_db'])
            if not math.isfinite(sir) or not -5 <= sir <= 5:
                raise ValueError('SIR outside configured range')
            if not math.isfinite(gain) or gain != overall_gain(row['mix_id'], conf['overall_gain_seed']):
                raise ValueError('Overall gain does not match fixed seed')
            if row['filename'] != filename(row):
                raise ValueError('Output filename mismatch')
        all_sources.update(used); identities[split] = speakers; memberships[split] = used
    if pairs['train_large'][:len(pairs['train'])] != pairs['train']:
        raise ValueError('train must be an exact prefix of train_large, including gains and SIR')
    for left,right in [('train_large','val'),('train_large','test'),('val','test')]:
        if memberships[left] & memberships[right] or identities[left] & identities[right]:
            raise ValueError(f'Source/directory overlap between {left} and {right}')
    if all_sources != set(lookup):
        raise ValueError('Missing or unused sources')
    return lookup, pairs
