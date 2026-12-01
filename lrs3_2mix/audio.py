"""All gains are applied in float64, followed by one PCM16 quantization."""
import math
import os
from pathlib import Path
import uuid

import numpy as np
import soundfile as sf

from .lists import output_pair


def read_source(root, source, length):
    path = Path(root) / source['wav_path']
    with sf.SoundFile(path) as stream:
        if (stream.samplerate, stream.channels, stream.frames, stream.subtype) != (
                16000, 1, int(source['num_samples']), 'PCM_16'):
            raise ValueError(f'Unexpected source format or length: {path}')
        if stream.format not in ('WAV', 'WAVEX', 'RF64'):
            raise ValueError(f'Expected WAV input: {path}')
        data = stream.read(length, dtype='float64')
    if len(data) != length or not np.isfinite(data).all():
        raise ValueError(f'Invalid source: {path}')
    return data


def render_arrays(first, second, sir_db, overall_gain_db, conf):
    if (first.ndim != 1 or second.ndim != 1 or min(len(first), len(second)) <= 0
            or not all(np.isfinite(x).all() for x in (first, second))):
        raise ValueError('Expected two finite, nonempty mono source arrays')
    nmin = min(len(first), len(second))
    if conf['length'] == 'min':
        first, second = first[:nmin], second[:nmin]
    elif conf['length'] != 'max':
        raise ValueError('Expected min or max output length')
    nmax = max(len(first), len(second))
    powers = [float(np.mean(x[:nmin]*x[:nmin])) for x in (first, second)]
    if min(powers) < 10**(conf['minimum_source_rms_dbfs']/10):
        raise ValueError('Source min-window RMS below configured threshold')
    gains = [10**(sir_db/40)/math.sqrt(powers[0]),
             10**(-sir_db/40)/math.sqrt(powers[1])]
    s1 = np.pad(first*gains[0], (0, nmax-len(first)))
    s2 = np.pad(second*gains[1], (0, nmax-len(second)))
    mix = s1+s2
    peak = max(float(np.max(np.abs(x))) for x in (mix, s1, s2))
    common = min(1., conf['peak_limit']/peak)*10**(overall_gain_db/20)
    waves = {name: np.rint(x*common*32768).astype(np.int16)
             for name, x in [('mix', mix), ('s1', s1), ('s2', s2)]}
    min_sir, _, _ = measure({k:v[:nmin] for k,v in waves.items()})
    if abs(min_sir-sir_db) > 0.05:
        raise ValueError('Quantized SIR differs by more than 0.05 dB')
    actual_sir, _, _ = measure(waves)
    return waves, {'source_1_gain': format(gains[0]*common, '.17g'),
                   'source_2_gain': format(gains[1]*common, '.17g'),
                   'actual_sir_db': format(actual_sir, '.9f'),
                   'min_actual_sir_db': format(min_sir, '.9f')}


def render_pair(root, pair, first, second, conf):
    record = output_pair(pair, first, second, conf['length'])
    signals = []
    for source in (first, second):
        # Min reads only the used prefix; its gain cannot depend on unused tails.
        length = min(int(record['num_samples']), int(source['num_samples']))
        signals.append(read_source(root, source, length))
    waves, details = render_arrays(*signals, float(pair['sir_db']),
                                  float(pair['overall_gain_db']), conf)
    return waves, record | details


def measure(waves):
    x = {k: v.astype(np.float64) for k, v in waves.items()}
    p1, p2 = [float(np.mean(x[k]**2)) for k in ('s1', 's2')]
    if min(p1, p2) <= 0:
        raise ValueError('Silent quantized source')
    sir = 10*math.log10(p1/p2)
    peak = max(float(np.max(np.abs(v))) for v in x.values())/32768
    error = float(np.max(np.abs(x['mix']-x['s1']-x['s2'])))
    return sir, peak, error


def read_outputs(folder, pair):
    waves = {}
    for name in ('mix', 's1', 's2'):
        path = Path(folder)/name/pair['filename']
        with sf.SoundFile(path) as stream:
            if (stream.frames, stream.samplerate, stream.channels, stream.subtype) != (
                    int(pair['num_samples']), 16000, 1, 'PCM_16'):
                raise ValueError(f'Unexpected output format or length: {path}')
            if stream.format != 'WAV':
                raise ValueError(f'Expected WAV output: {path}')
            waves[name] = stream.read(dtype='int16')
    return waves


def render_one(job):
    root, folder, pair, first, second, conf, resume = job
    paths = [Path(folder)/name/pair['filename'] for name in ('mix', 's1', 's2')]
    exists = [p.exists() for p in paths]
    if any(exists) and not resume:
        raise FileExistsError(f'Existing output; use --resume: {paths[0]}')
    waves, record = render_pair(root, pair, first, second, conf)
    if all(exists) and resume:
        stored = read_outputs(folder, record)
        if not all(np.array_equal(stored[k], waves[k]) for k in waves):
            raise ValueError(f'Existing audio differs from inputs/config; use a new output directory: {paths[0]}')
        return record
    # Repair a missing/incomplete triplet as a unit; metadata is committed after the split.
    for name, path in zip(('mix', 's1', 's2'), paths):
        temp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
        try:
            sf.write(temp, waves[name], 16000, format='WAV', subtype='PCM_16')
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    return record
