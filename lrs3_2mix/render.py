"""Multichannel source rendering, shared scalar gains, and a single PCM16 quantization."""
import math
import os
from pathlib import Path
import uuid

import numpy as np
import soundfile as sf

from .audio import read_source
from .lists import PAIR_FIELDS
from .rir import early_rirs, generate_rirs
from .spatial import SAMPLE_RATE

DETAIL_FIELDS = ['source_1_gain', 'source_2_gain', 'actual_sir_db', 'early_sir_db',
                 'min_actual_sir_db', 'min_early_sir_db']
METADATA_FIELDS = PAIR_FIELDS + ['min_num_samples'] + DETAIL_FIELDS


def output_names(outputs):
    names = []
    for kind in ('early', 'reverb'):
        if outputs[kind + '_mixture']:
            names.append('mix_' + kind)
        if outputs[kind + '_source']:
            names.extend(['s1_' + kind, 's2_' + kind])
    return names


def convolve_sources(signals, responses, length):
    """Render [source, position, channel, RIR sample]; moving is deliberately not implemented yet."""
    from scipy.signal import fftconvolve
    if responses.ndim != 4 or len(signals) != responses.shape[0]:
        raise ValueError('Signals and RIR source axes differ')
    if responses.shape[1] != 1:
        raise NotImplementedError('Time-varying RIR convolution is not implemented; use mc_static')
    return np.stack([
        np.stack([fftconvolve(np.pad(signal, (0, max(0, length - len(signal)))),
                             response, mode='full')[:length]
                  for response in source_rirs[0]], axis=1)
        for signal, source_rirs in zip(signals, responses)
    ])


def sir_db(first, second):
    powers = [float(np.mean(np.asarray(x, dtype=np.float64) ** 2)) for x in (first, second)]
    if min(powers) <= 0 or not np.isfinite(powers).all():
        raise ValueError('Silent or nonfinite signal in SIR measurement')
    return 10 * math.log10(powers[0] / powers[1])


def mix_images(reverb, early, pair, conf):
    """Calibrate once at full-reverb reference channel, preserving every interchannel ratio."""
    if (reverb.shape != early.shape or reverb.ndim != 3 or reverb.shape[0] != 2
            or reverb.shape[1] != int(pair['num_samples'])
            or not np.isfinite(reverb).all() or not np.isfinite(early).all()):
        raise ValueError('Invalid full/early source images')
    nmin = int(pair['min_num_samples'])
    if not 0 < nmin <= reverb.shape[1]:
        raise ValueError('Invalid shared min window')
    powers = np.mean(reverb[:, :nmin, 0] ** 2, axis=1)
    if not np.isfinite(powers).all() or min(powers) <= 0:
        raise ValueError('Silent or nonfinite full-reverb reference channel')
    sir = float(pair['sir_db'])
    gains = np.array([10 ** (sir / 40), 10 ** (-sir / 40)]) / np.sqrt(powers)
    full = reverb * gains[:, None, None]
    early = early * gains[:, None, None]
    signals = {}
    for kind, images in [('reverb', full), ('early', early)]:
        signals['s1_' + kind], signals['s2_' + kind] = images
        signals['mix_' + kind] = images.sum(axis=0)
    # Use all six variants even when not saved, so output switches cannot alter waveform gains.
    peak = max(float(np.max(np.abs(x))) for x in signals.values())
    if not math.isfinite(peak) or peak <= 0:
        raise ValueError('Invalid rendered peak')
    common = min(1.0, conf['peak_limit'] / peak) * 10 ** (float(pair['overall_gain_db']) / 20)
    waves = {name: np.rint(x * common * 32768).astype(np.int16) for name, x in signals.items()}
    actual = sir_db(waves['s1_reverb'][:, 0], waves['s2_reverb'][:, 0])
    min_actual = sir_db(waves['s1_reverb'][:nmin, 0], waves['s2_reverb'][:nmin, 0])
    if abs(min_actual - sir) > 0.05:
        raise ValueError('Quantized min-window full-reference SIR differs by more than 0.05 dB')
    details = {
        'source_1_gain': format(gains[0] * common, '.17g'),
        'source_2_gain': format(gains[1] * common, '.17g'),
        'actual_sir_db': format(actual, '.9f'),
        'early_sir_db': format(sir_db(waves['s1_early'][:, 0], waves['s2_early'][:, 0]), '.9f'),
        'min_actual_sir_db': format(min_actual, '.9f'),
        'min_early_sir_db': format(sir_db(waves['s1_early'][:nmin, 0], waves['s2_early'][:nmin, 0]), '.9f'),
    }
    return waves, details


def render_arrays(root, pair, sources, scene, conf):
    length = int(pair['num_samples'])
    signals = [read_source(root, sources[pair[key]], min(length, int(sources[pair[key]]['num_samples'])))
               for key in ('source_1_id', 'source_2_id')]
    nmin = int(pair['min_num_samples'])
    # Validate the original dry sources, not the room's distance-dependent attenuation.
    if min(float(np.mean(x[:nmin] ** 2)) for x in signals) < 10 ** (conf['minimum_source_rms_dbfs'] / 10):
        raise ValueError('Dry-source min-window RMS below threshold')
    positions = np.array([t['positions_m'] for t in scene['trajectories']])
    full_rir = generate_rirs(scene, positions)
    early_rir = early_rirs(full_rir, positions, np.array(scene['microphones_m']), conf['rir']['early_window_ms'])
    full = convolve_sources(signals, full_rir, length)
    early = convolve_sources(signals, early_rir, length)
    return mix_images(full, early, pair, conf)


def read_outputs(folder, pair, conf):
    waves = {}
    channels = len(conf['spatial']['array']['mic_positions'])
    for name in output_names(conf['outputs']):
        path = Path(folder) / name / pair['filename']
        with sf.SoundFile(path) as stream:
            if (stream.frames, stream.samplerate, stream.channels, stream.subtype, stream.format) != (
                    int(pair['num_samples']), SAMPLE_RATE, channels, 'PCM_16', 'WAV'):
                raise ValueError(f'Unexpected output format: {path}')
            waves[name] = stream.read(dtype='int16', always_2d=True)
    return waves


def verify_waves(waves, record, conf):
    nmin = int(record['min_num_samples'])
    if not 0 < nmin <= int(record['num_samples']):
        raise ValueError('Invalid metadata min window')
    bound = conf['peak_limit'] * 10 ** (float(record['overall_gain_db']) / 20) + 1 / 32768
    if any(np.max(np.abs(x.astype(np.int32))) / 32768 > bound for x in waves.values()):
        raise ValueError(f'Output peak limit exceeded: {record["filename"]}')
    for kind in ('early', 'reverb'):
        keys = ['mix_' + kind, 's1_' + kind, 's2_' + kind]
        if all(k in waves for k in keys):
            mix, first, second = [waves[k].astype(np.int32) for k in keys]
            if np.max(np.abs(mix - first - second)) > 1:
                raise ValueError('Mixture additivity error exceeds 1 LSB')
        if all(k in waves for k in keys[1:]):
            actual = sir_db(waves[keys[1]][:, 0], waves[keys[2]][:, 0])
            stored = float(record['actual_sir_db' if kind == 'reverb' else 'early_sir_db'])
            if abs(actual - stored) > 1e-8:
                raise ValueError('Stored SIR disagrees with source WAVs')
            actual_min = sir_db(waves[keys[1]][:nmin, 0], waves[keys[2]][:nmin, 0])
            stored_min = float(record['min_actual_sir_db' if kind == 'reverb' else 'min_early_sir_db'])
            if abs(actual_min - stored_min) > 1e-8:
                raise ValueError('Stored min-window SIR disagrees with source WAVs')
    if abs(float(record['min_actual_sir_db']) - float(record['sir_db'])) > 0.05:
        raise ValueError('Metadata min-window full-reference SIR differs from pairing')


def generate_one(job):
    root, folder, pair, sources, scene, conf, resume = job
    names = output_names(conf['outputs'])
    paths = [Path(folder) / name / pair['filename'] for name in names]
    exists = [p.exists() for p in paths]
    if any(exists) and not resume:
        raise FileExistsError(f'Existing audio; use --resume: {paths[0]}')
    waves, details = render_arrays(root, pair, sources, scene, conf)
    if all(exists) and resume:
        stored = read_outputs(folder, pair, conf)
        if any(not np.array_equal(stored[name], waves[name]) for name in names):
            raise ValueError(f'Existing audio differs from rendering: {paths[0]}')
        return pair | details
    # Replace an incomplete set together; metadata is committed after the whole split.
    for name, path in zip(names, paths):
        temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
        try:
            sf.write(temp, waves[name], SAMPLE_RATE, subtype='PCM_16', format='WAV')
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    return pair | details
