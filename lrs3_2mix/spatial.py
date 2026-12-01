"""Static scene sampling and timestamped trajectory records, independent of RIRs."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import yaml

from .lists import SPLITS

SAMPLE_RATE = 16000
SOUND_SPEED = 343.0
ANGLE_EDGES = (0, 5, 15, 30, 60, 180)


def _keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f'{name} must contain exactly {sorted(expected)}')


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return float(value)


def _range(value, name, size=None, positive=False):
    _keys(value, {'min', 'max'}, name)
    if size is None:
        low, high = [_number(value[k], name) for k in ('min', 'max')]
    else:
        for key in ('min', 'max'):
            if not isinstance(value[key], list) or len(value[key]) != size:
                raise ValueError(f'{name}.{key} needs {size} values')
        low, high = [np.array([_number(x, name) for x in value[k]]) for k in ('min', 'max')]
    if np.any(np.asarray(low) > high) or (positive and np.any(np.asarray(low) <= 0)):
        raise ValueError(f'Invalid bounds for {name}')


def settings(path):
    conf = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    _keys(conf, {'mode', 'input', 'output', 'mixing', 'spatial', 'rir', 'outputs', 'run'}, 'config')
    if conf['mode'] != 'mc_static':
        raise ValueError('This configuration must use mode: mc_static')
    _keys(conf['mixing'], {'length'}, 'mixing')
    if conf['mixing']['length'] not in ('min', 'max'):
        raise ValueError('mixing.length must be min or max')
    for section, fields in [('input', {'root', 'lists'}), ('output', {'root'})]:
        _keys(conf[section], fields, section)
        if any(not isinstance(x, str) or not x.strip() for x in conf[section].values()):
            raise ValueError(f'Invalid {section} paths')
    sp = conf['spatial']
    _keys(sp, {'seed', 'room', 'array', 'sources'}, 'spatial')
    if type(sp['seed']) is not int or sp['seed'] < 0:
        raise ValueError('spatial.seed must be a nonnegative integer')
    room, array, sources = sp['room'], sp['array'], sp['sources']
    _keys(room, {'dimensions', 'rt60', 'boundary_margin'}, 'room')
    _range(room['dimensions'], 'room.dimensions', size=3, positive=True)
    _range(room['rt60'], 'room.rt60', positive=True)
    margin = _number(room['boundary_margin'], 'boundary_margin')
    if margin < 0 or np.any(np.array(room['dimensions']['min']) <= 2 * margin):
        raise ValueError('Room must have usable space inside boundary_margin')
    _keys(array, {'mic_positions', 'height', 'rotation_deg'}, 'array')
    positions = array['mic_positions']
    if not isinstance(positions, list) or len(positions) < 2:
        raise ValueError('array.mic_positions needs at least two microphones')
    for position in positions:
        if not isinstance(position, list) or len(position) != 3:
            raise ValueError('Each microphone needs three coordinates')
        for value in position:
            _number(value, 'mic_positions')
    if len({tuple(p) for p in positions}) != len(positions):
        raise ValueError('Microphone positions must be distinct')
    _range(array['height'], 'array.height', positive=True)
    _range(array['rotation_deg'], 'array.rotation_deg')
    _keys(sources, {'horizontal_distance', 'height'}, 'sources')
    _range(sources['horizontal_distance'], 'sources.horizontal_distance', positive=True)
    _range(sources['height'], 'sources.height', positive=True)
    _keys(conf['rir'], {'early_window_ms'}, 'rir')
    early_ms = _number(conf['rir']['early_window_ms'], 'early_window_ms')
    if round(early_ms * SAMPLE_RATE / 1000) < 1:
        raise ValueError('early_window_ms must cover at least one audio sample')
    if early_ms / 1000 >= room['rt60']['min']:
        raise ValueError('early_window_ms must be shorter than the minimum RT60')
    _keys(conf['outputs'], {'early_source', 'early_mixture', 'reverb_source', 'reverb_mixture'}, 'outputs')
    if any(type(x) is not bool for x in conf['outputs'].values()) or not any(conf['outputs'].values()):
        raise ValueError('outputs must contain booleans and enable at least one output')
    _keys(conf['run'], {'workers', 'splits'}, 'run')
    if type(conf['run']['workers']) is not int or conf['run']['workers'] < 1:
        raise ValueError('run.workers must be a positive integer')
    splits = conf['run']['splits']
    if not isinstance(splits, list) or not splits or any(s not in SPLITS for s in splits):
        raise ValueError('Invalid run.splits')
    if len(set(splits)) != len(splits):
        raise ValueError('Duplicate run.splits')
    return conf


def protocol(spec):
    # Record fixed numerical conventions without exposing them as user options.
    return {
        'mode': 'mc_static', 'sample_rate': SAMPLE_RATE, 'subtype': 'PCM_16',
        'length': spec['mixing']['length'], 'reference_channel': 0, 'preserve_time_of_flight': True,
        'peak_reference': 'output_window',
        'peak_limit': 0.95, 'sir_reference': 'reverb_reference_channel_min_window',
        'sir_min_db': -5.0, 'sir_max_db': 5.0, 'overall_gain_seed': 42,
        'overall_gain_min_db': -6.0, 'overall_gain_max_db': 0.0,
        'minimum_source_rms_dbfs': -80.0, 'sound_speed': SOUND_SPEED,
        'rir_backend': 'gpuRIR', 'rir_model': 'full_ism', 'rir_duration': 'rt60',
        'wall_model': 'uniform_sabine_0.161',
        'trajectory_timebase': 'source_emission_samples',
        'angle_convention': 'degrees; array-local +x=0, +y=90, elevation upward',
        'peak_scope': 'all_six_early_and_reverb_signals_all_channels',
        'spatial': spec['spatial'], 'rir': spec['rir'], 'outputs': spec['outputs'],
    }


def scene_rng(seed, mix_id):
    # Exclude split names so train and its exact large superset share geometry.
    key = f'lrs3_2mix-spatial:{seed}:{mix_id}:geometry'.encode()
    entropy = int.from_bytes(hashlib.sha256(key).digest()[:16], 'big')
    return np.random.Generator(np.random.PCG64(entropy))


def direction(position, center, rotation_deg):
    local = np.asarray(position) - center
    horizontal = float(np.linalg.norm(local[:2]))
    return {
        'azimuth_deg': (math.degrees(math.atan2(local[1], local[0])) - rotation_deg) % 360,
        'elevation_deg': math.degrees(math.atan2(local[2], horizontal)),
        'distance_m': float(np.linalg.norm(local)),
    }


def angular_difference(first, second):
    return abs((first - second + 180) % 360 - 180)


def sample_scene(pair, spec):
    spatial = spec['spatial']
    room, array, sources = [spatial[k] for k in ('room', 'array', 'sources')]
    rng = scene_rng(spatial['seed'], pair['mix_id'])
    local_mics = np.array(array['mic_positions'], dtype=np.float64)
    margin = room['boundary_margin']
    xy_margin = margin + float(np.linalg.norm(local_mics[:, :2], axis=1).max())
    # Match the existing recipe's rejection sampling; no angular or inter-source exclusion.
    for _ in range(1000):
        size = rng.uniform(room['dimensions']['min'], room['dimensions']['max'])
        if np.any(size[:2] <= 2 * xy_margin):
            continue
        rt60 = rng.uniform(room['rt60']['min'], room['rt60']['max'])
        center = np.r_[rng.uniform(xy_margin, size[:2] - xy_margin),
                       rng.uniform(array['height']['min'], array['height']['max'])]
        rotation = rng.uniform(array['rotation_deg']['min'], array['rotation_deg']['max'])
        theta = math.radians(rotation)
        matrix = np.array([[math.cos(theta), -math.sin(theta), 0],
                           [math.sin(theta), math.cos(theta), 0], [0, 0, 1]])
        mics = local_mics @ matrix.T + center
        trajectories = []
        for _ in range(2):
            azimuth = rng.uniform(0, 360)
            distance = rng.uniform(sources['horizontal_distance']['min'], sources['horizontal_distance']['max'])
            height = rng.uniform(sources['height']['min'], sources['height']['max'])
            angle = math.radians(azimuth + rotation)
            position = np.array([center[0] + distance * math.cos(angle),
                                 center[1] + distance * math.sin(angle), height])
            trajectories.append({'sample_indices': [0], 'positions_m': [position.tolist()]})
        positions = np.array([t['positions_m'][0] for t in trajectories])
        all_positions = np.concatenate([mics, positions])
        if np.any(all_positions < margin) or np.any(all_positions > size - margin):
            continue
        # Solve the same uniform-wall Sabine equation analytically, rather than numerically.
        area = 2 * (size[0]*size[1] + size[0]*size[2] + size[1]*size[2])
        absorption = 0.161 * float(np.prod(size)) / (area * rt60)
        if not 0 < absorption <= 1:
            continue
        beta = math.sqrt(1 - absorption)
        return {
            'mix_id': pair['mix_id'],
            'source_ids': [pair['source_1_id'], pair['source_2_id']],
            'num_samples': int(pair['num_samples']),
            'room_dimensions_m': size.tolist(), 'rt60_s': float(rt60),
            'wall_reflection_coefficients': [beta] * 6,
            'array_center_m': center.tolist(), 'array_rotation_deg': float(rotation),
            'microphones_m': mics.tolist(), 'trajectories': trajectories,
        }
    raise ValueError(f'No valid scene after 1000 attempts: {pair["mix_id"]}; check spatial ranges')


def position_at(trajectory, sample_indices):
    """Query emission-time coordinates; a single point denotes a constant trajectory."""
    times = np.asarray(trajectory['sample_indices'], dtype=np.int64)
    positions = np.asarray(trajectory['positions_m'], dtype=np.float64)
    query = np.asarray(sample_indices, dtype=np.float64)
    return np.stack([np.interp(query, times, positions[:, axis]) for axis in range(3)], axis=-1)


def read_scenes(path, pairs, spec):
    rows = []
    with Path(path).open(encoding='utf-8') as stream:
        for index, line in enumerate(stream):
            if index >= len(pairs):
                raise ValueError(f'Too many scenes: {path}')
            scene = json.loads(line)
            # Recomputing geometry is cheap and rejects stale or manually altered manifests.
            if scene != sample_scene(pairs[index], spec):
                raise ValueError(f'Scene differs from fixed pairs/config: {path}:{index+1}')
            rows.append(scene)
    if len(rows) != len(pairs):
        raise ValueError(f'Scene count mismatch: {path}')
    return rows


def scene_summary(split, scenes):
    angles, distances, separations = [], [], []
    for scene in scenes:
        positions = [t['positions_m'][0] for t in scene['trajectories']]
        directions = [direction(p, np.array(scene['array_center_m']), scene['array_rotation_deg']) for p in positions]
        angles.append(angular_difference(*[d['azimuth_deg'] for d in directions]))
        distances.extend(d['distance_m'] for d in directions)
        separations.append(float(np.linalg.norm(np.array(positions[0]) - positions[1])))
    counts, _ = np.histogram(angles, bins=ANGLE_EDGES)
    result = {'split': split, 'mixes': len(scenes)}
    for low, high, count in zip(ANGLE_EDGES[:-1], ANGLE_EDGES[1:], counts):
        result[f'azimuth_difference_{low}_{high}_count'] = int(count)
    for name, values in [('azimuth_difference_deg', angles), ('source_array_distance_m', distances),
                         ('source_source_distance_m', separations), ('rt60_s', [s['rt60_s'] for s in scenes])]:
        for label, q in [('min', 0), ('median', 50), ('max', 100)]:
            result[f'{name}_{label}'] = float(np.percentile(values, q))
    return result
