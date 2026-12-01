"""CPU geometry/configuration checks only: no source audio, RIR generation or WAV writes."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from lrs3_2mix.spatial import (angular_difference, direction, position_at, protocol,
                               read_scenes, sample_scene, scene_summary, settings)


class SpatialTests(unittest.TestCase):
    def setUp(self):
        self.spec = settings(PROJECT / 'conf/mc_static.yaml')
        self.pair = {'mix_id': 'fixture_001', 'source_1_id': 'pretrain/A/00001',
                     'source_2_id': 'pretrain/B/00001', 'num_samples': '96000'}

    def test_strict_configuration(self):
        for key, value in [('sample_rate', 8000), ('mixing', {}),
                           ('mixing', {'length': 'longest'}), ('motion', {})]:
            bad = copy.deepcopy(self.spec)
            bad[key] = value
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / 'bad.yaml'
                path.write_text(yaml.safe_dump(bad))
                with self.assertRaises(ValueError):
                    settings(path)
        conf = protocol(self.spec)
        self.assertEqual(conf['reference_channel'], 0)
        self.assertTrue(conf['preserve_time_of_flight'])

    def test_geometry_is_deterministic_and_independent_of_runtime(self):
        first = sample_scene(self.pair, self.spec)
        changed = copy.deepcopy(self.spec)
        changed['run'] = {'workers': 8, 'splits': ['train_large']}
        changed['mixing']['length'] = 'max'
        self.assertEqual(first, sample_scene(self.pair, changed))
        self.assertEqual(protocol(changed)['length'], 'max')
        changed['spatial']['seed'] += 1
        self.assertNotEqual(first, sample_scene(self.pair, changed))
        room = np.array(first['room_dimensions_m'])
        positions = first['microphones_m'] + [t['positions_m'][0] for t in first['trajectories']]
        self.assertTrue(np.all(np.array(positions) >= 0.3))
        self.assertTrue(np.all(np.array(positions) <= room - 0.3))

    def test_absolute_time_query_and_array_rotation(self):
        constant = {'sample_indices': [0], 'positions_m': [[1., 2., 3.]]}
        np.testing.assert_array_equal(position_at(constant, [0, 34192, 95999]), [[1., 2., 3.]] * 3)
        trajectory = {'sample_indices': [0, 256], 'positions_m': [[0., 0., 0.], [2., 4., 6.]]}
        np.testing.assert_array_equal(position_at(trajectory, 128), [1., 2., 3.])
        result = direction([0., 1., 0.], np.zeros(3), 90)
        self.assertAlmostEqual(result['azimuth_deg'], 0)
        self.assertEqual(angular_difference(359, 1), 2)

    def test_manifest_validation_and_angle_counts(self):
        scene = sample_scene(self.pair, self.spec)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'spatial.jsonl'
            path.write_text(json.dumps(scene) + '\n')
            self.assertEqual(read_scenes(path, [self.pair], self.spec), [scene])
            scene['trajectories'][0]['positions_m'][0][0] += 0.1
            path.write_text(json.dumps(scene) + '\n')
            with self.assertRaises(ValueError):
                read_scenes(path, [self.pair], self.spec)
        stats = scene_summary('test', [sample_scene(self.pair, self.spec)])
        self.assertEqual(sum(v for k, v in stats.items() if k.endswith('_count')), 1)


if __name__ == '__main__':
    unittest.main()
