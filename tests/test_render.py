"""CPU convolution, min/max calibration, PCM output, and validation tests."""
import copy
import importlib.util
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from lrs3_2mix.lists import output_pair
from lrs3_2mix.render import (convolve_sources, generate_one, mix_images,
                              output_names, read_outputs, verify_waves)
from lrs3_2mix.spatial import protocol, sample_scene, settings


@unittest.skipUnless(importlib.util.find_spec('scipy'), 'Install scipy for convolution tests')
class RenderTests(unittest.TestCase):
    def setUp(self):
        self.conf = protocol(settings(PROJECT / 'conf/mc_static.yaml'))
        self.conf['outputs'] = dict.fromkeys(self.conf['outputs'], True)
        rng = np.random.default_rng(19)
        self.signals = [rng.normal(0, .02, n) for n in (1024, 3072)]
        self.signals[0][-1] = .3
        self.signals[1][2200] = .9
        self.rirs = np.zeros((2, 1, 4, 33))
        self.rirs[:, 0, :, 3] = [[1., .8, .7, .6], [.7, 1., .8, .9]]
        self.rirs[:, 0, :, 32] = .2
        self.early = self.rirs.copy()
        self.early[:, :, :, 32] = 0
        self.pair = {'mix_id': 'test_0', 'filename': 'A_00001-B_00001_2.0000.wav',
                     'source_1_id': 'pretrain/A/00001', 'source_2_id': 'pretrain/B/00001',
                     'num_samples': '1024', 'sir_db': '2.0', 'overall_gain_db': '-2.0'}
        self.sources = {self.pair[f'source_{i}_id']:
                        {'num_samples': str(len(x)), 'wav_path': f'input{i}.wav'}
                        for i, x in enumerate(self.signals, 1)}

    def planned(self, length):
        return output_pair(self.pair, *self.sources.values(), length)

    def images(self, length):
        return (convolve_sources(self.signals, self.rirs, length),
                convolve_sources(self.signals, self.early, length))

    def test_convolution_keeps_short_source_reverb_and_stops_at_nmax(self):
        full, _ = self.images(3072)
        self.assertEqual(full.shape, (2, 3072, 4))
        for slot, signal in enumerate(self.signals):
            for channel in range(4):
                expected = np.convolve(signal, self.rirs[slot, 0, channel])
                expected = np.pad(expected, (0, max(0, 3072 - len(expected))))[:3072]
                np.testing.assert_allclose(full[slot, :, channel], expected, atol=1e-15)
        self.assertGreater(np.max(np.abs(full[0, 1024:1056])), .01)
        np.testing.assert_allclose(full[0, 1056:], 0, atol=1e-15)
        prefix = convolve_sources([x[:1024] for x in self.signals], self.rirs, 1024)
        np.testing.assert_allclose(prefix, full[:, :1024], atol=1e-15)

    def test_min_calibration_independent_output_peaks_and_metadata_checks(self):
        full, early = self.images(3072)
        short, sm = mix_images(full[:, :1024], early[:, :1024], self.planned('min'), self.conf)
        waves, details = mix_images(full, early, self.planned('max'), self.conf | {'length': 'max'})
        self.assertLess(abs(float(details['min_actual_sir_db']) - 2), .05)
        self.assertGreater(abs(float(details['actual_sir_db']) - 2), .1)
        ratios = [float(details[f'source_{i}_gain']) / float(sm[f'source_{i}_gain']) for i in (1, 2)]
        self.assertAlmostEqual(*ratios, places=13)
        self.assertLess(ratios[0], 1)
        verify_waves(short, self.planned('min') | sm, self.conf)
        record = self.planned('max') | details
        verify_waves(waves, record, self.conf)
        bad = record | {'min_actual_sir_db': str(float(details['min_actual_sir_db']) + 1)}
        with self.assertRaises(ValueError):
            verify_waves(waves, bad, self.conf)
        # Large peaks in another channel or an unsaved early component still count.
        early_loud = early.copy()
        early_loud[0, 2300, 3] = 9
        _, loud = mix_images(full, early_loud, self.planned('max'), self.conf)
        self.assertLess(float(loud['source_1_gain']), float(details['source_1_gain']))

    def test_render_write_resume_and_output_switches(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for source, signal in zip(self.sources.values(), self.signals):
                sf.write(root / source['wav_path'], signal, 16000, subtype='PCM_16')
            scene = sample_scene(self.pair, settings(PROJECT / 'conf/mc_static.yaml'))
            for mode in ('min', 'max'):
                folder = root / mode
                for name in output_names(self.conf['outputs']):
                    (folder / name).mkdir(parents=True)
                pair = self.planned(mode)
                conf = self.conf | {'length': mode}
                job = (str(root), str(folder), pair, self.sources, scene, conf, False)
                with patch('lrs3_2mix.render.generate_rirs', return_value=self.rirs), \
                     patch('lrs3_2mix.render.early_rirs', return_value=self.early):
                    record = generate_one(job)
                    self.assertEqual(generate_one(job[:-1] + (True,)), record)
                    waves = read_outputs(folder, pair, conf)
                    verify_waves(waves, record, conf)
                    self.assertEqual(waves['mix_reverb'].shape, (int(pair['num_samples']), 4))
                    if mode == 'max':
                        from lrs3_2mix.static_cli import check_one
                        check_job = (str(folder), pair, scene, record, conf, None, self.sources)
                        check_one(check_job)
                        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
                            pool.submit(check_one, check_job).result()
                            bad_record = record | {'min_actual_sir_db': '99'}
                            with self.assertRaises(ValueError):
                                pool.submit(check_one, check_job[:3] + (bad_record,) + check_job[4:]).result()
                    reduced = copy.deepcopy(conf)
                    reduced['outputs'] = {k: k == 'reverb_mixture' for k in conf['outputs']}
                    other = root / (mode + '_mix_only')
                    (other / 'mix_reverb').mkdir(parents=True)
                    same = generate_one((str(root), str(other), pair, self.sources, scene, reduced, False))
                    self.assertEqual(same, record)
                    np.testing.assert_array_equal(read_outputs(other, pair, reduced)['mix_reverb'], waves['mix_reverb'])
                bad = waves['mix_reverb'].copy()
                bad[10, 0] += 10
                sf.write(folder / 'mix_reverb' / pair['filename'], bad, 16000, subtype='PCM_16')
                with patch('lrs3_2mix.render.generate_rirs', return_value=self.rirs), \
                     patch('lrs3_2mix.render.early_rirs', return_value=self.early):
                    with self.assertRaises(ValueError):
                        generate_one(job[:-1] + (True,))

    def test_room_attenuation_is_not_a_dry_source_silence_test(self):
        full, early = self.images(1024)
        expected, _ = mix_images(full, early, self.planned('min'), self.conf)
        # Valid dry speech can fall below -80 dBFS after acoustic attenuation.
        quiet, _ = mix_images(full * 1e-4, early * 1e-4, self.planned('min'), self.conf)
        for name in expected:
            np.testing.assert_allclose(quiet[name].astype(float), expected[name], atol=1)
        with self.assertRaises(ValueError):
            mix_images(np.zeros_like(full), early, self.planned('min'), self.conf)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for source in self.sources.values():
                sf.write(root / source['wav_path'], np.zeros(int(source['num_samples'])),
                         16000, subtype='PCM_16')
            from lrs3_2mix.render import render_arrays
            with patch('lrs3_2mix.render.generate_rirs') as generate:
                with self.assertRaisesRegex(ValueError, 'Dry-source'):
                    render_arrays(root, self.planned('min'), self.sources, {}, self.conf)
                generate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
