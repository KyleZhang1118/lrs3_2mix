import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf
import yaml

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from lrs3_2mix.audio import render_arrays
from lrs3_2mix.cli import write_csv
from lrs3_2mix.lists import config, filename, load, overall_gain, read_csv, settings, PAIR_FIELDS, SOURCE_FIELDS


class MonoTests(unittest.TestCase):
    def test_gain_is_common_before_quantization(self):
        conf=config(PROJECT/'conf/mono.yaml')
        rng=np.random.default_rng(7)
        x,y=rng.normal(0,.02,(2,64000))
        for sir in (-5.,0.,5.):
            full,meta=render_arrays(x,y,sir,0.,conf)
            quiet,info=render_arrays(x,y,sir,-6.,conf)
            self.assertLess(abs(float(info['actual_sir_db'])-sir),.001)
            factor=10**(-6/20)
            self.assertAlmostEqual(float(info['source_1_gain'])/float(meta['source_1_gain']),factor,places=13)
            # Joint normalized peak follows the sampled gain, not another normalization.
            peak=max(np.abs(v.astype(np.int32)).max() for v in quiet.values())/32768
            self.assertAlmostEqual(peak,.95*factor,delta=1/32768)
            self.assertTrue(np.array_equal(quiet['s1'],np.rint(x*float(info['source_1_gain'])*32768).astype(np.int16)))
            error=quiet['mix'].astype(np.int32)-quiet['s1'].astype(np.int32)-quiet['s2'].astype(np.int32)
            self.assertLessEqual(np.abs(error).max(),1)
        with self.assertRaises(ValueError):render_arrays(x,np.zeros_like(y),0.,-3.,conf)

    def fixture(self,root):
        lists=root/'lists';lists.mkdir();inputs=root/'inputs'
        sources=[]
        for i in range(10):
            key=f'pretrain/Speaker{i}/00001';n=64000+i*1024
            relative='wav/'+key+'.wav';p=inputs/relative;p.parent.mkdir(parents=True)
            x=np.random.default_rng(i).normal(0,.03,n)
            if i==1:x[64000:]*=8  # Tail affects max peak control, never min.
            sf.write(p,x,16000,subtype='PCM_16')
            sources.append(dict(zip(SOURCE_FIELDS,[key,f'Speaker{i}',str(n),'16000',relative])))
        write_csv(lists/'sources.csv',sources,SOURCE_FIELDS)
        for split,indices in [('train',[(0,1),(2,3)]),('val',[(4,5)]),('test',[(6,7)])]:
            rows=[]
            for j,(a,b) in enumerate(indices):
                mix_id=f'{split}_{j}';row={'mix_id':mix_id,'source_1_id':sources[a]['source_id'],
                    'source_2_id':sources[b]['source_id'],'num_samples':sources[a]['num_samples'],
                    'sir_db':'-1.493221','overall_gain_db':f'{overall_gain(mix_id,42):.6f}'}
                row['filename']=filename(row);rows.append(row)
            write_csv(lists/(split+'.csv'),rows,PAIR_FIELDS)
        large=read_csv(lists/'train.csv')
        row={'mix_id':'large_extra','source_1_id':sources[8]['source_id'],
             'source_2_id':sources[9]['source_id'],'num_samples':sources[8]['num_samples'],
             'sir_db':'2.250000','overall_gain_db':f'{overall_gain("large_extra",42):.6f}'}
        row['filename']=filename(row)
        write_csv(lists/'train_large.csv',large+[row],PAIR_FIELDS)
        return lists,inputs

    def invoke(self,script,lists,inputs,output,extra=(),code=0):
        cmd=[sys.executable,str(PROJECT/'scripts'/script),'--lists',str(lists),
             '--output-root',str(output),'--lrs3-root',str(inputs),*extra]
        result=subprocess.run(cmd,capture_output=True,text=True,cwd=PROJECT)
        self.assertEqual(result.returncode,code,result.stdout+result.stderr)
        return result

    def test_end_to_end_parallel_resume_and_check(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);lists,inputs=self.fixture(root);out=root/'audio';serial=root/'serial'
            self.invoke('generate.py',lists,inputs,out,('--workers','2'))
            self.invoke('check.py',lists,inputs,out)
            self.invoke('check.py',lists,inputs,out,('--workers','1'))
            self.invoke('generate.py',lists,inputs,serial,('--workers','1'))
            paths=list(out.rglob('*.wav'));before={p:p.stat().st_mtime_ns for p in paths}
            for p in paths:self.assertEqual(p.read_bytes(),(serial/p.relative_to(out)).read_bytes())
            metadata=(out/'train/metadata.csv').read_bytes()
            self.invoke('generate.py',lists,inputs,out,('--workers','2','--resume'))
            self.assertEqual(before,{p:p.stat().st_mtime_ns for p in paths})
            self.assertEqual(metadata,(out/'train/metadata.csv').read_bytes())
            self.invoke('generate.py',lists,inputs,out,('--limit','1','--resume'),2)
            self.assertEqual(metadata,(out/'train/metadata.csv').read_bytes())
            missing=paths[0];original=missing.read_bytes();missing.unlink()
            self.invoke('generate.py',lists,inputs,out,('--resume','--workers','1'))
            self.assertEqual(missing.read_bytes(),original)
            # No hidden per-sample records or permanent lock/report files.
            self.assertEqual({p.name for p in out.iterdir()},
                {'config.yaml','sources.csv','summary.csv','train','val','test'})
            self.assertEqual({p.name for p in (out/'train').iterdir()}, {'mix','s1','s2','metadata.csv'})
            damaged=paths[-1]
            with sf.SoundFile(damaged,'r+') as stream:
                sample=stream.read(1,dtype='int16');stream.seek(0);stream.write(-sample)
            self.invoke('check.py',lists,inputs,out,code=2)
            self.invoke('generate.py',lists,inputs,out,('--resume','--workers','1'),2)

    def test_list_isolation_and_seed_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);lists,_=self.fixture(root);conf=config(PROJECT/'conf/mono.yaml')
            load(lists,conf)
            rows=read_csv(lists/'train.csv');rows[0]['overall_gain_db']='0.000000'
            write_csv(lists/'train.csv',rows,PAIR_FIELDS)
            with self.assertRaisesRegex(ValueError,'seed'):load(lists,conf)

    def test_train_large_nesting_and_append(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);lists,inputs=self.fixture(root);out=root/'audio'
            self.invoke('generate.py',lists,inputs,out,('--workers','1'))
            self.assertFalse((out/'train_large').exists())
            self.assertEqual(len(read_csv(out/'sources.csv')),8)
            before={p:p.stat().st_mtime_ns for p in out.rglob('*.wav')}
            self.invoke('generate.py',lists,inputs,out,('--splits','train_large','--resume','--workers','2'))
            self.assertEqual(before,{p:p.stat().st_mtime_ns for p in before})
            self.assertEqual(len(read_csv(out/'sources.csv')),10)
            for row in read_csv(lists/'train.csv'):
                for name in ('mix','s1','s2'):
                    self.assertEqual((out/'train'/name/row['filename']).read_bytes(),
                                     (out/'train_large'/name/row['filename']).read_bytes())
            self.invoke('check.py',lists,inputs,out,('--splits','train','train_large','val','test','--workers','2'))
            large=read_csv(lists/'train_large.csv')
            large[0]['sir_db']='1.000000';large[0]['filename']=filename(large[0])
            write_csv(lists/'train_large.csv',large,PAIR_FIELDS)
            with self.assertRaises(ValueError):load(lists,config(PROJECT/'conf/mono.yaml'))

    def test_config_execution_settings_and_fixed_protocol(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);lists,inputs=self.fixture(root);output=root/'configured'
            spec=settings(PROJECT/'conf/mono.yaml')
            spec['input']={'root':'inputs','lists':'lists'}
            spec['output']={'root':'configured'};spec['run']['workers']=1
            path=root/'mono.yaml';path.write_text(yaml.safe_dump(spec),encoding='utf-8')
            def invoke(extra,code=0):
                result=subprocess.run([sys.executable,str(PROJECT/'scripts/generate.py'),
                    '--config',str(path),*extra],capture_output=True,text=True,cwd=PROJECT)
                self.assertEqual(result.returncode,code,result.stdout+result.stderr)
            invoke([])
            before={p:p.read_bytes() for p in output.rglob('*.wav')}
            spec['run']['workers']=2;path.write_text(yaml.safe_dump(spec),encoding='utf-8')
            invoke(['--resume'])
            self.assertEqual(before,{p:p.read_bytes() for p in output.rglob('*.wav')})
            invoke(['--resume','--workers','1'])
            self.invoke('check.py',lists,inputs,output)
            spec['mixing']['overall_gain']['seed']=41
            path.write_text(yaml.safe_dump(spec),encoding='utf-8')
            invoke(['--resume'],2)
            spec['mixing']['overall_gain']['seed']=42;spec['run']['workers']=0
            path.write_text(yaml.safe_dump(spec),encoding='utf-8')
            invoke([],2)

    def test_config_split_selection_and_cli_precedence(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);lists,inputs=self.fixture(root)
            spec=settings(PROJECT/'conf/mono.yaml')
            spec['input']={'root':'inputs','lists':'lists'}
            spec['output']={'root':'large'}
            spec['run']={'workers':1,'splits':['train_large']}
            path=root/'mono.yaml';path.write_text(yaml.safe_dump(spec),encoding='utf-8')
            def invoke(script,extra=()):
                result=subprocess.run([sys.executable,str(PROJECT/'scripts'/script),
                    '--config',str(path),*extra],cwd=PROJECT,capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                return result.stdout
            invoke('generate.py')
            self.assertEqual({p.name for p in (root/'large').iterdir()},
                             {'config.yaml','sources.csv','summary.csv','train_large'})
            invoke('check.py',('--lrs3-root',str(inputs)))
            invoke('generate.py',('--splits','train','--output-root',str(root/'ordinary')))
            self.assertEqual({p.name for p in (root/'ordinary').iterdir()},
                             {'config.yaml','sources.csv','summary.csv','train'})
            invoke('check.py',('--splits','train','--output-root',str(root/'ordinary'),'--lrs3-root',str(inputs)))
            rows=list(csv.DictReader(invoke('statistics.py').splitlines()))
            self.assertEqual([r['split'] for r in rows],['train_large'])
            rows=list(csv.DictReader(invoke('statistics.py',('--splits','val','test')).splitlines()))
            self.assertEqual([r['split'] for r in rows],['val','test'])
            for invalid in ([], 'train', ['unknown'], ['train','train'], [42], [None], None, {}):
                spec['run']['splits']=invalid
                path.write_text(yaml.safe_dump(spec),encoding='utf-8')
                with self.assertRaisesRegex(ValueError,'run.splits'):settings(path)
            del spec['run']['splits']
            path.write_text(yaml.safe_dump(spec),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'run'):settings(path)

    def test_min_ignores_tail_and_max_uses_full_peak(self):
        conf = config(PROJECT/'conf/mono.yaml')
        rng = np.random.default_rng(71)
        x = rng.normal(0,.01,64000)
        y = rng.normal(0,.01,96000)
        y[70000] = .99
        short, sm = render_arrays(x,y,2.5,-2.,conf)
        prefix, pm = render_arrays(x,y[:len(x)],2.5,-2.,conf)
        full, fm = render_arrays(x,y,2.5,-2.,conf | {'length':'max'})
        for name in short:
            np.testing.assert_array_equal(short[name],prefix[name])
        self.assertEqual(sm,pm)
        np.testing.assert_array_equal(full['s1'][len(x):],0)
        ratio1=float(fm['source_1_gain'])/float(sm['source_1_gain'])
        ratio2=float(fm['source_2_gain'])/float(sm['source_2_gain'])
        self.assertAlmostEqual(ratio1,ratio2,places=13)
        self.assertLess(ratio1,1)
        self.assertLess(abs(float(fm['min_actual_sir_db'])-2.5),.05)
        self.assertGreater(abs(float(fm['actual_sir_db'])-2.5),.01)
        peak=max(np.abs(v.astype(np.int32)).max() for v in full.values())/32768
        self.assertLessEqual(peak,.95*10**(-2/20)+1/32768)

    def test_independent_min_max_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);lists,inputs=self.fixture(root)
            short=root/'min';full=root/'max'
            spec=settings(PROJECT/'conf/mono.yaml')
            spec['mixing']['length']='max'
            max_config=root/'mono.yaml'
            max_config.write_text(yaml.safe_dump(spec),encoding='utf-8')
            extra=('--config',str(max_config),'--workers','2')
            self.invoke('generate.py',lists,inputs,short,('--workers','1'))
            self.invoke('generate.py',lists,inputs,full,extra)
            self.invoke('check.py',lists,inputs,full,extra)
            saw_different_gain=False
            for split in ['train','val','test']:
                for a,b in zip(read_csv(short/split/'metadata.csv'),read_csv(full/split/'metadata.csv')):
                    self.assertEqual(a['min_num_samples'],b['min_num_samples'])
                    ratio1=float(b['source_1_gain'])/float(a['source_1_gain'])
                    ratio2=float(b['source_2_gain'])/float(a['source_2_gain'])
                    self.assertAlmostEqual(ratio1,ratio2,places=13)
                    saw_different_gain|=abs(ratio1-1)>1e-9
            self.assertTrue(saw_different_gain)
            first=read_csv(short/'train/metadata.csv')[0]
            self.assertEqual(first['num_samples'],'64000')
            self.assertEqual(first['min_num_samples'],'64000')


if __name__=='__main__':unittest.main()
