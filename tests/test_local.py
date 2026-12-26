"""No user images or model downloads. Only temporary isolated inputs and caches."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from PIL import Image

SCRIPTS=Path(__file__).resolve().parents[1]/'skills'/'galgame-gpu-review'/'scripts'
sys.path.insert(0,str(SCRIPTS))
import prepare


class Checks(unittest.TestCase):
    def setUp(self):
        work=tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root=Path(work.name)
        self.env=dict(os.environ,VN_GPU_HOME=str(self.root/'private'),PYTHONUTF8='1')

    def run_tool(self,name,*args,code=0):
        r=subprocess.run([sys.executable,'-B',str(SCRIPTS/name),*map(str,args)],
                         cwd=self.root,env=self.env,text=True,encoding='utf8',capture_output=True,timeout=30)
        self.assertEqual(r.returncode,code,r.stderr)
        return r.stdout

    def test_pairs_and_fallback(self):
        a,b=self.root/'reference',self.root/'port'
        for d in (a,b):
            d.mkdir()
            Image.new('RGB',(32,32),'black').save(d/'01.png')
        Image.new('RGB',(32,32),'white').save(a/'02.png')
        Image.new('RGBA',(32,32),(0,0,0,0)).save(a/'03.png')
        Image.new('RGBA',(32,32),(0,0,0,255)).save(b/'03.png')
        Image.new('RGB',(20,30),'white').save(a/'04.png')
        Image.new('RGB',(32,32),'white').save(b/'04.png')
        manifest=self.root/'frames.json'
        self.run_tool('prepare.py','pairs',a,b,manifest)
        cfg=json.loads(manifest.read_text('utf8'))
        self.assertEqual(len(cfg['pairs']),4)
        cfg['pairs'].append(dict(original=str(a/'01.png'),port=str(b/'01.png'),
                                 expected_id='one',observed_id='two'))
        manifest.write_text(json.dumps(cfg),encoding='utf8')
        self.run_tool('review.py',manifest,'--mechanical','--output','out',code=2)
        report=json.loads((self.root/'out/review.json').read_text('utf8'))
        self.assertEqual([r['reason'] for r in report['rows']],['exact','missing','alpha','size','asset'])
        self.assertEqual(report['stats']['inferences'],0)
        self.assertTrue((self.root/'private/vision.sqlite3').is_file())
        self.assertNotIn(str(a),(self.root/'out/brief.txt').read_text('utf8'))

    def test_cache_and_expected_state(self):
        code="""
import numpy as np
from unittest.mock import patch
from vision_cache import Review
a=np.zeros((16,16,4),dtype=np.uint8)
b=a.copy()
b[3,4,2]=200
with Review() as first:
    first.engine=type('Fake',(),{'compare':lambda *args:dict(issue='uncertain',local_usage={})})()
    assert not first.compare(a,b,'expected')['cached']
with Review() as second:
    second.engine=first.engine
    assert second.compare(a,b,'expected')['cached']
    assert not second.compare(a,b,'new state')['cached']
    assert second.stats['inferences']==1 and second.stats['reused']==1
"""
        r=subprocess.run([sys.executable,'-B','-c',code],cwd=SCRIPTS,env=self.env,capture_output=True)
        self.assertEqual(r.returncode,0,r.stderr)

    def test_verified_provisioning(self):
        zipbuf=io.BytesIO()
        with zipfile.ZipFile(zipbuf,'w') as z:z.writestr('test.dll',b'fake')
        prefix='https://github.com/ggml-org/llama.cpp/releases/download/example/'
        model='https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/test/'
        def sha(data):return hashlib.sha256(data).hexdigest()
        data={prefix+'bundle.zip':zipbuf.getvalue(),model+'model.gguf':b'abc'}
        lock=dict(release=prefix+'bundle.zip',model=model,archive_sha256=sha(zipbuf.getvalue()))
        files={'b8500/test.dll':[4,sha(b'fake')],'model.gguf':[3,sha(b'abc')]}
        with patch.multiple(prepare,FILES=files,LOCK=lock,ASSETS=self.root), \
             patch.object(prepare,'urlopen',side_effect=lambda url,timeout:io.BytesIO(data[url])) as net, \
             patch.object(prepare,'os',name='nt') as host:
            host.name='nt'
            prepare.install()
            prepare.install()
            self.assertEqual(net.call_count,2)
            (self.root/'model.gguf').write_bytes(b'bad')
            with self.assertRaises(FileExistsError):prepare.install()
            self.assertEqual((self.root/'model.gguf').read_bytes(),b'bad')


if __name__=='__main__':unittest.main()
