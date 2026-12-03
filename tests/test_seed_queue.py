"""Integration tests of real Shell launchers using a fake Conda/Python; no GPU or data."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SeedQueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.logs = self.root / 'logs'
        base = self.root / 'conda'
        prefix = base / 'envs' / 'AttentionUNet'
        (base / 'etc/profile.d').mkdir(parents=True)
        (base / 'etc/profile.d/conda.sh').write_text('conda() { return 0; }\n')
        (prefix / 'bin').mkdir(parents=True)
        fake = prefix / 'bin/python'
        fake.write_text('''#!/usr/bin/env bash
set -eu
seed=""
while (( $# )); do
  if [[ "$1" == --seed ]]; then seed="$2"; shift; fi
  shift
done
printf 'START %s\\n' "$seed" >> "$EVENTS"
sleep "${FAKE_DELAY:-0.1}"
printf 'END %s\\n' "$seed" >> "$EVENTS"
if [[ "$seed" == "${FAIL_SEED:-none}" ]]; then exit 7; fi
''')
        fake.chmod(0o755)
        self.env = {**os.environ, 'CONDA_BASE':str(base), 'CONDA_ENV_PREFIX':str(prefix),
                    'QUEUE_LOG_ROOT':str(self.logs), 'LOG_DIR':str(self.logs),
                    'EVENTS':str(self.root/'events'), 'RUN_MODE':'train', 'CONTINUE_ON_ERROR':'0'}
        for name in ('FAIL_SEED','FAKE_DELAY','QUEUE_DIR'):
            self.env.pop(name,None)

    def submit(self,*seeds,**overrides):
        result=subprocess.run(['bash',str(ROOT/'sh/run_seed_queue.sh'),'synapse',*map(str,seeds)],
                              env={**self.env,**overrides},capture_output=True,text=True,timeout=5)
        self.assertEqual(result.returncode,0,result.stderr)
        return next(self.logs.glob('seed_queue_synapse_*'))

    def finished(self,folder):
        until=time.monotonic()+10
        while time.monotonic()<until:
            p=folder/'exitcode'
            if p.exists() and p.read_text().strip():
                return int(p.read_text())
            time.sleep(.025)
        self.fail('queue did not finish: '+(folder/'queue.log').read_text())

    def events(self):
        return (self.root/'events').read_text().splitlines()

    def test_serial_success(self):
        folder=self.submit(2222,3407,5678)
        self.assertEqual(self.finished(folder),0)
        self.assertEqual(self.events(),['START 2222','END 2222','START 3407','END 3407','START 5678','END 5678'])
        self.assertEqual(len(list(self.logs.glob('synapse_seed_*.log'))),3)
        self.assertIn('5678\ttrain\tSUCCESS\t0',(folder/'summary.tsv').read_text())

    def test_stop_on_failure(self):
        folder=self.submit(1,2,3,FAIL_SEED='2')
        self.assertEqual(self.finished(folder),7)
        self.assertEqual(self.events(),['START 1','END 1','START 2','END 2'])

    def test_continue_on_failure(self):
        folder=self.submit(1,2,3,FAIL_SEED='2',CONTINUE_ON_ERROR='1')
        self.assertEqual(self.finished(folder),1)
        self.assertEqual(self.events()[-2:],['START 3','END 3'])
        self.assertIn('2\ttrain\tFAILED\t7',(folder/'summary.tsv').read_text())

    def test_reject_invalid_input(self):
        for args in (['acdc','1'],['synapse','-1'],['synapse','1','01'],['synapse','4294967296']):
            result=subprocess.run(['bash',str(ROOT/'sh/run_seed_queue.sh'),*args],env=self.env,
                                  capture_output=True,text=True,timeout=5)
            self.assertEqual(result.returncode,2,args)
        self.assertFalse((self.root/'events').exists())

    def test_stop_signal(self):
        folder=self.submit(1,2,FAKE_DELAY='5')
        until=time.monotonic()+3
        while time.monotonic()<until and not (self.root/'events').exists(): time.sleep(.025)
        self.assertTrue((self.root/'events').exists())
        os.kill(int((folder/'queue.pid').read_text()),15)
        self.assertEqual(self.finished(folder),143)
        self.assertEqual(self.events(),['START 1'])
        self.assertIn('1\ttrain\tCANCELLED\t143',(folder/'summary.tsv').read_text())


if __name__=='__main__':
    unittest.main()
