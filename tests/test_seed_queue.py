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
phase=train
run=""
while (( $# )); do
  case "$1" in
    test_synapse.py) phase=test ;;
    --seed|--expected-seed) seed="$2"; shift ;;
    --run-dir) run="$2"; shift ;;
  esac
  shift
done
if [[ "$phase" == test ]]; then
  printf "%s\\n" "$run" >> "$EVENTS.test_runs"
  printf 'TEST_START %s\\n' "$seed" >> "$EVENTS"
  sleep "${FAKE_TEST_DELAY:-0.1}"
  printf 'TEST_END %s\\n' "$seed" >> "$EVENTS"
  if [[ "$seed" == "${FAIL_TEST_SEED:-none}" ]]; then exit 8; fi
  exit 0
fi
run="$(mktemp -d "$(dirname "$EVENTS")/run_${seed}_XXXXXXXX")"
printf '[RUN] %s\\n' "$run"
printf 'START %s\\n' "$seed" >> "$EVENTS"
sleep "${FAKE_DELAY:-0.1}"
printf 'END %s\\n' "$seed" >> "$EVENTS"
if [[ "$seed" == "${FAIL_SEED:-none}" ]]; then exit 7; fi
''')
        fake.chmod(0o755)
        self.env = {**os.environ, 'CONDA_BASE':str(base), 'CONDA_ENV_PREFIX':str(prefix),
                    'QUEUE_LOG_ROOT':str(self.logs), 'LOG_DIR':str(self.logs),
                    'EVENTS':str(self.root/'events'), 'RUN_MODE':'train', 'CONTINUE_ON_ERROR':'0',
                    'QUEUE_TEST_ENABLED':'1', 'CUDA_VISIBLE_DEVICES':'0', 'QUEUE_LOCK_ROOT':str(self.root/'locks')}
        for name in ('FAIL_SEED','FAKE_DELAY','QUEUE_DIR','FAIL_TEST_SEED','FAKE_TEST_DELAY'):
            self.env.pop(name,None)

    def submit(self,*seeds,**overrides):
        previous=set(self.logs.glob('seed_queue_synapse_*'))
        result=subprocess.run(['bash',str(ROOT/'sh/run_seed_queue.sh'),'synapse',*map(str,seeds)],
                              env={**self.env,**overrides},capture_output=True,text=True,timeout=5)
        self.assertEqual(result.returncode,0,result.stderr)
        return next(iter(set(self.logs.glob('seed_queue_synapse_*'))-previous))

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
        self.assertEqual(self.events(),['START 2222','END 2222','TEST_START 2222','TEST_END 2222','START 3407','END 3407','TEST_START 3407','TEST_END 3407','START 5678','END 5678','TEST_START 5678','TEST_END 5678'])
        self.assertEqual(len(list(self.logs.glob('synapse_seed_*.log'))),3)
        self.assertEqual(len(list(self.logs.glob('test_synapse_seed_*.log'))),3)
        self.assertIn('5678\ttrain\tSUCCESS\t0',(folder/'summary.tsv').read_text())

    def test_repeated_seed_runs_independently(self):
        folder=self.submit(2222,2222,3407,2222)
        self.assertEqual(self.finished(folder),0)
        expected=[]
        for seed in (2222,2222,3407,2222):
            expected.extend([f'START {seed}',f'END {seed}',f'TEST_START {seed}',f'TEST_END {seed}'])
        self.assertEqual(self.events(),expected)
        refs=sorted(folder.glob('*_seed_*.train_log'))
        self.assertEqual(len(refs),4)
        logs=[Path(ref.read_text().strip()) for ref in refs]
        self.assertEqual(len(set(logs)),4)
        runs=[next(line[6:] for line in log.read_text().splitlines() if line.startswith('[RUN] ')) for log in logs]
        self.assertEqual(len(set(runs)),4)
        self.assertEqual((self.root/'events.test_runs').read_text().splitlines(),runs)
        rows=(folder/'summary.tsv').read_text().splitlines()
        timestamps=[row.split('\t')[-1] for row in rows[1:]]
        self.assertEqual(len(set(timestamps)),4)
        self.assertTrue(all(len(value)==14 and value.isdigit() for value in timestamps))
        self.assertEqual([ref.name.split('_seed_')[0] for ref in refs],timestamps)

    def test_stop_on_failure(self):
        folder=self.submit(1,2,3,FAIL_SEED='2')
        self.assertEqual(self.finished(folder),7)
        self.assertEqual(self.events(),['START 1','END 1','TEST_START 1','TEST_END 1','START 2','END 2'])

    def test_continue_on_failure(self):
        folder=self.submit(1,2,3,FAIL_SEED='2',CONTINUE_ON_ERROR='1')
        self.assertEqual(self.finished(folder),1)
        self.assertEqual(self.events()[-2:],['TEST_START 3','TEST_END 3'])
        self.assertIn('2\ttrain\tFAILED\t7',(folder/'summary.tsv').read_text())

    def test_test_failure_stops_queue(self):
        folder=self.submit(1,2,FAIL_TEST_SEED='1')
        self.assertEqual(self.finished(folder),8)
        self.assertEqual(self.events(),['START 1','END 1','TEST_START 1','TEST_END 1'])

    def test_concurrent_gpu_queues_allowed(self):
        first=self.submit(1,FAKE_DELAY='2',QUEUE_TEST_ENABLED='0')
        until=time.monotonic()+3
        while time.monotonic()<until and not (self.root/'events').exists(): time.sleep(.025)
        self.assertTrue((self.root/'events').exists())
        second=self.submit(2,QUEUE_TEST_ENABLED='0')
        self.assertEqual(self.finished(second),0)
        self.assertEqual(self.finished(first),0)
        events=self.events()
        self.assertCountEqual(events,['START 1','END 1','START 2','END 2'])
        self.assertLess(events.index('START 2'),events.index('END 1'))

    def test_manual_test_returns_and_records_status(self):
        ckpt=self.root/'example.pth'
        ckpt.write_bytes(b'mock')
        result=subprocess.run(['bash',str(ROOT/'sh/start_test_synapse.sh')],
                              env={**self.env,'CKPT':str(ckpt),'FAKE_TEST_DELAY':'0.5'},
                              capture_output=True,text=True,timeout=3)
        self.assertEqual(result.returncode,0,result.stderr)
        log=next(self.logs.glob('test_synapse_seed_*.log'))
        self.assertTrue(log.with_suffix('.pid').exists())
        until=time.monotonic()+4
        status=log.with_suffix('.exitcode')
        while time.monotonic()<until and not status.exists(): time.sleep(.025)
        self.assertEqual(status.read_text().strip(),'0')

    def test_reject_invalid_input(self):
        for args in (['acdc','1'],['synapse','-1'],['synapse','4294967296']):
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
