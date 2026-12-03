import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from utils.run_metadata import collect_runtime, sha256_file, write_metadata


class RunMetadataTests(unittest.TestCase):
    def test_snapshot_allowlist_and_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / 'config.json'
            config.write_bytes(b'{"seed":2222}')
            with patch.dict(os.environ, {'RUN_PURPOSE': 'repeat', 'PRIVATE_TOKEN': 'do-not-record'}):
                runtime = collect_runtime(root)
            self.assertEqual(runtime['environment']['RUN_PURPOSE'], 'repeat')
            self.assertNotIn('PRIVATE_TOKEN', runtime['environment'])
            self.assertEqual(sha256_file(config), hashlib.sha256(config.read_bytes()).hexdigest())
            output = root / 'run_metadata.json'
            with contextlib.redirect_stdout(io.StringIO()) as log:
                write_metadata(output, {'runtime': runtime, 'seed': 2222}, 'RUN_METADATA')
            self.assertEqual(json.loads(output.read_text())['seed'], 2222)
            self.assertIn('[RUN_METADATA]', log.getvalue())
            self.assertFalse(output.with_suffix('.json.tmp').exists())


if __name__ == '__main__':
    unittest.main()
