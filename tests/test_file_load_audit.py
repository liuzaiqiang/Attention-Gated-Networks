import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from utils.file_load_audit import audit_load, load_weights, new_load_flag, read_json


class LoadAuditTests(unittest.TestCase):
    def test_first_success_and_repeated_failures(self):
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()) as log:
            path = Path(root)/"config.json"
            path.write_text('{"seed":2222}')
            self.assertEqual(read_json(path), {"seed":2222})
            read_json(path)
            path.write_text("broken")
            for _ in range(2):
                with self.assertRaises(json.JSONDecodeError):
                    read_json(path)
            text = log.getvalue()
            self.assertEqual(text.count("[FILE_LOAD_OK]"), 1)
            self.assertEqual(text.count("[FILE_LOAD_FAILED]"), 2)
            self.assertIn(str(path), text)

    def test_shared_first_sample_flag(self):
        flag = new_load_flag()
        with contextlib.redirect_stdout(io.StringIO()) as log:
            for name in ("a.npz", "b.npz", "a.npz"):
                with audit_load("train_npz", name, flag=flag) as info:
                    info["shape"] = [224,224]
            with self.assertRaises(OSError):
                with audit_load("train_npz", "bad.npz", flag=flag):
                    raise OSError("read failed")
        self.assertEqual(log.getvalue().count("[FILE_LOAD_OK]"), 1)
        self.assertEqual(log.getvalue().count("[FILE_LOAD_FAILED]"), 1)

    def test_checkpoint_applied_partial_and_failure(self):
        import torch
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()) as log:
            path = Path(root)/"full.pth"
            model = torch.nn.Linear(2,1)
            torch.save(model.state_dict(), path)
            load_weights(model, path, torch, strict=True, map_location="cpu", weights_only=True)
            load_weights(model, path, torch, strict=True, map_location="cpu", weights_only=True)
            partial = Path(root)/"partial.pth"
            torch.save({"weight":model.weight.detach().clone()}, partial)
            load_weights(model, partial, torch, strict=False, map_location="cpu", weights_only=True)
            with self.assertRaises(RuntimeError):
                load_weights(model, partial, torch, strict=True, map_location="cpu", weights_only=True)
            with self.assertRaises(FileNotFoundError):
                load_weights(model, Path(root)/"missing.pth", torch, strict=True, map_location="cpu", weights_only=True)
        self.assertEqual(log.getvalue().count("[FILE_LOAD_OK]"), 1)
        self.assertEqual(log.getvalue().count("[FILE_LOAD_PARTIAL]"), 1)
        self.assertEqual(log.getvalue().count("[FILE_LOAD_FAILED]"), 2)
        self.assertIn('"missing_keys": ["bias"]', log.getvalue())


if __name__ == "__main__":
    unittest.main()
