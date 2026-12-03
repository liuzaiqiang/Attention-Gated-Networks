import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from native_run import prepare, verify_native_layout
from project_paths import resolve_data_path, resolve_pretrained_path


class TestNativeRun(unittest.TestCase):
    def test_layout_paths_and_reservation(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            data = base / 'data' / 'ken_abdominal_ct'
            for split in ('train', 'validation', 'test'):
                for kind in ('image', 'label'):
                    p = data / split / kind / (split + '.nii.gz')
                    p.parent.mkdir(parents=True)
                    p.write_bytes(b'placeholder, not NIfTI')
            config = {'model': {'type':'seg','tensor_dim':'3D','isTrain':True,'continue_train':False,
                                'model_type':'unet_ct_multi_att_dsv','lr_rate':0.0001,'feature_scale':4,'criterion':'dice_loss'},
                      'training': {'arch_type':'acdc_sax','batchSize':2,'n_epochs':1000},
                      'data_path': {'acdc_sax':'ken_abdominal_ct'},
                      'augmentation': {'acdc_sax':{'patch_size':[160,160,96]}}}
            src = base / 'config.json'
            src.write_text(json.dumps(config))
            with patch.dict('os.environ', {'DATA_ROOT':str(base/'data'), 'PRETRAINED_DIR':str(base/'weights')}):
                self.assertEqual(resolve_data_path('ken_abdominal_ct'), data)
                with self.assertRaises(FileNotFoundError):
                    resolve_pretrained_path('missing.pth')
                first = prepare(src, base / 'out')
                second = prepare(src, base / 'out')
                self.assertNotEqual(first, second)
                effective = json.loads((first/'config.json').read_text())
                self.assertEqual(Path(effective['model']['checkpoints_dir'])/effective['model']['experiment_name'], first)
                self.assertIn('lr_0.0001', first.parts)
                self.assertEqual(json.loads((first/'preflight.json').read_text())['counts'], {'train':1,'validation':1,'test':1})
                (data/'test'/'label'/'test.nii.gz').unlink()
                with self.assertRaises(ValueError):
                    verify_native_layout(data)


if __name__ == '__main__':
    unittest.main()
