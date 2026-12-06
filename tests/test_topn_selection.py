import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from utils.topn_selection import TopN, should_enter, candidate_name


class TopNTests(unittest.TestCase):
    def test_dynamic_board_and_no_test_on_rejection(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            board=TopN(root,1,2,80.0)
            calls=[]
            def evaluate():
                calls.append(1)
                # Deliberately poor test Dice: it must not control ranking.
                return dict(mean_dice=0.2,mean_hd95=12.3456,mean_iou=0.1,mean_asd=3.0,per_case=[],per_class=[[0.2,12.3456,0.1,3.0]]*8)
            def save(p):
                p.write_bytes(b"mock weight")
            for epoch, score in enumerate([.79,.80,.81,.80,.82,.82,.83],1):
                board.observe(epoch,score,evaluate,save)
            self.assertEqual(len(calls),5)
            self.assertEqual([x["epoch"] for x in board.board],[7,5])
            self.assertEqual(len(list(root.glob("*.pth"))),2)
            self.assertEqual(len(board.history.read_text().splitlines()),5)
            self.assertEqual(json.loads(board.manifest.read_text())["entries"],board.board)
            self.assertEqual(len(board.validation.read_text().splitlines()),8)
            self.assertFalse(should_enter(.82,board.board,2,80.0))
            self.assertEqual(candidate_name(7,.2,12.3456,[[.2]]*8),"epoch_007_dice_20.00_hd95_12.35_Aorta20.00_GB20.00_KL20.00_KR20.00_Liver20.00_PC20.00_SP20.00_SM20.00.pth")
    def test_disabled_and_failed_full_eval(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            board=TopN(root,0,2,0.)
            def no_test():
                raise AssertionError("test must not run")
            board.observe(1,.5,no_test,lambda p:p.write_bytes(b"first"))
            board.observe(2,.5,no_test,lambda p:p.write_bytes(b"second"))
            self.assertEqual((root/"best.pth").read_bytes(),b"first")
        with TemporaryDirectory() as folder:
            board=TopN(folder,1,2,0.)
            with self.assertRaises(AssertionError):
                board.observe(1,.5,no_test,lambda p:p.write_bytes(b"wrong"))
            self.assertEqual(board.board,[])
            self.assertEqual(list(Path(folder).glob("*.pth")),[])


if __name__ == "__main__":
    unittest.main()
