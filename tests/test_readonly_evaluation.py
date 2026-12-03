import unittest
import torch
from torch import nn
from utils.readonly_evaluation import readonly_evaluation,state_digest


class ReadOnlyTests(unittest.TestCase):
    def test_bn_and_dropout_and_grad(self):
        net=nn.Sequential(nn.Linear(4,4),nn.BatchNorm1d(4),nn.Dropout()).train()
        net[2].eval()
        before=state_digest(net)
        flags=[m.training for m in net.modules()]
        with readonly_evaluation(net):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(any(m.training for m in net.modules()))
            y=net(torch.ones(2,4))
            self.assertFalse(y.requires_grad)
        self.assertEqual(before,state_digest(net))
        self.assertEqual(flags,[m.training for m in net.modules()])
    def test_mutation_rejected(self):
        net=nn.BatchNorm1d(4).train()
        with self.assertRaisesRegex(RuntimeError,"MUTATED"):
            with readonly_evaluation(net):
                net.running_mean.add_(1)
        self.assertTrue(net.training)


if __name__ == "__main__":
    unittest.main()
