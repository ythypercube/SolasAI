import os
import sys
import unittest

try:
    import torch
except ImportError:  # the numpy runtime is tested in server/tests; this checks it against torch
    torch = None

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'models'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'server'))


@unittest.skipIf(torch is None, 'torch is not installed')
class ExportParityTests(unittest.TestCase):
    def test_numpy_runtime_matches_torch_checkpoint(self):
        from solas_gpt import SolasGPT as TorchModel
        from solasai.model import SolasGPT as NumpyModel

        ckpt = torch.load(os.path.join(HERE, '..', 'models', 'model_checkpoint.pt'),
                          map_location='cpu', weights_only=False)
        reference = TorchModel(**{**ckpt['config'], 'dropout': 0.0})
        reference.load_state_dict(ckpt['model_state'])
        reference.eval()

        data = os.path.join(HERE, '..', '..', 'server', 'solasai', 'data')
        runtime = NumpyModel(os.path.join(data, 'weights.npz'), os.path.join(data, 'vocab.json'))

        ids = runtime.encode('[CHAT] User: how do i survive the first night\nAssistant:')
        with torch.no_grad():
            expected, _ = reference(torch.tensor([ids]))
        actual = runtime._forward(ids, runtime._new_caches(), 0)
        self.assertLess(abs(expected[0, -1].numpy() - actual).max(), 1e-3)


if __name__ == '__main__':
    unittest.main()
