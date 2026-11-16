"""Verify pinned author code and evaluate the author's released CIFAR-10 clone."""

import ast
from datetime import datetime
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zlib

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, auc
import torch
from torchvision.datasets import CIFAR10
import yaml

from src.baselines import score_metrics
from src.confidnet_baseline import ConfidNetHead
from src.confidnet_upstream import SNAPSHOT, checked_tree, load_reference_classes
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory, finalize


ROOT = Path(__file__).resolve().parent.parent
RELEASE = ROOT/'outputs/confidnet-upstream-release-v0.1.0'


def verify_snapshot():
    metadata = json.loads((SNAPSHOT/'UPSTREAM.json').read_text(encoding='utf-8'))
    for relative, record in metadata['files'].items():
        raw = (SNAPSHOT/'upstream'/relative).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == record['sha256'], relative
        blob = b'blob '+str(len(raw)).encode()+b'\0'+raw
        assert hashlib.sha1(blob).hexdigest() == record['git_blob_sha1'], relative
    release = json.loads((RELEASE/'release-source.json').read_text(encoding='utf-8'))
    for record in release['downloaded_files']:
        raw = (RELEASE/record['path']).read_bytes()
        assert len(raw) == record['bytes']
        assert hashlib.sha256(raw).hexdigest() == record['sha256']
        assert zlib.crc32(raw) == record['crc32']
    return metadata, release


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    output = ROOT/'outputs'/f'confidnet-original-audit-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir()
    trajectory = Trajectory(output)
    metadata, release = verify_snapshot()
    trajectory.add('source_and_release_verified', commit=metadata['commit'])
    config = yaml.safe_load((RELEASE/'cifar10_pretrained/confidnet/config_1.yaml').read_text())
    checkpoint_path = RELEASE/'cifar10_pretrained/confidnet/model_epoch_162.ckpt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    namespace = load_reference_classes()
    model = namespace['VGG16SelfConfidCloning'](config, 'cuda').cuda().eval().requires_grad_(False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    dataset = CIFAR10(ROOT/'data', train=False, download=False)
    mean, std = config['training']['augmentations']['normalize']
    mean = torch.tensor(mean, device='cuda')[None, :, None, None]
    std = torch.tensor(std, device='cuda')[None, :, None, None]
    logits, confidence_logits, confidences, msps = [], [], [], []
    with torch.inference_mode():
        for start in range(0, len(dataset), 128):
            pixels = torch.from_numpy(dataset.data[start:start+128].transpose(0, 3, 1, 2).copy()).cuda().float()/255
            x = (pixels-mean)/std
            a, b = model(x)
            if start == 0:
                torch.testing.assert_close(a, model.pred_network(x), rtol=0, atol=0)
                features = []
                hook = model.uncertainty_network.uncertainty1.register_forward_pre_hook(
                    lambda module, inputs: features.append(inputs[0]))
                _, second = model.uncertainty_network(x)
                hook.remove()
                head = ConfidNetHead().cuda().eval()
                head.load_state_dict({k: v for k, v in model.uncertainty_network.state_dict().items()
                                      if k.startswith('uncertainty')}, strict=True)
                torch.testing.assert_close(head(features[0]), second, rtol=0, atol=0)
                torch.testing.assert_close(second, b, rtol=0, atol=0)
            logits.append(a.cpu()); confidence_logits.append(b.cpu())
            confidences.append(b.sigmoid().flatten().cpu())
            msps.append(a.softmax(1).amax(1).cpu())
    logits = torch.cat(logits)
    confidence_logits = torch.cat(confidence_logits).flatten()
    confidence = torch.cat(confidences).numpy()
    msp = torch.cat(msps).numpy()
    targets = np.array(dataset.targets)
    predicted = logits.argmax(1).numpy()
    correct = (predicted == targets).astype(np.uint8)
    # Run the exact author's metric class, without importing the old package.
    tree, filename = checked_tree('confidnet/utils/metrics.py')
    metric_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Metrics')
    # NumPy 2.4 removed the old keyword; preserve the author's reshape semantics.
    compat_numpy = SimpleNamespace(**{**vars(np), 'reshape': lambda a, newshape: np.reshape(a, newshape)})
    ns = dict(np=compat_numpy, average_precision_score=average_precision_score, roc_auc_score=roc_auc_score, auc=auc)
    exec(compile(ast.Module(body=[metric_class], type_ignores=[]), filename, 'exec'), ns)
    results = {}
    for method, prob in [('MSP', msp), ('ConfidNet', confidence)]:
        metrics = score_metrics(correct, -prob)
        metrics['error_average_precision'] = float(average_precision_score(1-correct, -prob))
        metrics['accepted_errors_at_90pct'] = metrics['risk_at_90pct_coverage']*9000
        original = ns['Metrics'](['auc', 'ap_errors', 'accuracy'], 10000, 10)
        original.update(torch.from_numpy(predicted)[:, None], torch.from_numpy(targets), torch.from_numpy(prob)[:, None])
        reference = original.get_scores('test')
        np.testing.assert_allclose(metrics['error_auroc'], reference['test/auc']['value'], rtol=0, atol=1e-15)
        assert metrics['error_average_precision'] == reference['test/ap_errors']['value']
        results[method] = metrics
    np.savez_compressed(output/'predictions.npz', original_image_id=np.arange(10000), targets=targets,
                        predicted_labels=predicted, correct=correct, logits=logits.numpy(),
                        confidence_logits=confidence_logits.numpy(), confidence=confidence, msp=msp)
    write_json(output/'config.json', {'source_commit': metadata['commit'], 'checkpoint_sha256': file_sha256(checkpoint_path),
        'checkpoint': str(checkpoint_path), 'checkpoint_epoch': checkpoint['epoch'], 'normalization': config['training']['augmentations']['normalize'],
        'source_sha256': {str(p): file_sha256(p) for p in [Path(__file__), ROOT/'src/confidnet_upstream.py', ROOT/'src/confidnet_baseline.py', SNAPSHOT/'UPSTREAM.json']},
        'input_sha256': {str(ROOT/'data/cifar-10-batches-py/test_batch'): file_sha256(ROOT/'data/cifar-10-batches-py/test_batch')},
        'device': 'cuda', 'torch': str(torch.__version__), 'float32': True, 'tf32': False,
        'release_recipe': config, 'training_performed': False})
    finalize(output, {'accuracy': float(correct.mean()), 'errors': int((1-correct).sum()), 'results': results,
        'source_files_verified': len(metadata['files']), 'release_files_verified': len(release['downloaded_files']),
        'strict_checkpoint_load': True, 'full_original_vgg_forward': True, 'adapted_head_matches_released_head': True,
        'original_auc_ap_metrics_match': True, 'numpy_compatibility': 'reshape(newshape=) forwarded positionally',
        'new_independent_test_claimed': False}, trajectory)
    print(json.dumps({'run': str(output), 'accuracy': float(correct.mean()), 'results': results}), flush=True)


if __name__ == '__main__':
    main()
