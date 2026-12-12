"""Critical Round 29 protocol, normalization, leakage and recovery checks."""

import csv
import tempfile
from pathlib import Path
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, SWALR

from src.round27_mechanisms import clean_apr_mix
from src.round29_data import NoisyDataset, animal_records, animal_split, load_noisy_labels
from src.round29_evaluation import expected_runs, freeze, paired_summary, recalculate_predictions, report
from src.round29_dataset_evaluation import freeze_dataset, report_dataset
from src.cinic_confirmation import digest
from src.round14_data import read_json
from src.evaluate_baselines import write_json
from src.round29_training import (CorrectnessHistory, auxiliary_loss, build_model,
    backbone_hash, normalize, resume_payload, restore_checkpoint, same_nested,
    select_checkpoint, train_epoch, update_bn, RECIPE)


class ToyData:
    dataset = 'animal10n'

    def __init__(self):
        self.pixels = torch.randint(0, 256, (7, 3, 8, 8), generator=torch.Generator().manual_seed(9), dtype=torch.uint8)
        self.labels = torch.tensor([1, 2, 0, 1, 2, 0, 1])  # Treat these as current noisy labels.
        self.indices = np.arange(7)
        self.ids = np.asarray([f'train/{i}' for i in range(7)])

    def __len__(self):
        return len(self.indices)

    def batch(self, indices, device):
        return self.pixels[indices].to(device), self.labels[indices].to(device)


def toy_setup():
    torch.manual_seed(31)
    random.seed(31)
    np.random.seed(31)
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(),
                          nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(.2), nn.Linear(4, 3))
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 3)
    swa = AveragedModel(model)
    scheduler = SWALR(optimizer, swa_lr=.05)
    correctness = CorrectnessHistory(7, 'cpu')
    streams = {key: torch.Generator().manual_seed(seed) for key, seed in
               zip(('order', 'augment', 'method', 'swa_bn'), (31, 32, 33, 34))}
    return model, optimizer, cosine, swa, scheduler, correctness, streams, np.random.default_rng(35)


class TestRound29(unittest.TestCase):
    def test_retained_pixel_cache_matches_original_batch_and_local_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_json(directory / 'manifest.json', {'partitions': {'train': [4, 1, 3], 'validation': [0, 2]}})
            pixels = np.arange(5 * 4 * 4 * 3, dtype=np.uint8).reshape(5, 4, 4, 3)
            np.save(directory / 'train_pixels.npy', pixels)
            np.save(directory / 'train_labels.npy', np.array([9, 8, 7, 6, 5]))
            np.save(directory / 'train_ids.npy', np.array([f'train/{i}' for i in range(5)]))
            data = NoisyDataset(directory, 'train')
            before = data.batch(np.array([2, 0]), 'cpu')
            receipt = data.cache_device('cpu')
            after = data.batch(torch.tensor([2, 0]), 'cpu')
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, after)))
            self.assertEqual(after[1].tolist(), [6, 5])
            self.assertEqual(receipt['samples'], 3)
            self.assertEqual(receipt['dtype'], 'uint8')
            for array in (data.pixels, data.labels, data.ids):
                array._mmap.close()

    def test_apr_legacy_equivalence_and_imagenet_pixel_space(self):
        pixels = torch.rand(5, 3, 16, 16, generator=torch.Generator().manual_seed(12))
        partner = pixels.roll(1, 0)
        def legacy(images, reference):
            src, ref = (images * .5 + .5).clamp(0, 1), (reference * .5 + .5).clamp(0, 1)
            fs, fr = torch.fft.rfft2(src, norm='ortho'), torch.fft.rfft2(ref, norm='ortho')
            amplitude = fs.abs()
            alpha = torch.rand((5, 1, 1, 1), generator=torch.Generator().manual_seed(18))
            mixed = (1 - alpha) * amplitude + alpha * fr.abs()
            return torch.fft.irfft2(mixed * fs / (amplitude + 1e-8), s=(16, 16), norm='ortho').clamp(0, 1) * 2 - 1
        normalized, ref = pixels * 2 - 1, partner * 2 - 1
        actual = clean_apr_mix(normalized, torch.Generator().manual_seed(18), ref)
        self.assertTrue(torch.allclose(actual, legacy(normalized, ref), atol=5e-7, rtol=0))
        mean, std = (.485, .456, .406), (.229, .224, .225)
        m, s = torch.tensor(mean)[None, :, None, None], torch.tensor(std)[None, :, None, None]
        imagenet = clean_apr_mix((pixels - m) / s, torch.Generator().manual_seed(18),
                                 (partner - m) / s, mean=mean, std=std)
        self.assertTrue(torch.allclose(imagenet * s + m, actual * .5 + .5, atol=5e-7, rtol=0))

    def test_apr_auxiliary_uses_phase_source_noisy_label(self):
        images, labels = torch.zeros(4, 3, 2, 2), torch.tensor([1, 0, 2, 1])
        logits = torch.tensor([[3., 1., 0.], [0., 2., 1.], [2., 0., 1.], [0., 1., 3.]])
        model = lambda _: logits
        metadata = {'split': 2, 'lam': .7, 'other_targets': torch.tensor([2, 1])}
        with patch('src.round29_training.hybrid_mixup_apr_batch', return_value=(images, metadata)) as hybrid:
            loss = auxiliary_loss(model, images, labels, 'sure_apr', torch.Generator(),
                                  np.random.default_rng(1), RECIPE, {'mean': [.5]*3, 'std': [.5]*3})
        expected = (.7 * nn.functional.cross_entropy(logits[:2], labels[:2], reduction='sum')
                    + .3 * nn.functional.cross_entropy(logits[:2], metadata['other_targets'], reduction='sum')
                    + nn.functional.cross_entropy(logits[2:], labels[2:], reduction='sum')) / 4
        self.assertTrue(torch.equal(loss, expected))
        self.assertEqual(hybrid.call_args.kwargs['mean'], [.5]*3)

    def test_label_alignment_rejects_order_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'labels.pt'
            torch.save({'clean_label': np.array([0, 1, 2]), 'worse_label': np.array([0, 2, 1])}, path)
            noisy, audit = load_noisy_labels(path, np.array([0, 1, 2]))
            self.assertEqual(noisy.tolist(), [0, 2, 1])
            self.assertEqual(audit['mislabeled'], 2)
            with self.assertRaisesRegex(ValueError, 'image order'):
                load_noisy_labels(path, np.array([1, 0, 2]))

    def test_animal_group_split_keeps_conflicting_groups_and_excludes_test(self):
        groups = np.repeat(np.arange(20), 3)
        result = animal_split(groups, {4, 6})
        train, val = [result[name] for name in ('train', 'validation')]
        self.assertFalse(set(groups[train]) & set(groups[val]))
        self.assertFalse((set(groups[train]) | set(groups[val])) & {4, 6})
        self.assertEqual(len(train) + len(val), 54)
        self.assertEqual(result, animal_split(groups, {4, 6}))
        self.assertLessEqual(abs(len(val) / 54 - .1), 3 / 54)

    def test_animal_original_png_and_official_binary(self):
        pixels = np.arange(64*64*3, dtype=np.uint8).reshape(64, 64, 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            Image.fromarray(pixels).save(path / '3_123.png')
            actual, labels, ids, sources = animal_records(path, 'train')
            self.assertTrue(np.array_equal(actual[0], pixels))
            self.assertEqual(labels.tolist(), [3])
            self.assertEqual(ids.tolist(), ['train/3_123.png'])
            binary = path / 'binary'
            binary.mkdir()
            payload = np.array([123, 3], dtype='<i4').tobytes() + pixels.transpose(2, 0, 1).tobytes()
            (binary / 'test_batch.bin').write_bytes(payload)
            actual, labels, ids, _ = animal_records(binary, 'test')
            self.assertTrue(np.array_equal(actual[0], pixels))
            self.assertEqual(ids.tolist(), ['test/123'])

    def test_author_vgg_options_and_paired_resnet(self):
        with patch('src.models.vgg19_bn', return_value=nn.Module()) as builder:
            model = build_model('animal10n', 'sure')
            builder.assert_called_once_with(weights=None)
            self.assertEqual(model.classifier[0].in_features, 512*7*7)
            self.assertEqual(model.classifier[2].p, .2)
            self.assertEqual(model.classifier[-1].weight.shape, (10, 4096))
        hashes = []
        for method in ('ce', 'sure', 'sure_apr'):
            torch.manual_seed(142)
            model = build_model('cifar10n', method)
            hashes.append(backbone_hash(model, 'cifar10n'))
        self.assertEqual(len(set(hashes)), 1)

    def test_sam_crl_swa_and_exact_resume_for_both_sure_methods(self):
        torch.set_num_threads(2)
        data = ToyData()
        norm = {'mean': [.485, .456, .406], 'std': [.229, .224, .225]}
        config = {'test': True, 'normalization': norm}
        def step(setup, epoch, method):
            model, opt, cosine, swa, scheduler, history, streams, beta = setup
            metrics = train_epoch(model, data, opt, history, epoch, method, RECIPE, norm,
                                   streams['order'], streams['augment'], streams['method'], beta, 3, 'cpu')
            self.assertEqual(metrics['bn_forward_updates'], 12)
            self.assertEqual(metrics['samples'], 7)
            self.assertEqual(int(history.counts.sum()), round(metrics['accuracy'] * 7) if epoch == 1 else int(history.counts.sum()))
            swa.update_parameters(model)
            receipt = update_bn(swa, data, norm, streams['swa_bn'], 3, 'cpu')
            self.assertEqual(receipt['source'], 'Train only')
            self.assertEqual(receipt['samples'], 7)
            scheduler.step()
        for method in ('sure', 'sure_apr'):
            direct = toy_setup()
            step(direct, 1, method)
            with tempfile.TemporaryDirectory() as tmp:
                checkpoint = Path(tmp) / 'resume.pt'
                torch.save(resume_payload(config, 1, *direct[:6], direct[6], direct[7], [], None), checkpoint)
                step(direct, 2, method)
                expected = resume_payload(config, 2, *direct[:6], direct[6], direct[7], [], None)
                recovered = toy_setup()
                saved = torch.load(checkpoint, weights_only=False)
                with self.assertRaisesRegex(ValueError, 'config'):
                    restore_checkpoint(saved, {'changed': True}, *recovered)
                restore_checkpoint(saved, config, *recovered)
                step(recovered, 2, method)
                actual = resume_payload(config, 2, *recovered[:6], recovered[6], recovered[7], [], None)
                self.assertTrue(same_nested(expected, actual))

    def test_earliest_checkpoint_matrix_freeze_and_statistical_definition(self):
        best = {'accuracy': .8, 'epoch': 2}
        self.assertFalse(select_checkpoint(.8, 3, best))
        self.assertTrue(select_checkpoint(.81, 3, best))
        self.assertEqual(len(expected_runs()), 12)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                freeze(tmp)
        paired = paired_summary([.8, .81], [.81, .8])
        self.assertTrue(np.allclose(paired['differences_pp'], [1., -1.]))
        self.assertAlmostEqual(paired['sample_std_pp'], np.sqrt(2))
        self.assertAlmostEqual(paired['paired_t_95_ci_pp'][1], 12.706204736432095, places=8)
        self.assertEqual(paired['df'], 1)
        self.assertEqual(paired['n'], 2)
        self.assertIn('证据不足', paired['evidence'])

    def test_independent_accuracy_confusion_and_original_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'predictions.csv'
            with path.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerows([['id', 'label', 'prediction'], ['test/0', 1, 1], ['test/1', 2, 1], ['test/2', 2, 2]])
            result = recalculate_predictions(path, ['test/0', 'test/1', 'test/2'], [1, 2, 2])
            self.assertEqual(result['correct'], 2)
            self.assertEqual(result['accuracy'], 2/3)
            self.assertEqual(result['per_class_accuracy'][2], .5)
            self.assertEqual(result['confusion_matrix'][2][1], 1)
            with self.assertRaisesRegex(ValueError, 'labels'):
                recalculate_predictions(path, expected_labels=[1, 2, 1])

    def test_complete_matrix_freeze_report_and_tamper_rejection(self):
        # Small temporary fixtures exercise the full delivery path; they are never experiment evidence.
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            for dataset in ('cifar10n', 'animal10n'):
                prepared = output / 'prepared' / dataset
                prepared.mkdir(parents=True)
                write_json(prepared / 'manifest.json', {'partitions': {'train': [0], 'validation': [1]},
                           'normalization': {'mean': [.5] * 3, 'std': [.5] * 3},
                           'classes': [str(i) for i in range(10)]})
                for name, value in {'test_pixels': np.zeros((3, 8, 8, 3), np.uint8),
                                    'test_labels': np.array([0, 1, 2]),
                                    'test_ids': np.array(['test/0', 'test/1', 'test/2'])}.items():
                    np.save(prepared / f'{name}.npy', value)
                (output / 'smoke' / dataset).mkdir(parents=True)
                write_json(output / 'smoke' / dataset / 'batch-freeze.json', {'batch_size': 128})
                for method in ('ce', 'sure', 'sure_apr'):
                    for seed in (142, 242):
                        run = output / 'training' / dataset / f'{method}-{seed}'
                        run.mkdir(parents=True)
                        config = {'schema': 'round29-training-v1', 'dataset': dataset, 'method': method,
                                  'seed': seed, 'device': 'cuda', 'source_sha256': {},
                                  'manifest_sha256': digest(prepared / 'manifest.json'),
                                  'batch_freeze_sha256': digest(output / 'smoke' / dataset / 'batch-freeze.json'),
                                  'initial_backbone_sha256': 'same', 'train_ids_sha256': 'same',
                                  'validation_ids_sha256': 'same', 'batch_size': 128,
                                  'normalization': {'mean': [.5] * 3, 'std': [.5] * 3}}
                        write_json(run / 'config.json', config)
                        curves = [{'epoch': i, 'validation': {'accuracy': .8}, 'candidate': 'online' if i <= 120 else 'swa',
                                   'train': {'order_sha256': str(i), 'loss': 1.}} for i in range(1, 201)]
                        write_json(run / 'curves.json', curves)
                        torch.save({'fixture': True}, run / 'best.pt')
                        torch.save({'fixture': True}, run / 'resume.pt')
                        summary = {'status': 'training_completed', 'epochs': 200, 'config': config,
                                   'best': {'epoch': 1, 'accuracy': .8, 'candidate': 'online'},
                                   'checkpoint_sha256': digest(run / 'best.pt'), 'resume_sha256': digest(run / 'resume.pt'),
                                   'curves_sha256': digest(run / 'curves.json'), 'training_seconds': 10., 'swa_bn_seconds': 1.,
                                   'total_epoch_seconds': 12., 'peak_memory_allocated_bytes': 1024, 'peak_memory_reserved_bytes': 2048}
                        write_json(run / 'summary.json', summary)
            with patch('src.round29_dataset_evaluation.verify_prepared', return_value={
                    'normalization': {'mean': [.5] * 3, 'std': [.5] * 3}}), \
                    patch('src.round29_dataset_evaluation.source_hashes', return_value={}):
                scoped = freeze_dataset(output, 'cifar10n')
                self.assertEqual(len(scoped['runs']), 6)
                self.assertEqual({r['dataset'] for r in scoped['runs']}, {'cifar10n'})
                self.assertEqual(freeze_dataset(output, 'cifar10n'), scoped)
                # The scoped batch is independent of an incomplete Animal training record.
                animal_summary = output / 'training/animal10n/ce-142/summary.json'
                original_summary = animal_summary.read_bytes()
                animal_summary.write_bytes(b'{}')
                self.assertEqual(freeze_dataset(output, 'cifar10n'), scoped)
                animal_summary.write_bytes(original_summary)
                for binding in scoped['runs']:
                    destination = output / 'evaluation/cifar10n-six-models' / f'{binding["method"]}-{binding["seed"]}'
                    destination.mkdir()
                    path = destination / 'predictions.csv'
                    with path.open('w', newline='', encoding='utf-8') as stream:
                        csv.writer(stream).writerows([['id', 'label', 'prediction'], ['test/0', 0, 0],
                                                     ['test/1', 1, 0], ['test/2', 2, 2]])
                    write_json(destination / 'metrics.json', {**binding, **recalculate_predictions(path),
                               'freeze_sha256': digest(output / 'evaluation/cifar10n-six-models/freeze.json')})
                fake_test = SimpleNamespace(ids=np.array(['test/0', 'test/1', 'test/2']),
                                            labels=np.array([0, 1, 2]), indices=np.arange(3))
                with patch('src.round29_dataset_evaluation.official_test_data', return_value=fake_test):
                    scoped_report = report_dataset(output, 'cifar10n')
                    self.assertEqual(len(scoped_report['per_seed']), 6)
                    self.assertTrue(scoped_report['other_dataset_pending'])
                    self.assertEqual(scoped_report['paired']['paired_t_95_ci_pp'], [0., 0.])
                    path = output / 'evaluation/cifar10n-six-models/ce-142/predictions.csv'
                    original_csv = path.read_bytes()
                    path.write_bytes(original_csv.replace(b'test/0,0,0', b'test/0,0,1'))
                    with self.assertRaisesRegex(ValueError, 'Report differs'):
                        report_dataset(output, 'cifar10n')
                    path.write_bytes(original_csv)
                run = output / 'training/cifar10n/ce-142/summary.json'
                saved_summary = read_json(run)
                write_json(run, {**saved_summary, 'epochs': 199})
                with self.assertRaisesRegex(ValueError, 'complete formal training'):
                    freeze_dataset(output, 'cifar10n')
                write_json(run, saved_summary)
            with patch('src.round29_evaluation.verify_prepared'), patch('src.round29_evaluation.source_hashes', return_value={}):
                receipt = freeze(output)
                self.assertEqual(len(receipt['runs']), 12)
                for binding in receipt['runs']:
                    destination = output / 'evaluation' / binding['dataset'] / f'{binding["method"]}-{binding["seed"]}'
                    destination.mkdir(parents=True)
                    path = destination / 'predictions.csv'
                    with path.open('w', newline='', encoding='utf-8') as stream:
                        csv.writer(stream).writerows([['id', 'label', 'prediction'], ['test/0', 0, 0],
                                                     ['test/1', 1, 0], ['test/2', 2, 2]])
                    write_json(destination / 'metrics.json', {**binding, **recalculate_predictions(path),
                               'freeze_sha256': digest(output / 'evaluation/freeze.json')})
                result = report(output)
                self.assertEqual(len(result['per_seed']), 12)
                self.assertEqual(len(result['main_tables']), 2)
                self.assertEqual(result['paired']['animal10n']['paired_t_95_ci_pp'], [0., 0.])
                self.assertTrue((output / 'report/cifar10n-curves.png').is_file())
                target = output / 'training/cifar10n/ce-142/best.pt'
                target.write_bytes(b'tampered')
                with self.assertRaisesRegex(ValueError, 'artifact changed'):
                    freeze(output)


if __name__ == '__main__':
    unittest.main()
