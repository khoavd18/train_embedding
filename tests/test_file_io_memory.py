import contextlib
import hashlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from sku_embedding import file_io
from sku_embedding.dataset import Sample, file_digest, load_splits
from sku_embedding.host_memory import host_memory_snapshot
from sku_embedding.objectives import TrainingLoss
from sku_embedding.supervision import TrainingSupervision
from sku_embedding.training import ImageDataset, make_loader, train_epoch


class FileCacheMemoryTest(unittest.TestCase):
    def advice(self):
        return patch.multiple(file_io.os, posix_fadvise=self.hint, POSIX_FADV_DONTNEED=4, create=True)

    def setUp(self):
        self.hints = []

    def hint(self, fd, offset, length, advice):
        self.hints.append((fd, offset, length, advice))

    def test_digest_preserved_and_advice_only_for_opt_in_reads(self):
        with tempfile.TemporaryDirectory() as directory, self.advice():
            path = Path(directory) / 'input.bin'
            content = b'abcd' * (600 * 1024)
            path.write_bytes(content)
            self.assertEqual(file_digest(path), hashlib.sha256(content).digest())
            self.assertFalse(self.hints)
            self.assertEqual(file_digest(path, file_cache_policy='drop-after-read'), hashlib.sha256(content).digest())
            self.assertEqual(len(self.hints), 1)
            self.assertEqual(self.hints[0][1:], (0, 0, 4))
            self.assertEqual(path.read_bytes(), content)

    def test_unsupported_advice_keeps_inputs_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.bin'
            path.write_bytes(b'still readable')
            with patch.object(file_io, 'cache_advice_available', return_value=False), self.assertWarns(RuntimeWarning):
                with file_io.read_binary(path, cache_policy='drop-after-read') as handle:
                    self.assertEqual(handle.read(), b'still readable')
            self.assertTrue(handle.closed)

    def test_advice_failure_does_not_mask_original_decode_error(self):
        with tempfile.TemporaryDirectory() as directory, self.advice():
            path = Path(directory) / 'input.bin'
            path.write_bytes(b'bad image')
            with patch.object(file_io.os, 'posix_fadvise', side_effect=OSError('unsupported filesystem')):
                with self.assertWarns(RuntimeWarning), self.assertRaisesRegex(ValueError, 'decode failed'):
                    with file_io.read_binary(path, cache_policy='drop-after-read') as handle:
                        raise ValueError('decode failed')
            self.assertTrue(handle.closed)

    def test_image_tensors_and_source_bytes_unchanged_in_single_and_dual_view(self):
        with tempfile.TemporaryDirectory() as directory, self.advice():
            path = Path(directory) / 'image.png'
            image = Image.new('RGB', (40, 65), (180, 70, 30))
            image.putpixel((10, 15), (20, 180, 240))
            image.save(path)
            original = path.read_bytes()
            samples = [Sample(path, '10000001', '10000001')]
            for training, dual_view in [(False, False), (True, False), (True, True)]:
                outputs = []
                for policy in ['normal', 'drop-after-read']:
                    dataset = ImageDataset(samples, {'10000001': 0}, training, image_size=32,
                                           led_aug_profile='shelf_led', dual_view=dual_view,
                                           file_cache_policy=policy)
                    torch.manual_seed(42)
                    outputs.append(dataset[0])
                first, second = outputs
                self.assertEqual(first[1], second[1])
                if dual_view:
                    for x, y in zip(first[0], second[0]):
                        self.assertTrue(torch.equal(x, y))
                else:
                    self.assertTrue(torch.equal(first[0], second[0]))
            self.assertEqual(len(self.hints), 3)
            self.assertEqual(path.read_bytes(), original)

    def test_preflight_selection_and_conflict_policy_unchanged_by_cache_hint(self):
        with tempfile.TemporaryDirectory() as directory, self.advice():
            root = Path(directory)
            for split in ['cropped_dataset', 'gallery', 'valid']:
                for sku in ['10000001_A', '10000002_B']:
                    folder = root / split / sku
                    folder.mkdir(parents=True)
                    for index in range(2):
                        (folder / f'{index}.png').write_bytes(f'{split}-{sku}-{index}'.encode().ljust(64, b'_'))
            paths = {'train': root / 'cropped_dataset', 'gallery': root / 'gallery', 'valid': root / 'valid'}
            first, first_report = load_splits(paths, max_valid_sources_per_sku=1)
            second, second_report = load_splits(paths, max_valid_sources_per_sku=1, file_cache_policy='drop-after-read')
            self.assertEqual(first, second)
            first_report.pop('file_io')
            second_report.pop('file_io')
            self.assertEqual(first_report, second_report)
            self.assertEqual(len(self.hints), 12)

    def test_linux_snapshot_uses_available_and_rss_not_virtual_size_or_free(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'self').mkdir()
            (root / 'self' / 'status').write_text('Name:\tpython\nVmSize:\t20971520 kB\nVmRSS:\t1048576 kB\n')
            (root / 'meminfo').write_text('MemTotal: 16777216 kB\nMemFree: 524288 kB\nMemAvailable: 4194304 kB\n')
            self.assertEqual(host_memory_snapshot(root), {
                'process_rss_bytes': 2**30, 'system_available_bytes': 4 * 2**30, 'system_total_bytes': 16 * 2**30,
            })
            self.assertTrue(all(value is None for value in host_memory_snapshot(root / 'missing').values()))

    def test_one_worker_prefetches_without_persistent_pool_or_pinned_memory(self):
        # Actual multiprocessing and image decoding, with no model or GPU work.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'image.png'
            Image.new('RGB', (20, 30), 'blue').save(path)
            samples = [Sample(path, '10000001', '10000001')] * 4
            args = SimpleNamespace(workers=1, eval_workers=0, prefetch_factor=1, pin_memory=False,
                                   persistent_workers=False, batch_size=2, seed=42, led_aug_profile='shelf_led')
            loader = make_loader(samples, {'10000001': 0}, args, torch.device('cpu'), training=True, image_size=32)
            batches = list(loader)
            self.assertEqual(len(batches), 2)
            self.assertEqual(batches[0][0][0].shape, (2, 3, 32, 32))
            self.assertEqual(loader.prefetch_factor, 1)
            self.assertFalse(loader.pin_memory)
            self.assertFalse(loader.persistent_workers)

    def test_smoke_batch_cap_does_not_fetch_an_extra_batch(self):
        class CountingImages:
            def __init__(self): self.reads = 0
            def __len__(self): return 20
            def __getitem__(self, index):
                self.reads += 1
                return torch.full((3, 8, 8), index / 20.0), index % 2

        class TinyClassifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(3, 2)
            def forward(self, images):
                vectors = images.mean((2, 3))
                return self.linear(vectors), F.normalize(vectors, dim=1)

        dataset = CountingImages()
        model = TinyClassifier()
        original_weight = model.linear.weight.detach().clone()
        loader = DataLoader(dataset, batch_size=2)
        objective = TrainingLoss({'A': 0, 'B': 1}, 3, TrainingSupervision((), (), {}), [], 0, 0)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        with contextlib.redirect_stdout(io.StringIO()):
            metrics = train_epoch(model, objective, loader, optimizer, scaler, torch.device('cpu'),
                                  max_batches=2, progress_every=1)
        self.assertEqual(dataset.reads, 4)
        self.assertTrue(torch.isfinite(torch.tensor(metrics['loss'])))
        self.assertFalse(torch.equal(original_weight, model.linear.weight.detach()))
