import argparse
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from PIL import Image

from sku_embedding.dataset import Sample
from sku_embedding.loader_options import add_loader_options, loader_worker_options
from sku_embedding.training import make_loader


class LoaderMemoryTest(unittest.TestCase):
    def args(self, **changes):
        options = dict(workers=0, eval_workers=0, prefetch_factor=1, pin_memory=False,
                       persistent_workers=False, batch_size=2, seed=42, led_aug_profile='none')
        return SimpleNamespace(**(options | changes))

    def test_zero_workers_has_no_prefetch_and_no_persistent_or_pinned_memory(self):
        options=loader_worker_options(self.args(persistent_workers=True), torch.device('cuda'), training=True)
        self.assertEqual(options,dict(num_workers=0,pin_memory=False,persistent_workers=False))

    def test_train_worker_pool_does_not_carry_over_to_eval(self):
        args=self.args(workers=8,persistent_workers=True)
        self.assertEqual(loader_worker_options(args,torch.device('cpu'),training=True)['num_workers'],8)
        evaluation=loader_worker_options(args,torch.device('cpu'),training=False)
        self.assertEqual(evaluation,dict(num_workers=0,pin_memory=False,persistent_workers=False))
        args.eval_workers=2
        evaluation=loader_worker_options(args,torch.device('cpu'),training=False)
        self.assertEqual(evaluation['prefetch_factor'],1)
        self.assertFalse(evaluation['persistent_workers'])

    def test_standalone_evaluator_uses_its_workers_with_no_persistent_pool(self):
        args=SimpleNamespace(workers=2,prefetch_factor=1,pin_memory=True,persistent_workers=True)
        options=loader_worker_options(args,torch.device('cpu'),training=False)
        self.assertEqual(options['num_workers'],2)
        self.assertFalse(options['pin_memory'])
        self.assertFalse(options['persistent_workers'])

    def test_cli_supports_explicit_disable_flags(self):
        parser=argparse.ArgumentParser();add_loader_options(parser,training=True)
        args=parser.parse_args(['--no-pin-memory','--no-persistent-workers','--eval-workers','0'])
        self.assertFalse(args.pin_memory);self.assertFalse(args.persistent_workers)
        self.assertEqual(args.eval_workers,0)

    def test_real_single_process_iteration_without_training(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'image.png';Image.new('RGB',(30,40),'blue').save(path)
            samples=[Sample(path,'10000001','10000001')]*2
            for training in [True,False]:
                loader=make_loader(samples,{'10000001':0},self.args(),torch.device('cpu'),training=training,image_size=32)
                self.assertEqual(loader.num_workers,0)
                self.assertIsNone(loader.prefetch_factor)
                self.assertFalse(loader.persistent_workers)
                images,labels=next(iter(loader))
                self.assertEqual(images.shape,(2,3,32,32))
                self.assertEqual(labels.tolist(),[0,0])

    def test_invalid_buffering_settings_are_rejected(self):
        for args in [self.args(workers=-1),self.args(prefetch_factor=0)]:
            with self.assertRaises(ValueError):loader_worker_options(args,torch.device('cpu'),training=True)
