import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn
from torch.utils.data import BatchSampler, SequentialSampler

from sku_embedding import evaluate_cli
from sku_embedding.dataset import Sample, load_splits, source_keys
from sku_embedding.lighting import load_lighting_labels
from sku_embedding.objectives import LookalikeBatchSampler, TrainingLoss
from sku_embedding.supervision import TrainingSupervision, load_supervision


class EvalEncoder(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.mid_features = False
        self.gem_pooling = False
    def extract_embedding(self, images):
        return nn.functional.normalize(images.mean(dim=(2, 3)), dim=1)


class ServerReadinessTest(unittest.TestCase):
    def fixture(self, root, split, sku, name):
        p = root / split / sku / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(str(p).encode())
        return p

    def test_overlap_counter_counts_excluded_active_sources_not_retained_leakage(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for split, family, n in [('valid','active',1),('valid','outside',1),
                                     ('cropped_dataset','active',1),('gallery','active',1),
                                     ('cropped_dataset','outside',2),('gallery','outside',1)]:
                for i in range(n):
                    self.fixture(root, split, '10000001_A', f'{family}_jpg.rf.abcd_{i}.png')
            for split in ['cropped_dataset','gallery','valid']:
                self.fixture(root, split, '10000002_B', f'{split}_unique.png')
            paths = {'train':root/'cropped_dataset','gallery':root/'gallery','valid':root/'valid'}
            splits,r = load_splits(paths, max_valid_sources_per_sku=1)
            valid_keys = {key for s in splits['valid'] for key in source_keys(s,None)}
            for split in ['train','gallery']:
                kept = {key for s in splits[split] for key in source_keys(s,None)}
                self.assertFalse(valid_keys & kept)
                self.assertIn(('roboflow','outside'),kept)
                self.assertEqual(r[split]['source_families_shared_with_valid'],1)
                self.assertEqual(r[split]['source_families_retained_with_valid'],0)

    def test_472_skus_two_images_and_no_lighting_or_missing_gallery_crash(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for i in range(472):
                sku=f'{10000000+i}_SKU'
                for split,n in [('cropped_dataset',2),('gallery',2),('valid',1)]:
                    for j in range(n):self.fixture(root,split,sku,f'{split}_{j}.png')
            self.fixture(root,'valid','99999999_no_gallery','missing.png')
            splits,r=load_splits({'train':root/'cropped_dataset','gallery':root/'gallery','valid':root/'valid'},load_lighting_labels(None))
            self.assertEqual(r['train']['skus'],472)
            self.assertEqual(r['validation_coverage']['queries_with_gallery'],472)
            self.assertEqual(r['validation_coverage']['skus_without_gallery'],['99999999'])
            self.assertTrue(r['warnings'])
            counts=r['train']['images_per_sku'];mapping={s:i for i,s in enumerate(counts)}
            base=BatchSampler(SequentialSampler(splits['train']),64,False)
            sampler=LookalikeBatchSampler(base,splits['train'],[(tuple(counts)[:2])],42)
            self.assertTrue(all(len(b)>=2 for b in sampler))
            self.assertEqual(len(list(sampler)),len(sampler))
            objective=TrainingLoss(mapping,256,TrainingSupervision((),(),{}),[],0,0)
            loss=objective(torch.zeros(2,472),torch.zeros(2,256),torch.tensor([0,471]))
            self.assertTrue(torch.isfinite(loss['loss']))

    def test_invalid_or_absent_sampler_groups_fall_back_to_regular_batches(self):
        samples=[Sample(Path(str(i)),s,s) for i,s in enumerate(['A','A','B'])]
        base=BatchSampler(SequentialSampler(samples),2,False)
        sampler=LookalikeBatchSampler(base,samples,[('A','B'),('A','missing'),('A','A')],42)
        self.assertEqual(list(sampler),list(base))
        self.assertEqual(len(sampler),len(base))

    def test_evaluator_uncapped_missing_gallery_and_no_brand_map(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);serial=0
            for split,n in [('cropped_dataset',2),('gallery',2),('valid',4)]:
                for sku,color in [('10000001_A',(220,20,20)),('10000002_B',(20,220,20))]:
                    for i in range(n):
                        p=root/split/sku/f'{split}_{i}.png';p.parent.mkdir(parents=True,exist_ok=True)
                        im=Image.new('RGB',(16,20),color);im.putpixel((0,0),(serial,0,0));im.save(p);serial+=1
            p=root/'valid/99999999_missing/a.png';p.parent.mkdir();Image.new('RGB',(16,20),'blue').save(p)
            (root/'lookalike_groups.json').write_text(json.dumps({'groups':[['10000001','10000002']]}))
            ckpt=root/'model.pth'
            torch.save({'config':{'model':{'name':'mobilenet_v3_large','embedding_dim':256},
                                  'dataset':{'image_size':32,'validation_policy':{'max_sources_per_sku':3,'selection_lighting':'all'}}},
                        'epoch':1,'class_to_idx':{'A':0,'B':1},'model_state_dict':{}},ckpt)
            for uncapped,expected in [(False,6),(True,8)]:
                out=root/f'eval_{uncapped}.json'
                argv=['evaluate_checkpoint.py','--checkpoint',str(ckpt),'--data-root',str(root),'--config-dir',str(root),
                      '--device','cpu','--output',str(out)]+(['--full-validation'] if uncapped else [])
                with patch('sys.argv',argv),patch.object(evaluate_cli,'MobileNetV3EmbeddingClassifier',EvalEncoder),contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()) as stderr:
                    evaluate_cli.main()
                r=json.loads(out.read_text())
                self.assertEqual(r['full_gallery']['queries'],expected)
                self.assertIsNone(r['same_brand'])
                self.assertIn('Skipping',stderr.getvalue())
                self.assertIsNotNone(r['full_gallery']['lookalike_micro_recall_at_5'])
                self.assertEqual(r['full_validation_diagnostic'],uncapped)

    def test_shared_configs_support_server_codes_and_ignore_absent_group_members(self):
        root=Path(__file__).resolve().parents[1]
        supervision=load_supervision(root/'lookalike_groups.json',root/'keyword_labels.json')
        self.assertEqual(len(supervision.groups),42)
        self.assertEqual(len(supervision.vocabulary),221)
        self.assertEqual(supervision.active_groups({'new_server_sku':2}),[])
