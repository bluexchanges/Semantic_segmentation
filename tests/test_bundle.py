"""Organized file layout, frozen results and CLI isolation contracts."""
from pathlib import Path
import ast
import contextlib
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from urllib.parse import unquote
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from semantic_segmentation_head import cli

class BundleTests(unittest.TestCase):
    def test_paths_are_inside_project_and_files_are_present(self):
        for item in cli.read(ROOT/'bundle_manifest.json')['files']:
            p=cli.safe_child(ROOT,item['path'])
            self.assertTrue(p.is_file(),item['path'])
            self.assertEqual(p.stat().st_size,item['bytes'])
        with self.assertRaises(ValueError): cli.safe_child(ROOT,'../outside')

    def test_data_is_complete_and_disjoint(self):
        splits={n:(ROOT/'data/splits'/f'{n}.txt').read_text().split() for n in ['train','val','test']}
        self.assertEqual([len(x) for x in splits.values()],[700,30,30])
        self.assertEqual(len(set(sum(splits.values(),[]))),760)
        for image_id in sum(splits.values(),[]):
            self.assertTrue((ROOT/'data/VOC2012/JPEGImages'/f'{image_id}.jpg').is_file())
            self.assertTrue((ROOT/'data/VOC2012/SegmentationClass'/f'{image_id}.png').is_file())

    def test_document_links_exist(self):
        for name in ['README.md','README_EN.md','run.md','artifacts.md','NOTICE.md']:
            text=(ROOT/name).read_text(encoding='utf-8')
            refs=re.findall(r'<img\b[^>]*src="([^"]+)"',text)+re.findall(r'\]\(([^)]+)\)',text)
            for ref in refs:
                if ref.startswith(('https:','http:','#')): continue
                self.assertTrue((ROOT/unquote(ref.split('#')[0])).is_file(),f'{name}: {ref}')

    def test_checkpoint_hash_and_recorded_scores_are_preserved(self):
        for mode,score,epoch in [('head_only',.6030541552750163,29),('full_finetune',.6210695119359383,14)]:
            result=cli.read(ROOT/'outputs/test'/mode/'metrics.json')
            self.assertEqual(result['metrics']['miou'],score)
            self.assertEqual(result['provenance']['best_epoch'],epoch)
            self.assertEqual(cli.digest(ROOT/'models'/mode/'best.pt'),result['provenance']['checkpoint_sha256'])

    def test_source_has_no_previous_layout_dependencies(self):
        for p in (ROOT/'src').rglob('*.py'):
            ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
            self.assertNotIn('reproduction/',p.read_text(encoding='utf-8'))
        self.assertFalse((ROOT/'reproduction').exists())

    def test_cli_import_does_not_load_torch_or_training(self):
        code='import sys; sys.path.insert(0,'+repr(str(ROOT/'src'))+'); import semantic_segmentation_head.cli; assert "torch" not in sys.modules'
        result=subprocess.run([sys.executable,'-I','-c',code],cwd=tempfile.gettempdir(),capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_archived_training_is_rejected(self):
        with patch.object(cli,'activate') as activate, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(['train','--run','archived','--root',str(ROOT)]),1)
            activate.assert_not_called()
