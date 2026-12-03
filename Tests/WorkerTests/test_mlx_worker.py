import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Sources/LocalModels/Resources"))
import mlx_worker


class CacheMiss(Exception):
    pass


class WorkerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        (self.path / "config.json").write_text("{}")
        (self.path / "tokenizer.json").write_text("{}")
        self.download = Mock()
        hub = types.ModuleType("huggingface_hub")
        hub.snapshot_download = self.download
        errors = types.ModuleType("huggingface_hub.errors")
        errors.LocalEntryNotFoundError = CacheMiss
        self.enterContext(patch.dict(sys.modules, {"huggingface_hub": hub,
                                                   "huggingface_hub.errors": errors}))
        self.request = dict(repository="org/model", allowDownload=True, revision="pinned",
                            cacheDirectory=str(self.path))

    def test_on_demand_then_offline_reuse(self):
        weights = self.path / "model.safetensors"

        def snapshot(*, local_files_only=False, **options):
            self.assertEqual(options["repo_id"], "org/model")
            self.assertEqual(options["revision"], "pinned")
            self.assertEqual(options["cache_dir"], str(self.path))
            if not local_files_only:
                weights.touch()
            return str(self.path)

        self.download.side_effect = snapshot
        self.assertEqual(mlx_worker.resolve(self.request), self.path)
        self.request["allowDownload"] = False
        self.assertEqual(mlx_worker.resolve(self.request), self.path)
        self.assertEqual([c.kwargs.get("local_files_only", False)
                          for c in self.download.call_args_list], [True, False, True])

    def test_offline_miss_never_downloads(self):
        self.download.side_effect = CacheMiss()
        with self.assertRaisesRegex(ValueError, "offline cache"):
            mlx_worker.resolve(dict(self.request, allowDownload=False))
        self.assertEqual(self.download.call_count, 1)
        self.assertTrue(self.download.call_args.kwargs["local_files_only"])

    def test_directory_requires_all_indexed_shards(self):
        index = self.path / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {"a": "first.safetensors", "b": "last.safetensors"}}))
        (self.path / "first.safetensors").touch()
        with self.assertRaisesRegex(ValueError, "shards"):
            mlx_worker.resolve({"directory": str(self.path)})
        self.download.assert_not_called()

    def test_generates_using_supplied_model_chat_template_and_token_limit(self):
        (self.path / "model.safetensors").touch()
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = [1, 2]
        runtime = types.ModuleType("mlx_lm")
        runtime.load = Mock(return_value=("model", tokenizer))
        runtime.generate = Mock(return_value="answer")
        messages = [{"role": "system", "content": "brief"}, {"role": "user", "content": "question"}]
        with patch.dict(sys.modules, {"mlx_lm": runtime}):
            result = mlx_worker.run(dict(directory=str(self.path), operation="generate",
                                         maxTokens=23, messages=messages))
        self.assertEqual(result, {"text": "answer"})
        tokenizer.apply_chat_template.assert_called_once_with(messages, add_generation_prompt=True, tokenize=True)
        runtime.generate.assert_called_once_with("model", tokenizer, prompt=[1, 2], max_tokens=23, verbose=False)
        self.download.assert_not_called()
