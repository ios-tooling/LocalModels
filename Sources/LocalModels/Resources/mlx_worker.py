"""One JSON request on stdin, one JSON result on stdout."""
import contextlib
import json
from pathlib import Path
import sys


def validate_model(path):
    if not (path / "config.json").is_file():
        raise ValueError("Missing config.json")
    config = json.loads((path / "config.json").read_text())
    if config.get("model_file") is not None:
        raise RuntimeError("Select a model architecture built into mlx-lm")
    index = path / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards or any(not (path / shard).is_file() for shard in shards):
            raise ValueError("Missing model weight shards")
    elif not any(f.is_file() for f in path.glob("*.safetensors")):
        raise ValueError("Missing safetensors weights")
    tokenizers = ("tokenizer.json", "vocab.json", "vocab.txt", "*.model", "*.tiktoken")
    if not any(f.is_file() for pattern in tokenizers for f in path.glob(pattern)):
        raise ValueError("Missing tokenizer files")


def resolve(request):
    if "directory" in request:
        path = Path(request["directory"])
        validate_model(path)
        return path

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    options = dict(repo_id=request["repository"], revision=request.get("revision"),
                   cache_dir=request.get("cacheDirectory"), allow_patterns=[
                       "*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken",
                       "*.jinja", "*.jsonl",
                   ])
    try:
        path = Path(snapshot_download(**options, local_files_only=True))
        validate_model(path)
        return path
    except (LocalEntryNotFoundError, OSError, ValueError, KeyError):
        if not request["allowDownload"]:
            raise ValueError("Model weights are unavailable in the offline cache")

    path = Path(snapshot_download(**options))
    validate_model(path)
    return path


def run(request):
    path = resolve(request)
    if request["operation"] == "prepare":
        return {"path": str(path)}
    from mlx_lm import generate, load

    model, tokenizer = load(str(path), tokenizer_config={"trust_remote_code": False})
    tokens = tokenizer.apply_chat_template(request["messages"], add_generation_prompt=True,
                                           tokenize=True)
    text = generate(model, tokenizer, prompt=tokens, max_tokens=request["maxTokens"],
                    verbose=False)
    return {"text": text}


if __name__ == "__main__":
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = run(json.load(sys.stdin))
        print(json.dumps(result))
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)
