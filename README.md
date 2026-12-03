# LocalModels

LocalModels is a Swift package for text inference in macOS apps and command-line tools. Its default client tries a cached MLX model first, then the signed-in Codex CLI. You can change their order or select a single provider. OpenAI and Anthropic API calls require explicit configuration and run after every configured machine provider has failed.

Add the LocalModels package directory in Xcode or add `.package(path: "../LocalModels")` to a Swift package and link the `LocalModels` product. SwiftPM resolves the pinned Brainpower dependency for the hosted API clients. The host needs access to that repository and its dependencies. The package targets macOS 14 and later.

```swift
import LocalModels

let result = try await InferenceClient().generate("Summarize the following notes: " + notes)
print(result.text, result.provider, result.model ?? "CLI default")
```

## Test app

Open `Demo/LocalModelsTester.xcodeproj`, select **LocalModelsTester** and **My Mac**, and press **⌘R**. The app links the package in the parent directory. Choose **Prepare model** to check or download MLX weights, then **Run prompt** to test generation. Select **Automatic fallback** to inspect which provider answered and any earlier failures. The initial configuration uses only cached MLX weights.

## MLX models

On an Apple silicon Mac with Metal access, install MLX-LM into a Python virtual environment. For example, using Python 3.13:

```sh
python3.13 -m venv ~/.venv
~/.venv/bin/python -m pip install 'mlx-lm==0.31.3'
```

You can pass the interpreter URL to `MLXProvider(python:)` or set `LOCALMODELS_PYTHON` to its absolute path. Automatic discovery checks the active virtual environment, the interpreter alongside an `mlx_lm` executable on PATH, a user `~/.venv` with MLX-LM installed, then `python3`. The Python runtime and weights are supplied by the host. The worker loads the selected model for each generation and releases it afterward.

| Source | How to select it |
| --- | --- |
| Model supplied with the app or installed separately | Pass `.directory(modelFolderURL)` pointing at the unpacked weights, config, and tokenizer. |
| Built-in catalog | Use `.qwenSmall` (Qwen2.5 1.5B Instruct, 4-bit) or `.qwenMedium` (7B, 4-bit). Enumerate `MLXModel.catalog` for a model picker. |
| Another Hugging Face model | Use `.repository("owner/model", revision: "commit-hash")`. The revision is optional. Choose a chat model supported by the installed MLX-LM runtime, with safetensors weights and a chat template. |

```swift
// Download on first use and reuse the Hugging Face cache on later calls.
let mlx = MLXProvider(model: .qwenSmall, downloadPolicy: .onDemand)
let localInference = InferenceClient(machine: [.mlx(mlx)])
let answer = try await localInference.generate("Suggest a title for these notes: " + notes)
```

For an install button, call `try await mlx.prepare()` to obtain the resolved model directory before inference. An optional `cacheDirectory` overrides the Hugging Face cache location. Downloads use the Hub client's cache, locking, and revision handling. The default policy, `.cachedOnly`, never requests weights over the network. Directory models always resolve locally. For fully offline operation select only MLX and use a directory or a pre-populated cache with `.cachedOnly`.

## Codex and API fallback

Codex uses the installed CLI and its login. It can send prompts to the Codex service even though the CLI runs on the Mac. The adapter starts an ephemeral, read-only session in a temporary directory, ignores user configuration, disables shell execution and web search, passes the conversation on stdin, and reads the final answer file. Set `CodexProvider(executable:model:timeout:)` to override CLI discovery, the model, or the two-minute deadline. Use a CLI version supporting the `codex exec` flags in the adapter (verified with 0.162.0).

```swift
let client = InferenceClient(
    machine: [.codex(.init()), .mlx(.init(model: .directory(modelFolderURL)))],
    cloudFallbacks: [.anthropic(apiKey: anthropicKey), .openAI(apiKey: openAIKey)]
)
let reply = try await client.generate(
    messages: [.init(.user, "My project is called Finch."),
               .init(.assistant, "Understood."),
               .init(.user, "What is the project called?")],
    instructions: "Answer in one sentence."
)
```

Cloud keys come from the caller. Each cloud entry accepts an optional model ID. The first nonempty answer wins, and its `previousFailures` describes earlier attempts. Exhaustion throws `InferenceError.unavailable` with the ordered failures. Cancellation ends the request, and a hosted provider's explicit refusal stops fallback. Each MLX call defaults to 512 output tokens and a ten-minute deadline including any download.

## Verification

```sh
swift test
python3 -B -m unittest discover -s Tests/WorkerTests
```

The default suites use fixtures and require no service credentials or GPU. To exercise real inference on a configured Mac, run either of the following:

```sh
LOCALMODELS_LIVE_MLX=1 swift test --filter liveMLX
LOCALMODELS_LIVE_CODEX=1 swift test --filter liveCodex
```

The MLX smoke test expects the small Qwen catalog model in the cache. The Codex smoke test uses the current CLI login.
