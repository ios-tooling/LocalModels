import BrainpowerCore
import Foundation
import Testing
@testable import LocalModels

private func inTempDirectory(_ body: (URL) async throws -> Void) async throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    try await body(folder)
}

@Test func machineSuccessSkipsRemainingProviders() async throws {
    try await inTempDirectory { folder in
        let script = folder.appendingPathComponent("codex")
        try """
        #!/bin/sh
        case "$*" in *--output-last-message*) ;; *) exit 2;; esac
        while [ "$1" != "--output-last-message" ]; do shift; done
        result="$2"
        /usr/bin/python3 -c 'import sys,json; sys.stdin.readline(); r=json.load(sys.stdin); print(r["instructions"],r["messages"][-1]["content"], sep="/", end="")' > "$result"
        echo diagnostic
        """.write(to: script, atomically: false, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: script.path)
        let client = InferenceClient(machine: [
            .mlx(.init(python: folder.appendingPathComponent("missing"))),
            .codex(.init(executable: script, model: "selected")),
        ], cloudFallbacks: [.openAI(apiKey: "")])
        let prompt = String(repeating: "$NON_ASCII-日\n", count: 10_000)
        let answer = try await client.generate(messages: [.init(.user, "First"), .init(.assistant, "OK"),
                                                          .init(.user, prompt)], instructions: "System")
        #expect(answer.provider == "codex")
        #expect(answer.model == "selected")
        #expect(answer.text == "System/" + prompt)
        #expect(answer.previousFailures.map(\.provider) == ["mlx"])
    }
}

@Test func exhaustedProvidersAreReportedInOrder() async throws {
    let missing = URL(fileURLWithPath: "/nonexistent/localmodels/codex")
    let client = InferenceClient(machine: [.codex(.init(executable: missing))],
                                 cloudFallbacks: [.anthropic(apiKey: " "), .openAI(apiKey: "")])
    do {
        _ = try await client.generate("test")
        Issue.record("Expected exhaustion")
    } catch InferenceError.unavailable(let failures) {
        #expect(failures.map(\.provider) == ["codex", "anthropic", "openai"])
        #expect(failures.last?.reason == "Missing API key.")
    }
}

@Test func emptyInputStopsBeforeRouting() async throws {
    let client = InferenceClient(machine: [])
    do {
        _ = try await client.generate("  ")
        Issue.record("Expected invalid request")
    } catch InferenceError.invalidRequest { }
}

@Test func refusalAndCancellationDoNotFallThrough() async throws {
    let unexpected = Backend(id: "unexpected") { _ in
        Issue.record("Unexpected fallback")
        return ("unexpected", nil)
    }
    let refusing = Backend(id: "first") { _ in throw BrainpowerError.refused("declined") }
    do {
        _ = try await InferenceClient(backends: [refusing, unexpected]).generate("test")
        Issue.record("Expected refusal")
    } catch BrainpowerError.refused { }
    let cancelled = Backend(id: "first") { _ in throw CancellationError() }
    await #expect(throws: CancellationError.self) {
        try await InferenceClient(backends: [cancelled, unexpected]).generate("test")
    }
}

@Test func processTimeoutStopsChild() async throws {
    let start = ContinuousClock.now
    do {
        _ = try await LocalProcess.run(URL(fileURLWithPath: "/bin/sleep"), arguments: ["60"],
                                       input: Data(), timeout: .milliseconds(50))
        Issue.record("Expected timeout")
    } catch InferenceError.runtime(let reason) {
        #expect(reason.contains("timed out"))
    }
    #expect(start.duration(to: .now) < .seconds(5))
}

@Test func cancellingRunningProcessSkipsFallback() async throws {
    try await inTempDirectory { folder in
        let ready = folder.appendingPathComponent("ready")
        let backend = Backend(id: "child") { _ in
            let data = try await LocalProcess.run(URL(fileURLWithPath: "/bin/sh"), arguments: [
                "-c", "echo $$ > \"$1\"; exec /bin/sleep 60", "test", ready.path,
            ], input: Data(), timeout: .seconds(10))
            return (String(decoding: data, as: UTF8.self), nil)
        }
        let fallback = Backend(id: "second") { _ in Issue.record("Unexpected fallback"); return ("", nil) }
        let task = Task { try await InferenceClient(backends: [backend, fallback]).generate("question") }
        defer { task.cancel() }
        let deadline = ContinuousClock.now.advanced(by: .seconds(3))
        while !FileManager.default.fileExists(atPath: ready.path), ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        let pid = try #require(Int32(String(contentsOf: ready, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)))
        task.cancel()
        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(kill(pid, 0) == -1 && errno == ESRCH)
    }
}

@Test func prepareBundledWeightsUsingPackagedWorker() async throws {
    try await inTempDirectory { folder in
        try Data("{}".utf8).write(to: folder.appendingPathComponent("config.json"))
        try Data("{}".utf8).write(to: folder.appendingPathComponent("tokenizer.json"))
        try Data("weight fixture".utf8).write(to: folder.appendingPathComponent("model.safetensors"))
        let mlx = MLXProvider(model: .directory(folder), python: URL(fileURLWithPath: "/usr/bin/python3"))
        #expect(try await mlx.prepare().standardizedFileURL.path == folder.standardizedFileURL.path)
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["LOCALMODELS_LIVE_MLX"] == "1"))
func liveMLX() async throws {
    let answer = try await InferenceClient(machine: [.mlx(.init(maxTokens: 16))])
        .generate("What is two plus two? Answer with a single digit.")
    #expect(answer.text.contains("4"))
    #expect(answer.provider == "mlx")
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["LOCALMODELS_LIVE_CODEX"] == "1"))
func liveCodex() async throws {
    let answer = try await InferenceClient(machine: [.codex(.init(timeout: .seconds(30)))])
        .generate("What is two plus two? Answer with a single digit.")
    #expect(answer.text.contains("4"))
    #expect(answer.provider == "codex")
}

@Test func mlxRequestPassesThroughPackagedWorker() async throws {
    try await inTempDirectory { folder in
        let python = folder.appendingPathComponent("python")
        try """
        #!/bin/sh
        export PYTHONPATH="$(dirname "$0")"
        export PYTHONDONTWRITEBYTECODE=1
        exec /usr/bin/python3 "$@"
        """.write(to: python, atomically: false, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: python.path)
        try """
        import os
        class Tokenizer:
            def apply_chat_template(self, messages, add_generation_prompt, tokenize):
                assert messages[0]["role"] == "system" and add_generation_prompt and tokenize
                return [turn["content"] for turn in messages]
        def load(path, tokenizer_config):
            assert os.environ["HF_HUB_OFFLINE"] == "1"
            assert tokenizer_config == {"trust_remote_code": False}
            return path, Tokenizer()
        def generate(model, tokenizer, prompt, max_tokens, verbose):
            return "/".join(prompt + [str(max_tokens)])
        """.write(to: folder.appendingPathComponent("mlx_lm.py"), atomically: false, encoding: .utf8)
        for name in ["config.json", "tokenizer.json", "model.safetensors"] {
            try Data("{}".utf8).write(to: folder.appendingPathComponent(name))
        }
        let mlx = MLXProvider(model: .directory(folder), python: python, maxTokens: 42)
        let result = try await InferenceClient(machine: [.mlx(mlx)]).generate("question", instructions: "brief")
        #expect(result.text == "brief/question/42")
        #expect(result.provider == "mlx")
        #expect(result.model == folder.lastPathComponent)
        #expect(result.previousFailures.isEmpty)
    }
}
