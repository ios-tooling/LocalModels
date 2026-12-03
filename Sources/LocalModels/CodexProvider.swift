import Foundation

public struct CodexProvider: Sendable {
    public var executable: URL?
    public var model: String?
    public var timeout: Duration

    public init(executable: URL? = nil, model: String? = nil, timeout: Duration = .seconds(120)) {
        self.executable = executable
        self.model = model
        self.timeout = timeout
    }

    var backend: Backend {
        Backend(id: "codex") { conversation in
            let binary = try executable ?? LocalProcess.executable(named: "codex")
            var arguments = ["-a", "never", "exec", "--ephemeral", "--ignore-user-config",
                             "--sandbox", "read-only", "--skip-git-repo-check", "--color", "never",
                             "--disable", "shell_tool", "--disable", "unified_exec",
                             "-c", "web_search=\"disabled\"", "--output-last-message", "answer.txt"]
            if let model { arguments += ["--model", model] }
            arguments.append("-")
            let json = try JSONEncoder().encode(conversation)
            let header = "Answer the last user message in this JSON conversation. Apply its instructions field if supplied. Return only the answer.\n"
            let data = try await LocalProcess.run(binary, arguments: arguments,
                input: Data(header.utf8) + json, resultFile: "answer.txt", timeout: timeout)
            guard let answer = String(data: data, encoding: .utf8) else {
                throw InferenceError.runtime("Codex returned invalid UTF-8.")
            }
            return (answer, model)
        }
    }
}
