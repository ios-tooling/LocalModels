import Foundation

public enum MLXModel: Sendable, Equatable {
    /// An unpacked MLX model folder, including one shipped by the host app.
    case directory(URL)
    /// A Hugging Face MLX model repository. Pin a commit for reproducible downloads.
    case repository(String, revision: String? = nil)

    public static let qwenSmall = Self.repository("mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    public static let qwenMedium = Self.repository("mlx-community/Qwen2.5-7B-Instruct-4bit")
    public static let catalog: [Self] = [.qwenSmall, .qwenMedium]

    public var identifier: String {
        switch self {
        case .directory(let url): return url.lastPathComponent
        case .repository(let id, let revision): return revision.map { "\(id)@\($0)" } ?? id
        }
    }
}

public enum ModelDownloadPolicy: Sendable { case cachedOnly, onDemand }

public struct MLXProvider: Sendable {
    public var model: MLXModel
    public var downloadPolicy: ModelDownloadPolicy
    public var python: URL?
    public var cacheDirectory: URL?
    public var maxTokens: Int
    public var timeout: Duration

    public init(model: MLXModel = .qwenSmall, downloadPolicy: ModelDownloadPolicy = .cachedOnly,
                python: URL? = nil, cacheDirectory: URL? = nil, maxTokens: Int = 512,
                timeout: Duration = .seconds(600)) {
        self.model = model
        self.downloadPolicy = downloadPolicy
        self.python = python
        self.cacheDirectory = cacheDirectory
        self.maxTokens = maxTokens
        self.timeout = timeout
    }

    /// Resolve and check the model weights without running inference.
    public func prepare() async throws -> URL {
        let result = try await invoke(conversation: nil)
        guard let path = result.path else { throw InferenceError.runtime("MLX returned no model path.") }
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    var backend: Backend {
        Backend(id: "mlx") { conversation in
            let result = try await invoke(conversation: conversation)
            guard let text = result.text else { throw InferenceError.runtime("MLX returned no text.") }
            return (text, model.identifier)
        }
    }

    private struct WorkerReply: Decodable { let path: String?; let text: String? }
    private struct Turn: Encodable { let role: String; let content: String }
    private struct WorkerRequest: Encodable {
        let operation: String
        var directory: String?
        var repository: String?
        var revision: String?
        let cacheDirectory: String?
        let allowDownload: Bool
        let maxTokens: Int
        var messages: [Turn]
    }

    private func invoke(conversation: Conversation?) async throws -> WorkerReply {
        guard let worker = Bundle.module.url(forResource: "mlx_worker", withExtension: "py") else {
            throw InferenceError.runtime("Missing MLX worker resource.")
        }
        guard maxTokens > 0 else { throw InferenceError.invalidRequest("maxTokens must be positive.") }
        var turns: [Turn] = []
        if let system = conversation?.instructions { turns.append(.init(role: "system", content: system)) }
        turns += conversation?.messages.map { Turn(role: $0.role.rawValue, content: $0.content) } ?? []
        var request = WorkerRequest(operation: conversation == nil ? "prepare" : "generate",
            cacheDirectory: cacheDirectory?.path, allowDownload: downloadPolicy == .onDemand,
            maxTokens: maxTokens, messages: turns)
        switch model {
        case .directory(let url): request.directory = url.path
        case .repository(let id, let revision):
            request.repository = id
            request.revision = revision
        }
        let binary = try python ?? Self.defaultPython()
        let offline = request.directory != nil || !request.allowDownload
        let overrides = offline ? ["HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"] : [:]
        let data = try await LocalProcess.run(binary, arguments: [worker.path],
            input: JSONEncoder().encode(request), environment: overrides, timeout: timeout)
        return try JSONDecoder().decode(WorkerReply.self, from: data)
    }

    private static func defaultPython() throws -> URL {
        let env = ProcessInfo.processInfo.environment
        if let path = env["LOCALMODELS_PYTHON"], !path.isEmpty { return URL(fileURLWithPath: path) }
        if let venv = env["VIRTUAL_ENV"], !venv.isEmpty {
            return URL(fileURLWithPath: venv).appendingPathComponent("bin/python3")
        }
        if let tool = try? LocalProcess.executable(named: "mlx_lm") {
            let sibling = tool.deletingLastPathComponent().appendingPathComponent("python3")
            if FileManager.default.isExecutableFile(atPath: sibling.path) { return sibling }
        }
        let bin = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".venv/bin")
        if FileManager.default.isExecutableFile(atPath: bin.appendingPathComponent("mlx_lm").path) {
            return bin.appendingPathComponent("python3")
        }
        return try LocalProcess.executable(named: "python3")
    }
}
