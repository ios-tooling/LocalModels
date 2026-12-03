import BrainpowerAnthropic
import BrainpowerCore
import BrainpowerOpenAI
import Foundation

public struct InferenceMessage: Codable, Sendable, Equatable {
    public enum Role: String, Codable, Sendable { case user, assistant }
    public let role: Role
    public let content: String

    public init(_ role: Role, _ content: String) {
        self.role = role
        self.content = content
    }
}

struct Conversation: Encodable, Sendable {
    let instructions: String?
    let messages: [InferenceMessage]
}

public struct ProviderFailure: Sendable {
    public let provider: String
    public let reason: String
}

public struct InferenceResult: Sendable {
    public let text: String
    public let provider: String
    public let model: String?
    public let previousFailures: [ProviderFailure]
}

public enum InferenceError: LocalizedError {
    case invalidRequest(String)
    case unavailable([ProviderFailure])
    case runtime(String)

    public var errorDescription: String? {
        switch self {
        case .invalidRequest(let reason), .runtime(let reason): return reason
        case .unavailable(let failures):
            if failures.isEmpty { return "No inference providers configured." }
            return failures.map { "\($0.provider): \($0.reason)" }.joined(separator: "\n")
        }
    }
}

public enum MachineProvider: Sendable {
    case mlx(MLXProvider)
    case codex(CodexProvider)
}

public enum CloudFallback: Sendable {
    case openAI(apiKey: String, model: String? = nil)
    case anthropic(apiKey: String, model: String? = nil)
}

struct Backend: Sendable {
    let id: String
    let generate: @Sendable (Conversation) async throws -> (text: String, model: String?)
}

public struct InferenceClient: Sendable {
    private let backends: [Backend]

    public init(machine: [MachineProvider] = [.mlx(.init()), .codex(.init())],
                cloudFallbacks: [CloudFallback] = []) {
        backends = machine.map { provider in
            switch provider {
            case .mlx(let mlx): return mlx.backend
            case .codex(let codex): return codex.backend
            }
        } + cloudFallbacks.map(Self.cloudBackend)
    }

    init(backends: [Backend]) { self.backends = backends }

    public func generate(_ prompt: String, instructions: String? = nil) async throws -> InferenceResult {
        try await generate(messages: [.init(.user, prompt)], instructions: instructions)
    }

    public func generate(messages: [InferenceMessage], instructions: String? = nil) async throws -> InferenceResult {
        try Task.checkCancellation()
        guard messages.first?.role == .user, messages.last?.role == .user,
              messages.allSatisfy({ !$0.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
            throw InferenceError.invalidRequest("Supply nonempty turns beginning and ending with a user message.")
        }

        let conversation = Conversation(instructions: instructions, messages: messages)
        var failures: [ProviderFailure] = []
        for backend in backends {
            try Task.checkCancellation()
            do {
                let result = try await backend.generate(conversation)
                try Task.checkCancellation()
                guard !result.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                    throw InferenceError.runtime("The provider returned no text.")
                }
                return .init(text: result.text, provider: backend.id, model: result.model,
                             previousFailures: failures)
            } catch is CancellationError {
                throw CancellationError()
            } catch BrainpowerError.refused(let message) {
                throw BrainpowerError.refused(message)
            } catch {
                try Task.checkCancellation()
                failures.append(.init(provider: backend.id, reason: error.localizedDescription))
            }
        }
        throw InferenceError.unavailable(failures)
    }

    private static func cloudBackend(_ fallback: CloudFallback) -> Backend {
        let provider: any LLMProvider
        let model: String?
        let key: String
        switch fallback {
        case .openAI(let apiKey, let choice):
            key = apiKey
            provider = OpenAIProvider(apiKey: key)
            model = choice
        case .anthropic(let apiKey, let choice):
            key = apiKey
            provider = AnthropicProvider(apiKey: key)
            model = choice
        }
        return Backend(id: provider.id) { conversation in
            guard !key.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw InferenceError.runtime("Missing API key.")
            }
            let messages: [ChatMessage] = conversation.messages.map {
                .init(role: $0.role == .user ? .user : .assistant, text: $0.content)
            }
            let reply = try await provider.reply(to: .init(instructions: conversation.instructions,
                messages: messages, model: model.map(ModelChoice.exact) ?? .balanced))
            if reply.finishReason == .refusal { throw BrainpowerError.refused(reply.text) }
            return (reply.text, reply.model)
        }
    }
}
