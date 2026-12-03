import Foundation
import LocalModels

enum Route: String, CaseIterable {
    case mlx = "MLX"
    case codex = "Codex CLI"
    case automatic = "Automatic fallback"
    case openAI = "OpenAI API"
    case anthropic = "Anthropic API"

    var usesMLX: Bool { self == .mlx || self == .automatic }
}

enum CloudService: String, CaseIterable {
    case none = "None"
    case openAI = "OpenAI"
    case anthropic = "Anthropic"
}

enum ModelSource: Hashable {
    case catalog(Int)
    case repository
    case folder
}

struct Configuration {
    var route = Route.mlx
    var modelSource = ModelSource.catalog(0)
    var repository = ""
    var folder: URL?
    var allowDownload = false
    var fallback = CloudService.none
    var openAIKey = ""
    var anthropicKey = ""

    var cloud: CloudService {
        switch route {
        case .openAI: .openAI
        case .anthropic: .anthropic
        case .automatic: fallback
        default: .none
        }
    }

    private var selectedModel: MLXModel? {
        switch modelSource {
        case .catalog(let index):
            return MLXModel.catalog.indices.contains(index) ? MLXModel.catalog[index] : nil
        case .repository:
            let id = repository.trimmingCharacters(in: .whitespacesAndNewlines)
            let parts = id.components(separatedBy: "/")
            guard parts.count == 2, parts.allSatisfy({ !$0.isEmpty }) else { return nil }
            return .repository(id)
        case .folder:
            return folder.map(MLXModel.directory)
        }
    }

    var mlx: MLXProvider? {
        selectedModel.map { MLXProvider(model: $0, downloadPolicy: allowDownload ? .onDemand : .cachedOnly) }
    }

    var client: InferenceClient? {
        var machine: [MachineProvider] = []
        if route.usesMLX {
            guard let mlx else { return nil }
            machine.append(.mlx(mlx))
        }
        if route == .codex || route == .automatic { machine.append(.codex(.init())) }

        let hosted: [CloudFallback]
        switch cloud {
        case .none: hosted = []
        case .openAI:
            let key = openAIKey.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !key.isEmpty else { return nil }
            hosted = [.openAI(apiKey: key)]
        case .anthropic:
            let key = anthropicKey.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !key.isEmpty else { return nil }
            hosted = [.anthropic(apiKey: key)]
        }
        return InferenceClient(machine: machine, cloudFallbacks: hosted)
    }
}
