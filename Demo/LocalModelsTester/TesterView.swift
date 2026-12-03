import AppKit
import LocalModels
import SwiftUI

struct TesterView: View {
    @State private var config = Configuration()
    @State private var prompt = "What is two plus two? Reply with a single digit."
    @State private var task: Task<Void, Never>?
    @State private var status = ""
    @State private var output = ""
    @State private var errorText = ""
    @State private var attempts: [ProviderFailure] = []

    var body: some View {
        HStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    Text("Configuration").font(.headline)
                    providerControls
                    if config.route.usesMLX { mlxControls }
                    if config.cloud != .none {
                        Divider()
                        SecureField("\(config.cloud.rawValue) API key", text: config.cloud == .openAI
                                    ? $config.openAIKey : $config.anthropicKey)
                            .textFieldStyle(.roundedBorder)
                        Text("Keys are held in memory for this window.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(20)
                .disabled(task != nil)
            }
            .frame(width: 278)
            .background(.bar)
            Divider()
            VStack(alignment: .leading, spacing: 12) {
                Text("Prompt").font(.headline)
                TextEditor(text: $prompt)
                    .font(.body)
                    .padding(6)
                    .scrollContentBackground(.hidden)
                    .background(.background, in: RoundedRectangle(cornerRadius: 6))
                    .overlay { RoundedRectangle(cornerRadius: 6).strokeBorder(.quaternary) }
                    .frame(height: 100)
                    .accessibilityLabel("Prompt")
                    .disabled(task != nil)
                HStack {
                    Button("Run prompt", systemImage: "play.fill", action: generate)
                        .buttonStyle(.borderedProminent)
                        .keyboardShortcut(.return, modifiers: .command)
                        .disabled(task != nil || config.client == nil ||
                                  prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    if task != nil {
                        ProgressView().controlSize(.small)
                        Button("Cancel") { task?.cancel() }
                    }
                }
                Divider().padding(.vertical, 4)
                Text("Result").font(.headline)
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        if !status.isEmpty {
                            Text(status).font(.callout).foregroundStyle(.secondary)
                        }
                        if !output.isEmpty { Text(verbatim: output) }
                        if !errorText.isEmpty { Text(verbatim: errorText).foregroundStyle(.red) }
                        if !attempts.isEmpty {
                            Text("Provider attempts").font(.subheadline.bold())
                            ForEach(Array(attempts.enumerated()), id: \.offset) { entry in
                                Text("\(entry.element.provider) · \(entry.element.reason)")
                                    .font(.callout)
                            }
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
                }
                .frame(maxHeight: .infinity)
            }
            .padding(24)
        }
        .frame(minWidth: 720, minHeight: 465)
        .onDisappear { task?.cancel() }
    }

    @ViewBuilder private var providerControls: some View {
        Picker("Provider", selection: $config.route) {
            ForEach(Route.allCases, id: \.self) { Text($0.rawValue).tag($0) }
        }
        if config.route == .automatic {
            Picker("API fallback", selection: $config.fallback) {
                ForEach(CloudService.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }
            Text((["MLX", "Codex CLI"] + (config.cloud == .none ? [] : [config.cloud.rawValue]))
                .joined(separator: " → "))
                .font(.caption).foregroundStyle(.secondary)
        }
    }

    @ViewBuilder private var mlxControls: some View {
        Divider()
        Picker("MLX model", selection: $config.modelSource) {
            ForEach(MLXModel.catalog.indices, id: \.self) { index in
                let name = MLXModel.catalog[index].identifier.components(separatedBy: "/").last
                Text(name ?? MLXModel.catalog[index].identifier).tag(ModelSource.catalog(index))
            }
            Divider()
            Text("Custom repository").tag(ModelSource.repository)
            Text("Local folder").tag(ModelSource.folder)
        }
        if config.modelSource == .folder {
            Button("Choose model folder…") {
                let panel = NSOpenPanel()
                panel.canChooseDirectories = true
                panel.canChooseFiles = false
                if panel.runModal() == .OK { config.folder = panel.url }
            }
            if let folder = config.folder {
                Text(folder.path).font(.caption).textSelection(.enabled)
            }
        } else {
            if config.modelSource == .repository {
                TextField("owner/model", text: $config.repository)
                    .textFieldStyle(.roundedBorder)
                    .accessibilityLabel("Hugging Face repository")
            }
            Toggle("Allow model download", isOn: $config.allowDownload)
        }
        Button("Prepare model", action: prepare).disabled(config.mlx == nil)
    }

    private func generate() {
        guard let client = config.client else { return }
        let input = prompt
        start("Generating…") {
            let result = try await client.generate(input)
            try Task.checkCancellation()
            output = result.text
            attempts = result.previousFailures
            return [result.provider, result.model].compactMap { $0 }.joined(separator: " · ")
        }
    }

    private func prepare() {
        guard let mlx = config.mlx else { return }
        start("Preparing model…") {
            let url = try await mlx.prepare()
            try Task.checkCancellation()
            output = url.path
            return "Model ready · " + mlx.model.identifier
        }
    }

    private func start(_ label: String, operation: @escaping @MainActor () async throws -> String) {
        guard task == nil else { return }
        status = label
        output = ""
        errorText = ""
        attempts = []
        task = Task { @MainActor in
            let started = ContinuousClock.now
            defer { task = nil }
            do {
                let detail = try await operation()
                status = detail + " · " + started.duration(to: .now).formatted(.units(
                    allowed: [.seconds], fractionalPart: .show(length: 1)))
            } catch is CancellationError {
                status = "Cancelled"
            } catch InferenceError.unavailable(let failures) where !failures.isEmpty {
                status = "No provider returned an answer"
                attempts = failures
            } catch {
                status = "Failed"
                errorText = error.localizedDescription
            }
        }
    }
}
