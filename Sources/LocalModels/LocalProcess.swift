import Darwin
import Foundation
import os

enum LocalProcess {
    static func executable(named name: String) throws -> URL {
        let path = ProcessInfo.processInfo.environment["PATH"] ?? ""
        let folders = path.split(separator: ":").map(String.init)
            + ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"]
        for folder in folders where folder.hasPrefix("/") {
            let url = URL(fileURLWithPath: folder).appendingPathComponent(name)
            if FileManager.default.isExecutableFile(atPath: url.path) { return url }
        }
        throw InferenceError.runtime("Could not locate \(name). Supply its executable URL.")
    }

    /// Files avoid pipe-buffer deadlocks on large prompts, model answers and download logs.
    static func run(_ executable: URL, arguments: [String], input: Data,
                    environment: [String: String] = [:], resultFile: String? = nil,
                    timeout: Duration) async throws -> Data {
        try Task.checkCancellation()
        guard timeout > .zero else { throw InferenceError.invalidRequest("Timeout must be positive.") }
        let fm = FileManager.default
        let folder = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try fm.createDirectory(at: folder, withIntermediateDirectories: false,
                               attributes: [.posixPermissions: 0o700])
        defer { try? fm.removeItem(at: folder) }
        let stdinURL = folder.appendingPathComponent("input")
        let stdoutURL = folder.appendingPathComponent("stdout")
        let stderrURL = folder.appendingPathComponent("stderr")
        try input.write(to: stdinURL)
        try Data().write(to: stdoutURL)
        try Data().write(to: stderrURL)
        let stdin = try FileHandle(forReadingFrom: stdinURL)
        let stdout = try FileHandle(forWritingTo: stdoutURL)
        let stderr = try FileHandle(forWritingTo: stderrURL)
        defer { try? stdin.close(); try? stdout.close(); try? stderr.close() }

        let process = Process()
        process.executableURL = executable
        process.arguments = arguments
        process.environment = ProcessInfo.processInfo.environment.merging(environment) { _, new in new }
        process.currentDirectoryURL = folder
        process.standardInput = stdin
        process.standardOutput = resultFile == nil ? stdout : FileHandle.nullDevice
        process.standardError = stderr

        let status = try await withThrowingTaskGroup(of: Int32.self) { group in
            group.addTask { try await waitForExit(process) }
            group.addTask {
                try await Task.sleep(for: timeout)
                throw InferenceError.runtime("\(executable.lastPathComponent) timed out.")
            }
            defer { group.cancelAll() }
            return try await group.next()!
        }
        try Task.checkCancellation()
        guard status == 0 else {
            // Codex stderr can repeat the entire prompt. Keep that transcript out of errors.
            var detail = ""
            if resultFile == nil {
                let reader = try FileHandle(forReadingFrom: stderrURL)
                defer { try? reader.close() }
                let size = try reader.seekToEnd()
                try reader.seek(toOffset: size - min(size, 2048))
                let tail = String(decoding: try reader.readToEnd() ?? Data(), as: UTF8.self)
                detail = tail.split(whereSeparator: \.isNewline).last.map { " — \($0)" } ?? ""
            }
            throw InferenceError.runtime("\(executable.lastPathComponent) exited with status \(status)\(detail)")
        }
        let answer = resultFile.map { folder.appendingPathComponent($0) } ?? stdoutURL
        return try Data(contentsOf: answer)
    }

    private static func waitForExit(_ process: Process) async throws -> Int32 {
        // Serialize launch with cancellation so a cancelled task cannot leave a newly spawned child.
        let cancelled = OSAllocatedUnfairLock(initialState: false)
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                cancelled.withLock { stopped in
                    guard !stopped else {
                        continuation.resume(throwing: CancellationError())
                        return
                    }
                    process.terminationHandler = { child in
                        continuation.resume(returning: child.terminationStatus)
                    }
                    do { try process.run() } catch { continuation.resume(throwing: error) }
                }
            }
        } onCancel: {
            cancelled.withLock { stopped in
                stopped = true
                if process.isRunning { kill(process.processIdentifier, SIGKILL) }
            }
        }
    }
}
