import SwiftUI

@main
struct LocalModelsTesterApp: App {
    var body: some Scene {
        WindowGroup("LocalModels Tester") {
            TesterView()
        }
        .defaultSize(width: 940, height: 580)
    }
}
