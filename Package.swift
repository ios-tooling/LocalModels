// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "LocalModels",
    platforms: [.macOS(.v14)],
    products: [.library(name: "LocalModels", targets: ["LocalModels"])],
    dependencies: [
        .package(url: "https://github.com/bengottlieb/Brainpower.git",
                 revision: "a2874b02e12945ceda5995a047a15f0ae80cdac4"),
    ],
    targets: [
        .target(name: "LocalModels", dependencies: [
            .product(name: "BrainpowerCore", package: "Brainpower"),
            .product(name: "BrainpowerAnthropic", package: "Brainpower"),
            .product(name: "BrainpowerOpenAI", package: "Brainpower"),
        ], resources: [.copy("Resources/mlx_worker.py")]),
        .testTarget(name: "LocalModelsTests", dependencies: [
            "LocalModels",
            .product(name: "BrainpowerCore", package: "Brainpower"),
        ]),
    ]
)
