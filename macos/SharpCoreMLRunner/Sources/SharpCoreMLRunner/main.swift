import CoreGraphics
import CoreML
import Darwin
import Foundation
import ImageIO

private let internalSize = 1536
private let patchCount = 35
private let gaussianCount = 1_179_648

private struct Arguments {
    let models: URL
    let input: URL
    let output: URL
    let computeUnits: MLComputeUnits
    let dumpPreprocessed: URL?
    let focalPixelsOverride: Float?

    static func parse() throws -> Arguments {
        var values: [String: String] = [:]
        var index = 1
        let raw = CommandLine.arguments
        while index < raw.count {
            let key = raw[index]
            guard key.hasPrefix("--"), index + 1 < raw.count else {
                throw RunnerError.usage("Unexpected argument: \(key)")
            }
            values[key] = raw[index + 1]
            index += 2
        }
        guard let models = values["--models"],
              let input = values["--input"],
              let output = values["--output"] else {
            throw RunnerError.usage(
                "Usage: sharp-coreml-runner --models DIR --input IMAGE " +
                "--output SCENE.sharpbin [--compute-units all|cpu-gpu|cpu-ne] " +
                "[--focal-px PIXELS]"
            )
        }
        let computeName = values["--compute-units"] ?? "cpu-gpu"
        let computeUnits: MLComputeUnits
        switch computeName {
        case "all": computeUnits = .all
        case "cpu-gpu": computeUnits = .cpuAndGPU
        case "cpu-ne": computeUnits = .cpuAndNeuralEngine
        default: throw RunnerError.usage("Unsupported compute units: \(computeName)")
        }
        let focalOverride: Float?
        if let rawFocal = values["--focal-px"] {
            guard let value = Float(rawFocal), value.isFinite, value > 0 else {
                throw RunnerError.usage("--focal-px must be finite and positive")
            }
            focalOverride = value
        } else {
            focalOverride = nil
        }
        return Arguments(
            models: URL(fileURLWithPath: models, isDirectory: true),
            input: URL(fileURLWithPath: input),
            output: URL(fileURLWithPath: output),
            computeUnits: computeUnits,
            dumpPreprocessed: values["--dump-preprocessed"].map {
                URL(fileURLWithPath: $0)
            },
            focalPixelsOverride: focalOverride
        )
    }
}

private enum RunnerError: Error, CustomStringConvertible {
    case usage(String)
    case image(String)
    case model(String)
    case tensor(String)

    var description: String {
        switch self {
        case .usage(let message), .image(let message), .model(let message),
             .tensor(let message): return message
        }
    }
}

private struct ImageTensor {
    let array: MLMultiArray
    let width: Int
    let height: Int
    let focalPixels: Float
}

private func number(_ value: Any?) -> Double? {
    if let number = value as? NSNumber { return number.doubleValue }
    return nil
}

private func loadImage(_ url: URL, focalPixelsOverride: Float? = nil) throws -> ImageTensor {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else {
        throw RunnerError.image("Cannot open image at \(url.path)")
    }
    let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil)
        as? [CFString: Any] ?? [:]
    let propertyWidth = Int(number(properties[kCGImagePropertyPixelWidth]) ?? 0)
    let propertyHeight = Int(number(properties[kCGImagePropertyPixelHeight]) ?? 0)
    let thumbnailOptions: [CFString: Any] = [
        kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceCreateThumbnailWithTransform: true,
        kCGImageSourceThumbnailMaxPixelSize: max(propertyWidth, propertyHeight),
    ]
    guard let image = CGImageSourceCreateThumbnailAtIndex(
        source, 0, thumbnailOptions as CFDictionary
    ) else {
        throw RunnerError.image("Cannot decode image at \(url.path)")
    }
    let width = image.width
    let height = image.height
    var rgba = [UInt8](repeating: 0, count: width * height * 4)
    let colorSpace = image.colorSpace ?? CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue
        | CGImageAlphaInfo.noneSkipLast.rawValue
    guard let context = CGContext(
        data: &rgba,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: width * 4,
        space: colorSpace,
        bitmapInfo: bitmapInfo
    ) else {
        throw RunnerError.image("Cannot allocate RGB image buffer")
    }
    context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))

    let array = try MLMultiArray(
        shape: [1, 3, NSNumber(value: internalSize), NSNumber(value: internalSize)],
        dataType: .float16
    )
    let destination = array.dataPointer.bindMemory(
        to: Float16.self,
        capacity: 3 * internalSize * internalSize
    )
    let xScale = Double(max(width - 1, 0)) / Double(internalSize - 1)
    let yScale = Double(max(height - 1, 0)) / Double(internalSize - 1)
    let plane = internalSize * internalSize
    for y in 0..<internalSize {
        let sourceY = Double(y) * yScale
        let y0 = min(Int(sourceY), height - 1)
        let y1 = min(y0 + 1, height - 1)
        let wy = Float(sourceY - Double(y0))
        for x in 0..<internalSize {
            let sourceX = Double(x) * xScale
            let x0 = min(Int(sourceX), width - 1)
            let x1 = min(x0 + 1, width - 1)
            let wx = Float(sourceX - Double(x0))
            let outputIndex = y * internalSize + x
            for channel in 0..<3 {
                let p00 = Float(rgba[(y0 * width + x0) * 4 + channel])
                let p01 = Float(rgba[(y0 * width + x1) * 4 + channel])
                let p10 = Float(rgba[(y1 * width + x0) * 4 + channel])
                let p11 = Float(rgba[(y1 * width + x1) * 4 + channel])
                let top = p00 + (p01 - p00) * wx
                let bottom = p10 + (p11 - p10) * wx
                destination[channel * plane + outputIndex] = Float16(
                    (top + (bottom - top) * wy) / 255.0
                )
            }
        }
    }

    let exif = properties[kCGImagePropertyExifDictionary] as? [CFString: Any]
    var focalMM = number(exif?[kCGImagePropertyExifFocalLenIn35mmFilm])
        ?? number(exif?[kCGImagePropertyExifFocalLength])
        ?? 30.0
    if focalMM < 10.0 { focalMM *= 8.4 }
    let diagonal = sqrt(Double(width * width + height * height))
    let filmDiagonal = sqrt(36.0 * 36.0 + 24.0 * 24.0)
    let focalPixels = focalPixelsOverride ?? Float(focalMM * diagonal / filmDiagonal)
    return ImageTensor(
        array: array,
        width: width,
        height: height,
        focalPixels: focalPixels
    )
}

private func compiledModelURL(models: URL, packageName: String) throws -> URL {
    let package = models.appendingPathComponent(packageName, isDirectory: true)
    guard FileManager.default.fileExists(atPath: package.path) else {
        throw RunnerError.model("Missing Core ML package: \(package.path)")
    }
    let stem = package.deletingPathExtension().lastPathComponent
    let cache = models.appendingPathComponent(".compiled", isDirectory: true)
    let destination = cache.appendingPathComponent("\(stem).mlmodelc", isDirectory: true)
    if FileManager.default.fileExists(atPath: destination.path) {
        let packageDate = try package.resourceValues(
            forKeys: [.contentModificationDateKey]
        ).contentModificationDate ?? .distantPast
        let compiledDate = try destination.resourceValues(
            forKeys: [.contentModificationDateKey]
        ).contentModificationDate ?? .distantPast
        if compiledDate >= packageDate { return destination }
        try FileManager.default.removeItem(at: destination)
    }
    try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
    let temporary = try MLModel.compileModel(at: package)
    try FileManager.default.copyItem(at: temporary, to: destination)
    return destination
}

private func loadModel(
    models: URL,
    packageName: String,
    computeUnits: MLComputeUnits
) throws -> MLModel {
    let configuration = MLModelConfiguration()
    configuration.computeUnits = computeUnits
    let compiled = try compiledModelURL(models: models, packageName: packageName)
    return try MLModel(contentsOf: compiled, configuration: configuration)
}

private func predictOne(
    models: URL,
    packageName: String,
    inputs: [String: MLMultiArray],
    outputName: String,
    computeUnits: MLComputeUnits
) throws -> MLMultiArray {
    try autoreleasepool {
        let model = try loadModel(
            models: models, packageName: packageName, computeUnits: computeUnits
        )
        var dictionary: [String: MLFeatureValue] = [:]
        for (name, value) in inputs {
            dictionary[name] = MLFeatureValue(multiArray: value)
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: dictionary)
        let prediction = try model.prediction(from: provider)
        guard let output = prediction.featureValue(for: outputName)?.multiArrayValue else {
            throw RunnerError.model("\(packageName) did not return \(outputName)")
        }
        return output
    }
}

private func requireContiguous(_ array: MLMultiArray, name: String) throws {
    var expected = 1
    for dimension in stride(from: array.shape.count - 1, through: 0, by: -1) {
        if array.strides[dimension].intValue != expected {
            throw RunnerError.tensor("\(name) is not contiguous")
        }
        expected *= array.shape[dimension].intValue
    }
}

private func tileView(_ patches: MLMultiArray, index: Int) throws -> MLMultiArray {
    try requireContiguous(patches, name: "normalized_patches")
    let elementsPerTile = 3 * 384 * 384
    let pointer = patches.dataPointer.advanced(by: index * elementsPerTile * 2)
    let owner = patches
    return try MLMultiArray(
        dataPointer: pointer,
        shape: [1, 3, 384, 384],
        dataType: .float16,
        strides: [elementsPerTile, 384 * 384, 384, 1].map(NSNumber.init),
        deallocator: { _ in _ = owner }
    )
}

private func runPatchEncoder(
    models: URL,
    patches: MLMultiArray,
    computeUnits: MLComputeUnits
) throws -> MLMultiArray {
    let outputElements = 3072 * 24 * 24
    let bundle = try MLMultiArray(
        shape: [patchCount, 3072, 24, 24].map(NSNumber.init),
        dataType: .float16
    )
    try requireContiguous(bundle, name: "patch feature destination")
    let destination = bundle.dataPointer.bindMemory(
        to: UInt16.self, capacity: patchCount * outputElements
    )
    try autoreleasepool {
        let model = try loadModel(
            models: models,
            packageName: "SharpPatchEncoder.mlpackage",
            computeUnits: computeUnits
        )
        for index in 0..<patchCount {
            try autoreleasepool {
                let patch = try tileView(patches, index: index)
                let provider = try MLDictionaryFeatureProvider(dictionary: [
                    "normalized_patch": MLFeatureValue(multiArray: patch),
                ])
                let prediction = try model.prediction(from: provider)
                guard let output = prediction.featureValue(
                    for: "patch_feature_bundle"
                )?.multiArrayValue else {
                    throw RunnerError.model("Patch encoder output is missing")
                }
                guard output.dataType == .float16, output.count == outputElements else {
                    throw RunnerError.tensor("Unexpected patch encoder output layout")
                }
                let source = output.dataPointer.bindMemory(
                    to: UInt16.self, capacity: outputElements
                )
                let outputShape = output.shape.map(\.intValue)
                guard outputShape == [1, 3072, 24, 24] else {
                    throw RunnerError.tensor(
                        "Unexpected patch encoder shape: \(outputShape)"
                    )
                }
                let outputStrides = output.strides.map(\.intValue)
                let destinationBase = index * outputElements
                if outputStrides == [outputElements, 24 * 24, 24, 1] {
                    destination.advanced(by: destinationBase).update(
                        from: source, count: outputElements
                    )
                } else {
                    for channel in 0..<3072 {
                        for y in 0..<24 {
                            for x in 0..<24 {
                                let sourceIndex = channel * outputStrides[1]
                                    + y * outputStrides[2]
                                    + x * outputStrides[3]
                                let destinationIndex = destinationBase
                                    + channel * 24 * 24 + y * 24 + x
                                destination[destinationIndex] = source[sourceIndex]
                            }
                        }
                    }
                }
            }
            print("Patch \(index + 1)/\(patchCount)")
        }
    }
    return bundle
}

private func scalarArray(_ value: Float) throws -> MLMultiArray {
    let array = try MLMultiArray(shape: [1], dataType: .float16)
    array.dataPointer.bindMemory(to: Float16.self, capacity: 1).pointee = Float16(value)
    return array
}

private func dumpFloat16Array(_ array: MLMultiArray, to url: URL) throws {
    try requireContiguous(array, name: "preprocessed image")
    let byteCount = array.count * 2
    let bytes = Data(bytes: array.dataPointer, count: byteCount)
    try bytes.write(to: url)
}

private func appendLittleEndian<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
    var little = value.littleEndian
    withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
}

private func writeScene(
    bundle: MLMultiArray,
    output: URL,
    width: Int,
    height: Int,
    focalPixels: Float
) throws {
    guard bundle.dataType == .float16, bundle.count == gaussianCount * 13 else {
        throw RunnerError.tensor("Unexpected gaussian bundle layout")
    }
    let bundleShape = bundle.shape.map(\.intValue)
    guard bundleShape == [1, gaussianCount, 13] else {
        throw RunnerError.tensor("Unexpected gaussian bundle shape: \(bundleShape)")
    }
    try FileManager.default.createDirectory(
        at: output.deletingLastPathComponent(), withIntermediateDirectories: true
    )
    FileManager.default.createFile(atPath: output.path, contents: nil)
    let handle = try FileHandle(forWritingTo: output)
    defer { try? handle.close() }

    var header = Data("SHARPM01".utf8)
    appendLittleEndian(UInt32(1), to: &header)
    appendLittleEndian(UInt32(gaussianCount), to: &header)
    appendLittleEndian(UInt32(height), to: &header)
    appendLittleEndian(UInt32(width), to: &header)
    appendLittleEndian(focalPixels.bitPattern, to: &header)
    try handle.write(contentsOf: header)

    let source = bundle.dataPointer.bindMemory(
        to: Float16.self, capacity: gaussianCount * 13
    )
    let sourceStrides = bundle.strides.map(\.intValue)
    func sourceValue(_ gaussian: Int, _ channel: Int) -> Float16 {
        source[gaussian * sourceStrides[1] + channel * sourceStrides[2]]
    }
    let sx = Float(width) / (2.0 * focalPixels)
    let sy = Float(height) / (2.0 * focalPixels)
    let chunkSize = 16_384

    for start in stride(from: 0, to: gaussianCount, by: chunkSize) {
        let count = min(chunkSize, gaussianCount - start)
        var values = [UInt16](repeating: 0, count: count * 3)
        for local in 0..<count {
            let gaussian = start + local
            values[local * 3] = Float16(
                Float(sourceValue(gaussian, 0)) * sx
            ).bitPattern.littleEndian
            values[local * 3 + 1] = Float16(
                Float(sourceValue(gaussian, 1)) * sy
            ).bitPattern.littleEndian
            values[local * 3 + 2] = sourceValue(gaussian, 2).bitPattern.littleEndian
        }
        try values.withUnsafeBytes { try handle.write(contentsOf: Data($0)) }
    }
    for start in stride(from: 0, to: gaussianCount, by: chunkSize) {
        let count = min(chunkSize, gaussianCount - start)
        var values = [UInt16](repeating: 0, count: count * 6)
        for local in 0..<count {
            let gaussian = start + local
            let scales: [Float] = [sx * sx, sx * sy, sx, sy * sy, sy, 1.0]
            for component in 0..<6 {
                values[local * 6 + component] = Float16(
                    Float(sourceValue(gaussian, 3 + component)) * scales[component]
                ).bitPattern.littleEndian
            }
        }
        try values.withUnsafeBytes { try handle.write(contentsOf: Data($0)) }
    }
    for start in stride(from: 0, to: gaussianCount, by: chunkSize) {
        let count = min(chunkSize, gaussianCount - start)
        var values = [UInt8](repeating: 0, count: count * 4)
        for local in 0..<count {
            let gaussian = start + local
            for component in 0..<4 {
                let value = max(
                    0.0,
                    min(1.0, Float(sourceValue(gaussian, 9 + component)))
                )
                values[local * 4 + component] = UInt8((value * 255.0).rounded())
            }
        }
        try values.withUnsafeBytes { try handle.write(contentsOf: Data($0)) }
    }
}

private func runEncoders(
    models: URL,
    image: MLMultiArray,
    computeUnits: MLComputeUnits
) throws -> (patch: MLMultiArray, image: MLMultiArray) {
    let pyramidStart = Date()
    let normalizedPatches = try predictOne(
        models: models,
        packageName: "SharpPyramid.mlpackage",
        inputs: ["image": image],
        outputName: "normalized_patches",
        computeUnits: computeUnits
    )
    print(String(format: "Pyramid: %.2fs", Date().timeIntervalSince(pyramidStart)))
    print("Encoding 35 overlapping patches")
    let patchStart = Date()
    let patchFeatures = try runPatchEncoder(
        models: models,
        patches: normalizedPatches,
        computeUnits: computeUnits
    )
    print(String(format: "Patch encoder total: %.2fs", Date().timeIntervalSince(patchStart)))
    print("Encoding low-resolution image")
    let imageStart = Date()
    let lowResolution = try tileView(normalizedPatches, index: 34)
    let imageFeatures = try predictOne(
        models: models,
        packageName: "SharpImageEncoder.mlpackage",
        inputs: ["normalized_lowres_image": lowResolution],
        outputName: "image_features",
        computeUnits: computeUnits
    )
    print(String(format: "Image encoder: %.2fs", Date().timeIntervalSince(imageStart)))
    return (patchFeatures, imageFeatures)
}

private func runDecoder(
    models: URL,
    image: MLMultiArray,
    disparity: MLMultiArray,
    patchFeatures: MLMultiArray,
    imageFeatures: MLMultiArray,
    computeUnits: MLComputeUnits
) throws -> MLMultiArray {
    try predictOne(
        models: models,
        packageName: "SharpGaussianDecoder.mlpackage",
        inputs: [
            "image": image,
            "disparity_factor": disparity,
            "patch_feature_bundle": patchFeatures,
            "image_features": imageFeatures,
        ],
        outputName: "gaussian_bundle",
        computeUnits: computeUnits
    )
}

private func run() throws {
    let arguments = try Arguments.parse()
    print("Preparing image")
    let preprocessStart = Date()
    var image: ImageTensor? = try loadImage(
        arguments.input,
        focalPixelsOverride: arguments.focalPixelsOverride
    )
    print(String(format: "Image preprocessing: %.2fs", Date().timeIntervalSince(preprocessStart)))
    guard let loadedImage = image else {
        throw RunnerError.image("Image tensor is missing")
    }
    let width = loadedImage.width
    let height = loadedImage.height
    let focalPixels = loadedImage.focalPixels
    if let dump = arguments.dumpPreprocessed {
        try dumpFloat16Array(loadedImage.array, to: dump)
        print("Saved preprocessed tensor to \(dump.path)")
        return
    }
    var encoderOutputs: (patch: MLMultiArray, image: MLMultiArray)? = try runEncoders(
        models: arguments.models,
        image: loadedImage.array,
        computeUnits: arguments.computeUnits
    )
    guard let outputs = encoderOutputs else {
        throw RunnerError.tensor("Staged encoder output is missing")
    }
    print("Decoding Gaussians")
    let decoderStart = Date()
    let disparity = try scalarArray(focalPixels / Float(width))
    let gaussianBundle = try runDecoder(
        models: arguments.models,
        image: loadedImage.array,
        disparity: disparity,
        patchFeatures: outputs.patch,
        imageFeatures: outputs.image,
        computeUnits: arguments.computeUnits
    )
    print(String(format: "Gaussian decoder: %.2fs", Date().timeIntervalSince(decoderStart)))
    encoderOutputs = nil
    image = nil

    print("Writing compact metric scene")
    let writeStart = Date()
    try writeScene(
        bundle: gaussianBundle,
        output: arguments.output,
        width: width,
        height: height,
        focalPixels: focalPixels
    )
    print(String(format: "Scene writer: %.2fs", Date().timeIntervalSince(writeStart)))
    print("Saved \(arguments.output.path)")
}

do {
    try run()
} catch {
    fputs("sharp-coreml-runner: \(error)\n", stderr)
    exit(1)
}
