# Native SHARP Core ML runner

This macOS 15+ executable keeps only one large SHARP Core ML stage resident at a
time. It runs the exact exported `25 + 9 + 1` overlapping tile order, retains
inter-stage tensors as FP16 `MLMultiArray`, and writes the compact metric
`.sharpbin` scene format.

The ordinary Python entry point builds this package once automatically:

```bash
sharp-coreml -i image.jpg -o output/mobile -m output/coreml/SharpMobileW8
```

To build it manually:

```bash
swift build --package-path macos/SharpCoreMLRunner -c release
```
