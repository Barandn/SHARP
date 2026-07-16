# Sharp Monocular View Synthesis in Less Than a Second

[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://apple.github.io/ml-sharp/)
[![arXiv](https://img.shields.io/badge/arXiv-2512.10685-b31b1b.svg)](https://arxiv.org/abs/2512.10685)

This software project accompanies the research paper: _Sharp Monocular View Synthesis in Less Than a Second_
by _Lars Mescheder, Wei Dong, Shiwei Li, Xuyang Bai, Marcel Santos, Peiyun Hu, Bruno Lecouat, Mingmin Zhen, Amaël Delaunoy,
Tian Fang, Yanghai Tsin, Stephan Richter and Vladlen Koltun_.

![](data/teaser.jpg)

We present SHARP, an approach to photorealistic view synthesis from a single image. Given a single photograph, SHARP regresses the parameters of a 3D Gaussian representation of the depicted scene. This is done in less than a second on a standard GPU via a single feedforward pass through a neural network. The 3D Gaussian representation produced by SHARP can then be rendered in real time, yielding high-resolution photorealistic images for nearby views. The representation is metric, with absolute scale, supporting metric camera movements. Experimental results demonstrate that SHARP delivers robust zero-shot generalization across datasets. It sets a new state of the art on multiple datasets, reducing LPIPS by 25–34% and DISTS by 21–43% versus the best prior model, while lowering the synthesis time by three orders of magnitude.

## Getting started

We recommend to first create a python environment:

```
conda create -n sharp python=3.13
```

Afterwards, you can install the project using

```
pip install -r requirements.txt
```

To test the installation, run

```
sharp --help
```

## Local web studio

A simple local UI to drop an image, run SHARP, and orbit the resulting 3D Gaussians in the browser:

```bash
./web/run.sh
```

Then open [http://127.0.0.1:7860](http://127.0.0.1:7860). The studio now uses
the exported `output/coreml/SharpMobileFP16` packages by default, runs each
image in the isolated native Core ML process, and closes that process after
inference. It does not load the PyTorch checkpoint. The compact Core ML result
is converted to a browser-compatible PLY only after Core ML has released its
model memory, so the two memory peaks do not overlap.

Override the defaults when needed:

```bash
SHARP_COREML_MODEL_DIR=output/coreml/SharpMobileW8 \
SHARP_COREML_COMPUTE_UNITS=cpu-gpu \
./web/run.sh
```

## Using the CLI

To run prediction:

```
sharp predict -i /path/to/input/images -o /path/to/output/gaussians
```

The model checkpoint will be downloaded automatically on first run and cached locally at `~/.cache/torch/hub/checkpoints/`.

Alternatively, you can download the model directly:

```
wget https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt
```

To use a manually downloaded checkpoint, specify it with the `-c` flag:

```
sharp predict -i /path/to/input/images -o /path/to/output/gaussians -c sharp_2572gikvuh.pt
```

The results will be 3D gaussian splats (3DGS) in the output folder. The 3DGS `.ply` files are compatible to various public 3DGS renderers. We follow the OpenCV coordinate convention (x right, y down, z forward). The 3DGS scene center is roughly at (0, 0, +z). When dealing with 3rdparty renderers, please scale and rotate to re-center the scene accordingly.

## Retraining-free mobile inference

The inference entry points keep SHARP's published overlapping grid unchanged: all
`25 + 9 + 1 = 35` patch-encoder tiles are evaluated. The optimized loader removes
weights that are never called by RGB inference, retains only the intermediate ViT
features consumed by the decoder, streams the 35 tiles through a bounded
microbatch, and applies exact linear operator fusions after loading.

For lower peak memory, reduce the tile microbatch. `1` is the safest starting
point for a phone; `4` is the desktop default and is faster on machines with more
memory:

```bash
sharp predict \
  -i /path/to/input/images \
  -o /path/to/output/gaussians \
  --patch-encoder-batch-size 1
```

The legacy PLY path must convert transformed covariance matrices back to
quaternion/scale form and therefore performs a CPU float64 SVD for every
Gaussian. A mobile renderer can consume covariance directly. The mobile output
path skips that SVD and writes a structure-of-arrays payload with FP16 geometry
and UNORM8 appearance (`22` bytes per Gaussian):

```bash
sharp predict \
  -i /path/to/input/images \
  -o /path/to/output/mobile \
  --output-format mobile \
  --patch-encoder-batch-size 1
```

### Core ML export

Install the optional exporter dependency and create four sequential iOS 18 ML
Programs (one lightweight pyramid stage, two ViTs, and the decoder). The staged
layout converts and runs one large ViT at a time, which is
the recommended path for a 16 GB development Mac and phone-class memory:

```bash
pip install -r requirements-coreml.txt
python tools/export_coreml.py \
  --checkpoint sharp_2572gikvuh.pt \
  --output output/coreml/SharpMobileFP16 \
  --layout split \
  --compression fp16 \
  --patch-microbatch 1
```

For the smaller eco package, repeat with
`--output output/coreml/SharpMobileW8 --compression w8`.

The directory contains `SharpPyramid.mlpackage`, `SharpPatchEncoder.mlpackage`,
`SharpImageEncoder.mlpackage`, `SharpGaussianDecoder.mlpackage`, and a manifest
that fixes the feature order and shapes. The patch encoder is called for every
ordered `25 + 9 + 1` tile; the split does not remove or alter overlap. A
single-package compatibility export remains available with `--layout monolithic`,
but its conversion and runtime peak are substantially higher.

The Core ML interface emits one FP16 bundle ordered as NDC means, six symmetric
covariance components, RGB, and opacity. It does not export the PLY-only SVD.
`w8` applies post-training per-channel INT8 compression only to transformer
linear weights; sensitive depth,
normalization, softmax, convolution, and Gaussian-composition operations remain
floating point. `w8a8` additionally requires representative images through
`--calibration-dir` and should be accepted only after render-level validation on
the target iPhone.

Core ML conversion is memory intensive. Run export separately from inference and
other model processes, especially on a 16 GB Mac.

### Comfortable native Core ML execution on Mac

After the one-time split export, use the lightweight native command:

```bash
pip install -e .
sharp-coreml \
  -i data/teaser.jpg \
  -o output/mobile \
  -m output/coreml/SharpMobileFP16 \
  --compute-units cpu-gpu
```

`sharp-coreml` does not import PyTorch or Core ML Tools. It builds a small Swift
runner once, compiles each package into a cached `.mlmodelc`, keeps only one
large ViT model resident at a time, processes all 35 overlapping tiles, and
writes a metric `*.sharpbin` scene. Each image runs in a separate native process,
so model and ANE/GPU memory are reclaimed by macOS when the image completes.

`cpu-gpu` is the measured Mac default. The decoder currently fails ANE
compilation and Core ML retries a slower fallback when `all` is selected; forcing
CPU+GPU avoids that retry while preserving the same FP16/W8 graph.

The generated `SharpMobileFP16` directory is the quality-first default. Use
`-m output/coreml/SharpMobileW8` for the smaller/faster eco mode after accepting
its render-level validation on your own image set.

Measured on the development Apple-silicon Mac with `data/teaser.jpg` after the
compiled-model cache was warm:

| Backend | Time | Peak process RSS | Package payload |
| --- | ---: | ---: | ---: |
| PyTorch MPS, microbatch 1 | 20.16 s | 3.17 GB (about 12 GB unified MPS footprint) | 2.6 GB checkpoint |
| Core ML FP16 quality | 4.36 s | 1.45 GB | 1.2 GB |
| Core ML W8 eco | 4.22 s | 0.84 GB | 686 MB |

No run used swap. Core ML and PyTorch metadata matched, all output tensors were
finite, and repeated Core ML runs were deterministic. Attribute-level RGBA PSNR
against the PyTorch packed reference was 34.45 dB for FP16 and 33.76 dB for W8;
this is a diagnostic tensor metric, not a substitute for novel-view render
evaluation.

The regular CLI also accepts `sharp predict --backend coreml`, but the dedicated
`sharp-coreml` command has the smallest launcher footprint (about 23 MB rather
than importing the PyTorch CLI stack).

### Rendering trajectories (CUDA GPU only)

Additionally you can render videos with a camera trajectory. While the gaussians prediction works for all CPU, CUDA, and MPS, rendering videos via the `--render` option currently requires a CUDA GPU. The gsplat renderer takes a while to initialize at the first launch.

```
sharp predict -i /path/to/input/images -o /path/to/output/gaussians --render

# Or from the intermediate gaussians:
sharp render -i /path/to/output/gaussians -o /path/to/output/renderings
```

## Evaluation

Please refer to the paper for both quantitative and qualitative evaluations.
Additionally, please check out this [qualitative examples page](https://apple.github.io/ml-sharp/) containing several video comparisons against related work.

## Citation

If you find our work useful, please cite the following paper:

```bibtex
@inproceedings{Sharp2025:arxiv,
  title      = {Sharp Monocular View Synthesis in Less Than a Second},
  author     = {Lars Mescheder and Wei Dong and Shiwei Li and Xuyang Bai and Marcel Santos and Peiyun Hu and Bruno Lecouat and Mingmin Zhen and Ama\"{e}l Delaunoy and Tian Fang and Yanghai Tsin and Stephan R. Richter and Vladlen Koltun},
  journal    = {arXiv preprint arXiv:2512.10685},
  year       = {2025},
  url        = {https://arxiv.org/abs/2512.10685},
}
```

## Acknowledgements

Our codebase is built using multiple opensource contributions, please see [ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS) for more details.

## License

Please check out the repository [LICENSE](LICENSE) before using the provided code and
[LICENSE_MODEL](LICENSE_MODEL) for the released models.
