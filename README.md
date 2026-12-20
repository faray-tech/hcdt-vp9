# hcdt-vp9

**hcdt-vp9 is a Closed-Loop Compressed-Domain-Guided VP9 transcoder for H.264 (AVC), H.265 (HEVC), AV1, VP8, and VP9 video streams**.

VP9 is one of the most widely used video codecs on the web, and almost every modern browser, phone, TV, and GPU includes a fast hardware VP9 decoder. However, hardware VP9 encoders are rare which leaves users stuck with slow CPU software encoding. hcdt-vp9 fills this gap by accelerating VP9 transcoding on standard CPUs and CUDA GPUs.

**What this means:** A normal video transcoder decodes the input video into raw pixels, ignores all structural hints from the original file, and spends ~70–90% of its time re-searching where objects moved and how each frame should be split into blocks from scratch. hcdt-vp9 instead reuses the block layouts, motion vectors, and quality hints already stored inside the input video stream to skip most of that search work, while still running a standard VP9 pixel reconstruction loop so errors never build up across frames. Replacing that sequential, branch-heavy search tree turns video encoding into a task that can be well parallelized to run on GPUs.

**How it works:** Translating block and motion hints from another codec such as H.264 or AV1 into optimal VP9 is tricky because each codec splits blocks and encodes motion differently. To solve this without complex hand-written rules, hcdt-vp9 uses an offline Flip-Graph search which is inspired by algebraic tensor-decomposition discovery like AlphaTensor. It is a GPU search engine that tests millions of candidate math formulas against hundreds of thousands of real video blocks, repeatedly applying local transformations until it finds a formula with the fewest possible operations. During encode, replacing deep branch-heavy if/else search loops cuts CPU compute time.

**Limitations:** Because block layouts and motion vectors are mapped directly from the input stream's spatial and temporal grid, output videos must keep the same resolution, aspect ratio, and frame rate as the source.

It provides two production-usable encoding modes covering opposite ends of the speed/efficiency trade-off:
- libvpx-guided: Injects compressed-domain partition, motion-vector, interpolation-filter, transform-size, intra-mode, and zero-residual/EOB priors directly into libvpx-vp9's RDO loop to accelerate libvpx without sacrificing BD-rate.
- cuda-fast: A standalone multi-GPU CUDA VP9 encoder with CPU range-coded bitstream packing for high-throughput batch transcoding and fast VP9→VP9 transrating at 6x–20x speedups over multi-threaded libvpx. Compromises on quality for much quicker encoding speeds.

The pipeline currently targets 8-bit 4:2:0 video and is written in C++17 and CUDA. So far, only Windows x64 has been tested. The codebase should build on Linux with minor environment adjustments.

---

## Performance

Tested on Ryzen 5800X3D, 64GB RAM, 2x RTX 2080 Ti running Windows 10 1909.

### 1. Multi-Codec Transcoding vs. Default libvpx-vp9

BD-rate is used to measure the bitrate/quality efficiency trade-off during video encoding. A lower value is better, meaning less bitrate is needed for the same visual quality. Transrating refers to re-encoding a video into the same codec at a lower bitrate to shrink file size without changing formats.

4-point Bjontegaard BD-rate and throughput across unseen 120-frame clips, compared directly against unmodified libvpx-vp9 with -cpu-used 2:

| Source Codec | libvpx-vp9 (-cpu-used 2) | libvpx-guided FPS & Speedup | libvpx-guided Y-BD-Rate vs. Stock | cuda-fast (2x GPU) E2E/Core FPS | cuda-fast Speedup (E2E/Core) | cuda-fast Y-BD-Rate vs. Stock |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **H.264 / AVC** (720p) | 13.02 FPS | **14.37 FPS** (1.12x, up to 1.23x) | **-0.21%** | **49.16 / 87.26 FPS** | **3.79x / 6.69x** | +106.86% |
| **H.265 / HEVC** (720p) | 12.63 FPS | **15.63 FPS** (1.26x, up to 1.44x) | **+0.91%** | **44.65 / 85.08 FPS** | **3.55x / 6.72x** | +99.90% |
| **AV1** (720p) | 10.67 FPS | **11.29 FPS** (1.07x, up to 1.20x) | **-0.17%** | **28.24 / 94.90 FPS** | **2.64x / 8.90x** | +102.19% |
| **VP8** (1080p) | 4.41 FPS | **5.61 FPS** (1.27x, up to 1.32x) | **+0.60%** | **16.64 / 66.22 FPS** | **3.90x / 15.37x** | +82.16% |
| **VP9 → VP9** (720p transrate) | 11.80 FPS | **15.02 FPS** (1.27x, up to 1.29x) | **-0.35%** | **41.83 / 97.47 FPS** | **3.54x / 8.27x** | +90.35% |

> **Note on E2E vs. Core FPS:** *E2E FPS* includes single-stream CPU container demuxing and source software decoding. *Core FPS* measures the GPU VP9 encoder + CPU boolean range-coder stage directly.

### 2. VP9 to VP9 Transrating

Head-to-head comparison against libvpx-vp9 with -cpu-used 2 on high-resolution footage with libvpx-guided evaluated at CQ32, 16 threads & cuda-fast evaluated at CQ36:

| Input Stream | libvpx-vp9 (CQ32/CQ36) | libvpx-guided (CQ32) | libvpx-guided Delta vs. Stock | cuda-fast (2x GPU, CQ36) E2E/Core | cuda-fast Core Speedup & Rate Delta vs. Stock |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **1920x1080 @ 60 fps** (cinematic video) | 7.48 / 10.97 FPS | **9.84 FPS** (1.32x) | -0.02% rate, -0.13 dB Y-PSNR | **25.10 / 81.96 FPS** | **7.47x** (+22.2% rate, 37.46 dB Y) |
| **3840x2160 @ 24 fps** (4K nature footage) | 2.12 / 3.15 FPS | **2.52 FPS** (1.19x) | -0.10% rate, -0.06 dB Y-PSNR | **5.61 / 38.63 FPS** | **12.26x** (-3.7% rate, 40.46 dB Y) |
| **7680x4320 @ 30 fps** (8K high-motion) | 0.48 / 0.48 FPS | **0.54 FPS** (1.12x) | -0.04% rate, -0.06 dB Y-PSNR | **1.71 / 9.99 FPS** | **20.80x** (-4.8% rate, 38.61 dB Y) |

> **Note on E2E vs. Core FPS:** *E2E FPS* includes single-stream CPU container demuxing and source software decoding. *Core FPS* measures the GPU VP9 encoder + CPU boolean range-coder stage directly.

---

## Features

- **Five native compressed-domain frontends:** In-process packet decoding paired with 4x4-block compressed-domain metadata extraction for H.264 (AVC), H.265 (HEVC), AV1, VP8, and VP9 transrating, including automatic mid-stream keyframe resolution-change normalization.
- **Guided libvpx-vp9 RDO acceleration:**
  - Hard-locks and soft-shortlists 64x64 → 4x4 superblock partitions from discovered bilinear circuits.
  - Projects source motion vectors across temporal reference distances to clamp NEWMV search radii.
  - Prunes VP9 switchable 8-tap sub-pixel interpolation filters, transform sizes, 10-mode directional intra predictors, and zero-residual blocks.
- **Standalone Multi-GPU CUDA VP9 Encoder:**
  - Shards GOPs concurrently across 1 or 2+ NVIDIA GPUs with persistent device buffer pools.
  - Synthesizes 64x64 superblock trees, 8-segment dynamic-programming quantizer maps, and invisible AltRef + show_existing_frame hierarchical GOP schedules directly from compressed-domain invariants.
  - Executes bit-exact CUDA forward/inverse DCT/ADST transforms, 8-tap polyphase sub-pixel motion compensation, and 10-mode intra prediction.
- **Offline Flip-Graph Circuit Discovery:** Dual-GPU counterfactual libvpx oracle + parallel-tempering flip-graph search that discovers low-rank integer-factor bilinear transcoding circuits.
- **One-step bitrate transrating & audio muxing:** Supports constant quality, target bitrate, fractional transrating, and audio muxing.

---

## Usage

### CLI Options

```text
Usage:
  hcdt-vp9 selftest
  hcdt-vp9 transcode -i <in.mp4|.webm|.mkv> -o <out.ivf|.webm|.mkv> [options]
  hcdt-vp9 benchmark [-i <in.mp4|.webm>] [options]
  hcdt-vp9 discover  [--codec <h264|h265|av1|vp9|vp8>] [options]
  hcdt-vp9 inspect-model <path.bin>

Transcode Options:
  -i, --input <file>         Input video (.mp4, .mkv, .webm, .ivf in H.264, HEVC, AV1, VP8, or VP9)
  -o, --output <file>        Output VP9 file (.webm, .mkv, or raw .ivf)
  --backend <mode>           Encoder backend: libvpx-guided (default), cuda-fast, or libvpx-stock
  --model <path.bin>         Discovered model binary (default: auto-selects models/<codec>_to_vp9_discovered.bin)
  --cq <0..63>               Constant quality level (0 = automatic harmonic QP match to source)
  -b, --bitrate <kbps>       Target video bitrate in kbps (0 = CQ / harmonic mode)
  --transrate <ratio>        Target video bitrate as a fraction of input bitrate, e.g. 0.5 (alias: --bitrate-ratio)
  --mux-audio                Mux source audio into output (.webm encodes 128k Opus, .mkv stream-copies audio)
  --cpu-used <0..8>          libvpx speed preset for libvpx-guided / libvpx-stock (default: 2)
  --threads <N>              Worker thread count for libvpx row-mt encoding (default: 8)
  --gpus 1                   Number of CUDA GPUs for GOP-parallel GPU transcoding (default: uses up to 2 GPUs)
  --keyint <N>               Maximum keyframe interval in frames (default: 60)
  --qoffset <N>              Global VP9 qindex offset (-255..+255) relative to harmonic QP mapping
  --frames <N>               Maximum number of frames to transcode (0 = full video)
  --ablation <mask>          Guided hook mask: all (default), part-only, part+mv, part+mv+filter,
                             with-aq, mv-only, filter-only, or tx-only
  --no-altref                Disable invisible AltRef + show_existing_frame superframes on GPU backend
  --no-segments              Disable 8-segment DP quantization on GPU backend
  --verify                   Decode output stream and verify 0-LSB reconstruction drift & PSNR
  -v, --verbose / --quiet    Toggle detailed per-run telemetry
```

### Common Workflows

**1. High-efficiency archival transcode:**

```powershell
.\build\hcdt-vp9.exe transcode -i input.mp4 -o output.webm --backend libvpx-guided --cpu-used 2 --threads 16 --cq 28 --mux-audio
```

**2. Fast 50%-bitrate transrating:**

```powershell
# Maximum compression efficiency:
.\build\hcdt-vp9.exe transcode -i clip_input.webm -o clip_half_cpu.webm --backend libvpx-guided --cpu-used 3 --transrate 0.5 --mux-audio

# Maximum GPU throughput:
.\build\hcdt-vp9.exe transcode -i clip_input.webm -o clip_half_gpu.webm --backend cuda-fast --transrate 0.5 --mux-audio
```

**3. Run a head-to-head benchmark on any clip:**

```powershell
.\build\hcdt-vp9.exe benchmark -i input.mp4 --frames 120 --cpu-used 2 --cq 28 --ablation-sweep
```

**4. Run offline dual-GPU circuit discovery on a custom corpus:**

Copy videopaths.example.txt to videopaths.txt, then run:

```powershell
.\build\hcdt-vp9.exe discover --codec h264 --video-paths videopaths.txt --budget-sec 4500
```

---

## Building

### Requirements

- **C++17 & C11 compiler**
- **CMake** 3.22 or newer
- **NVIDIA CUDA Toolkit** 11.8 or newer
- **Perl** required at configure time to generate libvpx RTCD headers, but should be included with Git for Windows/Strawberry Perl/Linux base packages
- **Git** used by scripts/setup_deps to fetch pinned third-party codec sources and apply compressed-domain hooks
- **FFmpeg development libraries** point `FFMPEG_ROOT` at your FFmpeg SDK directory on Windows or install via pkg-config on Linux
- **NASM 2.14+ or YASM** *(optional)* used for SVT-AV1 x86_64 SIMD

### Bootstrap & Build Commands (Windows)

**1. Fetch pinned third-party sources and apply patches:**

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_deps.ps1
```

**2. Build with build.bat:**

```powershell
$env:FFMPEG_ROOT = "C:\path\to\ffmpeg-dev"
.\build.bat
```

Or invoke CMake directly:

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFFMPEG_ROOT="C:/path/to/ffmpeg-dev"
cmake --build build --config Release --parallel 16
```

This produces build\hcdt-vp9.exe and build\openhevc_dec.dll.

Useful CMake options:

```powershell
# Override target GPU architectures:
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="75;86;89"

# Reset all *-src vendor checkouts to exact pinned commits and re-apply patches:
powershell -ExecutionPolicy Bypass -File .\scripts\setup_deps.ps1 -Force
```

### Bootstrap & Build Commands (Linux)

```bash
./scripts/setup_deps.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### Running Tests

```powershell
.\build\hcdt-vp9.exe selftest
```

Runs all 6 built-in normative verification suites across every detected CUDA GPU with zero external test clips required:
1. CUDA VP9 DSP Bit-Exactness
2. 8-Segment Quantization DP & AltRef Superframe Scheduler
3. End-to-End H.264 → GPU VP9 tests
4. Native Multi-Codec Frontends roundtrips
5. VP9 → VP9 Compressed-Domain Transrating
6. VP8 → VP9 Compressed-Domain Transcoding

---

## Disclaimer

The source code of hcdt-vp9 is fully LLM-generated.

Used models: Gemini 4 Carbon, Gemini 4 Argon.

---

## License & Patent Notice

- `hcdt-vp9`'s original code is licensed under the **3-Clause BSD License**, see [LICENSE](LICENSE).
- Only permissively licensed third-party libraries are statically linked and LGPL-2.1 shared libraries are dynamically linked. Full copyright notices, license texts, pinned commits, patch obligations, and binary redistribution rules are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Example Media Disclaimer: No copyright or ownership is claimed over video files provided in the video-inputs/ and video-outputs/ folders.
- Patent Disclaimer: Video compression standards supported by this software may be covered by patents held by various parties and patent pools such as Via LA and Access Advance. In particular, compiling OpenH264 from source code is not covered by Cisco's precompiled binary MPEG LA patent program. Open-source software licenses in this repository do not grant third-party essential patent rights beyond those expressly stated in the [Alliance for Open Media Patent License 1.0](THIRD_PARTY_NOTICES.md). Anyone building, using, or distributing binaries is responsible for ensuring compliance with any patent licensing requirements in their jurisdiction.
