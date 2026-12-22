# Batch `move`'s closing run, 2026-12-02

The rows tagged `@gpu` and `@cuda-image` (BEHAVIOUR-SPECS.md, "How a scenario is written"), which CI does not run, run by the coordinating session on homelab, at academia's `main` **1ee05a2** (tree 4f10fb21be8f92adf50b589c64bacdc78aff4439, checked on homelab after the copy).

**All 12 pass**, with 202 skipped. That is 83 steps passed and none failed, in 2 min 48 s (07:40:59 to 07:43:47 UTC).

| Row | Tag | Time |
|---|---|---|
| BS-26, the fine-tune (20 steps) | `@gpu` | 46.0 s |
| BS-26, the pretraining (50 steps) | `@gpu` | 11.8 s |
| BS-28 | `@gpu` | 13.1 s |
| BS-57 | `@gpu` | 21.7 s |
| BS-107, the GPU row (`completer-context:error`) | `@gpu` | 4.6 s |
| BS-78 | `@gpu` | 1.9 s |
| BS-59 | `@cuda-image` | 33.8 s |
| BS-66 | `@cuda-image` | 0.2 s |
| BS-71 | `@cuda-image` | 28.7 s |
| BS-73 | `@cuda-image` | 0.0 s |
| BS-74, the CUDA image's row | `@cuda-image` | 4.7 s |
| BS-77 | `@cuda-image` | 1.3 s |

## Where and how

- **homelab:** Core Ultra 5 125H, its Arc iGPU (PCI 8086:7D55, driver i915) as `/dev/dri/renderD128`. Ubuntu 24.04, kernel 6.8.0-147, containerd 2.2.3. The user was `ubuntu`, in the groups `containerd` and `render`, and no step used root.
- **The images:** built on homelab with `tools/build_image.sh` (Arc) and `build.py --variant cuda`, into a namespace of the run's own, `academia-close`. Both were built from nothing: the base was pulled, and no layer came from another host.
  - `academia:close-1ee05a2`: sha256:e9c6fe25fd7a169cf0b33597e161c2efae81c596c30f029de8b8132a90bc4375, 2.42 GiB, 07:16:52 to 07:35:06.
  - `academia:close-1ee05a2-cuda`: sha256:3f740d26940eaa3f336d96d0ef0db57cf063a18a5c854fc2452c094edd2662b0, 2.69 GiB, to 07:40:28.
  - The Arc image's kept layer has the key 862d3dcabf45f3f737137335, CI's. Its `contents.txt` is identical to the one CI built in run 38 (sha256 2ecf6f69…).
- **The command:** `behave test --tags="@gpu or @cuda-image"` with `ACADEMIA_NAMESPACE=academia-close`, `ACADEMIA_IMAGE`, `ACADEMIA_CUDA_IMAGE` and `ACADEMIA_TEST_GPU=/dev/dri/renderD128`. behave 1.3.3 and gherkin-official 42.0.1, as `tools/specs/requirements.txt` pins them.
- **Beside it:** homelab's drome and the llama.cpp services `llama-qwen4b`, `llama-inkling` (both on the Arc) and `llama-olala` (CPU) were running and idle. Nothing was stopped for the run.

## Afterwards

- No container was left in `academia-close` or `academia-close-a`.
- No test root was left, and nothing named `academia-*` or `.academia-*` was left in `/tmp`.
- containerd's namespace `drome` lists the same images, with the same digests, as before the build (`drome-before.txt`, `drome-after.txt`).
- The two images and the Ubuntu base were kept in `academia-close`, and the build cache in `~/.cache/academia-build`, for the owner to decide.

**Not shown:** the CUDA image on a real NVIDIA GPU. No row asks for one, and BS-59 and BS-74 run that image on the CPU.

The report, `behave.json`, kept with the run's logs outside this repository, has the sha256 e647893afd62d1d8d465f61732b10ca36d690965497d03ce154e584f02f8e999.
