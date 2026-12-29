# Using Clarion

Start with the [installation instructions](../README.md#get-started). Run `clarion models --json` to inspect the registered model, its aliases and its defaults without loading weights.

## Local weights

Keep model files outside the checkout. Use a trusted Upscale 1 safetensors file or a compatible Clarion 3.1 PyTorch checkpoint. Keep an exported bundle's `config.json` beside its `model.safetensors`. Older Clarion 1.0 and Apollo models are incompatible.

Clarion checks these locations in order.

1. A file or bundle directory supplied with `--weights` or Python's `weights=`.
2. `CLARION_UPSCALE_1_WEIGHTS`, then `CLARION_WEIGHTS`.
3. The search directory supplied with `--weights-dir` or `weights_dir=`, then `CLARION_WEIGHTS_DIR`.

Each search directory is checked for `model.safetensors`, `clarion_upscale_1.safetensors` and `clarion_3.1.bin`, in that order. A missing explicit file or invalid weight environment variable stops resolution. Clear stale variables before using directory search.

### Verify a PyTorch checkpoint

The registry includes a reference SHA-256 digest for the filename `clarion_3.1.bin` only.

```text
ef10fd9510f44133ac3407ff036aef3ae8f4b168be0bdc1e358466843e5f3898
```

```sh
weights="$HOME/models/upscale-1/clarion_3.1.bin"
clarion upscale input.wav -o restored.wav --weights "$weights" --verify-sha256
```

In Python, use `clarion.load("upscale-1", weights=path, verify_sha256=True)`. Verification rejects unknown filenames, including safetensors files. Use a trusted checksum supplied with your safetensors bundle instead. The `info` command reads the checkpoint to display metadata, so use it only with trusted files.

### Convert locally

With the safetensors extra installed, select a fresh destination outside the repository. The following command verifies the source digest and writes `model.safetensors`, `config.json` and `checksums.sha256` locally.

```sh
clarion export-weights "$HOME/models/upscale-1/clarion_3.1.bin" \
  "$HOME/models/upscale-1-export" --verify-release-sha256
clarion info "$HOME/models/upscale-1-export" --json
```

## CLI reference

Run `clarion --help` or append `--help` to any subcommand. These examples assume the weight environment variable from the [quickstart](../README.md#restore-a-file) is set.

```sh
clarion upscale input.wav -o output.wav --device cpu --sample-rate input
clarion batch ./tracks -O ./processed --recursive --suffix _restored --json
```

| Option | Behavior |
| --- | --- |
| `--device auto` | Selects CUDA, then Apple MPS, then CPU according to availability. Use `--device cpu` to force CPU inference. |
| `--sample-rate` | Defaults to `native` (44,100 Hz). Use `input` for the source rate or an integer for a specific output rate. |
| `--steps`, `--seed` | Upscale 1 defaults to two inference steps and seed zero. |
| `--level-mode match-rms` | Matches output RMS to input RMS. The default is `preserve`. |
| `--peak-limit 0.99` | Sets an optional peak ceiling. Values must be greater than zero and at most one. |
| `--fail-fast` | Stops a batch at its first failure. Otherwise processing continues and the final report includes failed files. |

A completed batch returns exit code 1 if any file failed and 0 on success. Argument errors and handled setup errors return 2. For compressed formats, check that your local FFmpeg build supports the codec or try WAV.

## In-memory audio

SoundFile returns mono samples as a vector and multichannel samples as frames by channels. Pass the source rate alongside the array and use the returned rate when saving.

```python
import soundfile as sf
import clarion

model = clarion.load("upscale-1", device="auto")
audio, rate = sf.read("input.wav", dtype="float32")
result = model.enhance(audio, rate, target_sample_rate="input", seed=0)
print(result.audio.shape, result.sample_rate)
result.save("array-output.wav", overwrite=False)
```

## Example scripts

Run from the repository root. The first three commands use the same weight settings as the CLI and accept an explicit `--weights` override. The registry example uses a passthrough adapter and needs no trained model.

```sh
python examples/enhance_file.py input.wav single.wav
python examples/batch_directory.py ./tracks ./processed --recursive
python examples/in_memory_numpy.py --input input.wav --output excerpt.wav
python examples/custom_model_registry.py
```
