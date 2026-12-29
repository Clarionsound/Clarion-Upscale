# Clarion Upscale 1
**Weights:** [Hugging Face (placeholder; coming soon)](https://huggingface.co/Clarionsound/Clarion-Upscale)


Clarion is a Python SDK and command-line tool for restoring compressed or band-limited audio. It processes files, NumPy arrays and PyTorch tensors. Upscale 1 runs at 44,100 Hz and preserves the input channel count.

**Inference requires local weights.** This repository contains the model implementation but no weights or audio samples. The SDK does not download models. You can list models and run the core tests without a checkpoint.

## Get started

Use Python 3.10 or newer with a compatible PyTorch build. From the repository root in a POSIX shell, create an environment and install the local package with safetensors support.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install '.[safetensors]'
clarion --version
clarion models
```

The package name is `clarion-audio`. Both the Python import and the command are `clarion`. For PyTorch checkpoints alone, use `python -m pip install .`. WAV and FLAC are good starting formats. Clarion uses SoundFile first for decoding and can fall back to FFmpeg when the executable is on your PATH.

## Restore a file

Set the path to your own trusted Upscale 1 weights and supply an input file. Choose a new output path because single-file CLI mode replaces an existing destination.

```sh
export CLARION_UPSCALE_1_WEIGHTS="$HOME/models/upscale-1/model.safetensors"
clarion info "$CLARION_UPSCALE_1_WEIGHTS"
clarion upscale input.wav -o restored.wav
```

For a local `clarion_3.1.bin` checkpoint, see [weight selection and checksum verification](docs/INTEGRATION_GUIDE.md#local-weights).

## Python

Reuse the loaded model across files. This example uses the environment variable above.

```python
import clarion

model = clarion.load("upscale-1")
result = model.enhance_file("input.wav", "restored-python.wav", overwrite=False)
print(result.output_sample_rate, result.channels)
```

## Batch processing

```sh
clarion batch ./input --output-dir ./restored --recursive --format flac --json
```

Keep the destination outside the input tree. Batch mode reports existing destinations as failures unless you specify `--overwrite`.

See the [integration guide](docs/INTEGRATION_GUIDE.md) for CLI options, local conversion, in-memory audio and troubleshooting. The [examples](examples/) cover file, directory, NumPy and custom model workflows.

## Development

Install the editable package in your environment and run the tests from the repository root.

```sh
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
```

The tests generate their own audio. To include inference, checksum and conversion tests, set `CLARION_TEST_BIN` to the full path of the reference `clarion_3.1.bin` and repeat the test command. Apple MPS and safetensors checks skip when unavailable. The test variable is independent of the inference settings.
