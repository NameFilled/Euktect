# GPU installation

These steps set up Euktect inference on Linux with an NVIDIA GPU. On a cluster, run the CUDA checks and inference in a GPU allocation.

## Install the CUDA-enabled dependencies

Run `nvidia-smi` to confirm the GPU is visible. The example uses the CUDA 12.8 wheels for PyTorch 2.9.1 and torchvision 0.24.1. Use [NVIDIA's driver compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) and the [PyTorch wheel table](https://pytorch.org/get-started/previous-versions/#v291) to choose a wheel build for your driver and GPU. The wheels supply the CUDA runtime libraries. Euktect uses the bundled HyenaDNA implementation for inference.

```sh
git clone https://github.com/NameFilled/Euktect.git
cd Euktect
python3.11 -m venv .venv-gpu
. .venv-gpu/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1 torchvision==0.24.1
python -m pip install -r requirements.txt
python -m pip check
```

Verify that PyTorch can allocate a tensor on the first visible GPU.

```sh
python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable. Check the GPU allocation, driver and PyTorch wheel.")
device = torch.device("cuda:0")
torch.zeros(1, device=device)
print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(device)}")
PY
```

## Run a GPU inference check

Download and extract `model_ckpt_cfg.zip` from [Figshare v2](https://doi.org/10.6084/m9.figshare.29345837.v2) in the repository root. Keep each matching JSON configuration beside its inference checkpoint.

```sh
python -c 'print(">example\n" + "ACGT" * 125)' > example.fasta
python predict.py --input example.fasta --output prediction-gpu.csv \
  --ckpt model_ckpt_cfg/superkingdom/euktect_500bp_inference.pt --device cuda:0
```

The CSV should contain one prediction with four class probabilities. For [MAG refinement](../README.md#mag-refinement), set `--device cuda:0` on the `predict.py` step. Run the EukCC refinement step separately. For [paper benchmark scoring](../reproduction/README.md#fig-2gh-model-scoring), add the same device flag to the prediction command.

The 500, 1000 and 1500 bp inference checkpoints were smoke-tested separately on a SenseCore NVIDIA H100 using PyTorch 2.4.1 with CUDA 12.1. The repository CLI uses FP32 for the benchmark command.
