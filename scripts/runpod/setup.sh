#!/bin/bash
# One-time environment setup on a Runpod GPU pod (Linux, official PyTorch image, CUDA >= 12.8).
# usage: bash scripts/runpod/setup.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
# Ubuntu 24.04 images mark the system Python as externally managed (PEP 668); this pod is single-use.
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"
pip install -q --upgrade pip || echo "WARN: pip upgrade skipped"
# Same library versions as the local runs (transformers 5.22.2, peft 0.22.0).
pip install -q "transformers==5.22.2" "peft==0.22.0" accelerate "huggingface_hub[hf_transfer]" av pandas pyarrow pillow scikit-learn
# Fast kernels for Qwen3.5's gated-DeltaNet layers (pure Triton) and hub kernels (causal_conv1d).
pip install -q flash-linear-attention || echo "WARN: flash-linear-attention not installed (torch fallback, slower)"
pip install -q kernels || echo "WARN: kernels not installed (causal_conv1d torch fallback)"
python - <<'EOF'
import transformers, peft, av
print("transformers", transformers.__version__, "peft", peft.__version__, "av", av.__version__)
try:
    import fla; print("fla", fla.__version__)
except Exception as e:
    print("fla missing:", e)
EOF
df -h . | tail -1
echo SETUP_OK
