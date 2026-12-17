# Source this file from the assignment directory. Changes apply to this shell.
if ! python -c 'import importlib.util as u; assert all(u.find_spec(p) for p in ("torch", "triton", "numpy"))' 2>/dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh" || return 1
    conda activate cellpose || return 1
fi
export PATH="/usr/local/cuda/bin:$PATH"
python - <<'PY'
import torch
import triton

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Check the driver and the active Python environment.")
print(torch.cuda.get_device_properties(0))
print(f"PyTorch {torch.__version__}, Triton {triton.__version__}")
PY
