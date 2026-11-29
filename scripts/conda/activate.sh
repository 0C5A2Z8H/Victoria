# Keep the two cuBLAS libraries from the same PyTorch wheel distribution.
export LLM_SCRATCH_OLD_LD_SET="${LD_LIBRARY_PATH+x}"
export LLM_SCRATCH_OLD_LD_PATH="${LD_LIBRARY_PATH-}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
