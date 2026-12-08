"""Run Megatron's pretrain_gpt.py from the current directory, logging the fraction of FP8 parameter bytes that change at each optimizer step."""
import runpy
import sys

import megatron.core.fp8_utils as fu
import megatron.core.optimizer.distrib_optimizer as do

orig = fu.quantize_param_shard


def counted(model_params, main_params, start_offsets, group, fsdp_shard_model_params=None, **kw):
    before = [p._rowwise_data.clone() for p in model_params]
    out = orig(model_params, main_params, start_offsets, group, fsdp_shard_model_params, **kw)
    changed = sum(int((b != p._rowwise_data).sum()) for b, p in zip(before, model_params))
    total = sum(b.numel() for b in before)
    print(f"FP8CHANGED {changed / max(total, 1):.6f}", flush=True)
    return out


fu.quantize_param_shard = counted
do.quantize_param_shard = counted
sys.argv = ["pretrain_gpt.py"] + sys.argv[1:]
runpy.run_path("pretrain_gpt.py", run_name="__main__")
