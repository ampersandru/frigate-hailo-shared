#!/usr/bin/env python3
"""Accuracy gate: SDK_NATIVE (float) vs SDK_QUANTIZED (INT8 sim) on identical bird images."""
import numpy as np
from hailo_sdk_client import ClientRunner
from hailo_sdk_client.runner.client_runner import InferenceContext

runner = ClientRunner(hw_arch="hailo8")
runner.translate_onnx_model(model="bird_v2.onnx", net_name="bird_species")
X = np.load("calib_birds.npy")
runner.optimize(X.copy())
print("optimized", flush=True)

N = 40
def run(name):
    with runner.infer_context(getattr(InferenceContext, name)) as ctx:
        out = runner.infer(ctx, X[:N].copy(), data_type="np_array", batch_size=1)
    return np.stack([np.asarray(o).reshape(-1).astype(np.float32) for o in out])

nat = run("SDK_NATIVE"); print("native done", nat.shape, flush=True)
q   = run("SDK_QUANTIZED"); print("quant done", q.shape, flush=True)

tn, tq = nat.argmax(1), q.argmax(1)
agree = int((tn == tq).sum())
def cos(a, b): return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
cs = [float(cos(nat[i], q[i])) for i in range(N)]
md = float(np.max(np.abs(nat - q)))
print(f"RESULT top1-agree {agree}/{N}  mean-cos {np.mean(cs):.5f} (min {min(cs):.5f})  max-logit-absdiff {md:.4f}")
# also report confidence margin for the top class on both
print("sample top5 native[0]:", np.argsort(-nat[0])[:5].tolist())
print("sample top5 quant[0]: ", np.argsort(-q[0])[:5].tolist())
