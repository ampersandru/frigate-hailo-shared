#!/usr/bin/env python3
import os, hashlib, numpy as np
from hailo_sdk_client import ClientRunner
runner = ClientRunner(hw_arch="hailo8")
runner.translate_onnx_model(model="bird_v2.onnx", net_name="bird_species")
print("PARSED", flush=True)
X = np.load("calib_birds.npy")                       # (200,224,224,3) uint8 NHWC
calib = X.copy()                                      # DFC input layer is NHWC (224,224,3)
print("calib", calib.shape, calib.dtype, flush=True)
runner.optimize(calib)
print("OPTIMIZED", flush=True)
runner.compile()
print("COMPILED", flush=True)
with open("bird_species.hef","wb") as f: f.write(runner.hef)
print("WROTE bird_species.hef", os.path.getsize("bird_species.hef"),
      "sha256", hashlib.sha256(open('bird_species.hef','rb').read()).hexdigest()[:16])
