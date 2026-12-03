#!/usr/bin/env python3
import numpy as np, onnxruntime as ort
s1 = ort.InferenceSession("bird_clean.onnx", providers=["CPUExecutionProvider"]); n1=s1.get_inputs()[0].name
s2 = ort.InferenceSession("bird_v2.onnx",  providers=["CPUExecutionProvider"]); n2=s2.get_inputs()[0].name
X = np.load("calib_birds.npy")  # (200,224,224,3) uint8 NHWC
mx=0.0; agree=0
for x in X[:40]:
    a=s1.run(None,{n1: x[None]})[0][0]
    b=s2.run(None,{n2: np.transpose(x,(2,0,1))[None]})[0][0]
    mx=max(mx,float(np.max(np.abs(a-b)))); agree+= a.argmax()==b.argmax()
print(f"MAXDIFF clean-vs-v2: {mx:.6f}  top1-agree {agree}/40")
