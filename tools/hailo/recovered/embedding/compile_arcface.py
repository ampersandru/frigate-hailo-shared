#!/usr/bin/env python3
"""Compile Frigate's arcface.onnx -> Hailo-8 HEF with DFC 3.31 (same model as Frigate baseline)."""
import sys, os, glob
import numpy as np

# NOTE: parameterized copy of the build-host script. Paths now come from argv/env, not a fixed
# host directory. On the build host these were:
#   arcface.onnx -> arcface.hef, sha256 a2a00532... (see metadata/provenance.md §5).
SRC=os.environ.get("SRC", "arcface.onnx")
CLEAN=os.environ.get("CLEAN", "arcface_clean.onnx")
CALIB_DIR=os.environ.get("CALIB_DIR", "face_calib")
OUT=os.environ.get("OUT", "arcface.hef")

def prepare_model():
    import onnx
    from onnx import helper, numpy_helper
    m=onnx.load(SRC)
    inp=m.graph.input[0].name
    # bake Frigate's preprocessing (x/127.5)-1 into the graph so DFC consumes uint8[0,255]
    div=numpy_helper.from_array(np.float32(127.5),"norm_div")
    sub=numpy_helper.from_array(np.float32(1.0),"norm_sub")
    divn=helper.make_node("Div",[inp,"norm_div"],["data_div"],name="pre_div")
    subn=helper.make_node("Sub",["data_div","norm_sub"],["data_norm"],name="pre_sub")
    for n in m.graph.node:
        for i,x in enumerate(n.input):
            if x==inp: n.input[i]="data_norm"
    m.graph.node.insert(0,subn); m.graph.node.insert(0,divn)
    m.graph.initializer.extend([div,sub])
    # rename node names (dots/slashes -> underscores) for DFC
    for n in m.graph.node:
        n.name=n.name.replace('.','_').lstrip('/').replace('/','_')
    onnx.checker.check_model(m)
    onnx.save(m, CLEAN)
    print("prepared (normalize+bake) ->", CLEAN)

def calib_array():
    # DFC accepts a stacked np.ndarray (N,H,W,3) uint8 as calibration data (np_array path)
    import cv2
    files=sorted(glob.glob(os.path.join(CALIB_DIR,"*.jpg"))+glob.glob(os.path.join(CALIB_DIR,"*.webp")))[:200]
    arrs=[]
    for f in files:
        img=cv2.imread(f)
        if img is None: continue
        rgb=cv2.cvtColor(cv2.resize(img,(112,112)),cv2.COLOR_BGR2RGB)
        arrs.append(rgb.astype(np.uint8))
    print("calib array:", len(arrs), "images")
    return np.stack(arrs,0)

def main():
    stage=sys.argv[1] if len(sys.argv)>1 else "parse"
    prepare_model()
    from hailo_sdk_client import ClientRunner
    runner=ClientRunner(hw_arch="hailo8")
    runner.translate_onnx_model(model=CLEAN, net_name="arcface")
    print("PARSED. state:", runner.state)
    if stage=="parse":
        return
    if stage in ("optimize","compile"):
        runner.optimize(calib_array())
        print("OPTIMIZED. state:", runner.state)
    if stage=="compile":
        runner.compile()
        print("COMPILED. state:", runner.state)
        with open(OUT,"wb") as f:
            f.write(runner.hef)
        print("WROTE", OUT, os.path.getsize(OUT))

main()
