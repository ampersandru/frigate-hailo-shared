# Adapted from hailort-service-app (MIT), copyright 2026 its authors.
# See docs/hailo-ppocr-notices.md for the complete notice.
"""Builds a reduced 38-class ppocr_plate.onnx, the model both LPR backends run, from the Hailo Model Zoo's
PP-OCRv6-small rec export (any machine; python -I build_onnx.py ZIP OUT).

ZIP: https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/OCR/PaddleOCR/v6/2026-07-22/PP-OCRv6_small_rec_48x320_sim.zip
(sha256 below; PaddleOCR's weights, Apache-2.0). Two changes, nothing else:
  1. The classifier head (linear_8.w_0 / linear_8.b_0, 18,385 classes) keeps 38: the two blanks (0, 1) and the
     classes of 0-9 then A-Z, looked up in the zip's own dictionary.
  2. The final Softmax is removed: the output is the head's logits (the node the HEF ends at, Add.204), so both
     backends hand hailo_bridge/lpr.read the same thing.
Deterministic: the same zip gives the same bytes (checked by sha256 in SHA256SUMS)."""

import hashlib
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ZIP_SHA = "d806abd8744197894c0d4b82458d9fce3f52c53d44a8f5834f9cf0debc75288a"
ONNX_NAME, ONNX_SHA = (
    "PP-OCRv6_small_rec_48x320_sim.onnx",
    "ca2e2f97e0200721908cd0c91f2f96fe7d8261db56d69e5eb3376b99e3a60a5d",
)
DICT_NAME, DICT_SHA = (
    "ppocrv6_char_dict.npz",
    "d431dfb729bf12c82a6599f6feded4498795c0ca885a29884e41b45eadbdff63",
)
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
W, B, LOGITS_NODE = "linear_8.w_0", "linear_8.b_0", "Add.204"


def member(z, name, sha):
    data = z.read(name)
    if hashlib.sha256(data).hexdigest() != sha:
        sys.exit(f"{name} is not the pinned file")
    return data


def main(zip_path, out):
    raw = Path(zip_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ZIP_SHA:
        sys.exit("the zip is not the pinned Model Zoo file")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        m = onnx.load_from_string(member(z, ONNX_NAME, ONNX_SHA))
        d = np.load(io.BytesIO(member(z, DICT_NAME, DICT_SHA)), allow_pickle=False)[
            "dictionary"
        ].tolist()
    keep = [0, 1] + [
        d.index(c) + 2 for c in ALPHABET
    ]  # class i + 2 is dictionary entry i
    done = set()
    for t in m.graph.initializer:
        if t.name in (W, B):
            a = numpy_helper.to_array(t)
            t.CopyFrom(
                numpy_helper.from_array(a[:, keep] if t.name == W else a[keep], t.name)
            )
            done.add(t.name)
    assert done == {W, B}, done
    (add,) = [n for n in m.graph.node if n.name == LOGITS_NODE]
    mm = [n for n in m.graph.node if n.output[0] == add.input[0]]
    assert len(mm) == 1 and add.input[1] == B, "Add.204 is not MatMul + linear_8.b_0"
    (soft,) = [
        n
        for n in m.graph.node
        if n.op_type == "Softmax" and n.input[0] == add.output[0]
    ]
    assert soft.output[0] == m.graph.output[0].name and len(m.graph.output) == 1
    m.graph.node.remove(soft)
    head = {
        i
        for n in m.graph.node
        if n.output[0] == add.input[0] or n is add
        for i in n.output
    }
    stale = [
        v for v in m.graph.value_info if v.name in head
    ]  # recorded shapes of the cut head: 18,385 wide
    for v in stale:
        m.graph.value_info.remove(v)
    o = m.graph.output[0]
    o.name = add.output[0]
    o.type.tensor_type.shape.dim[2].dim_value = len(keep)
    onnx.checker.check_model(m, full_check=True)
    data = m.SerializeToString()
    Path(out).write_bytes(data)
    print(out, "classes", len(keep), "sha256", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main(*sys.argv[1:3])
