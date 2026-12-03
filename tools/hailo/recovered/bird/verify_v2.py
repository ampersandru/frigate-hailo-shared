#!/usr/bin/env python3
import numpy as np, tensorflow as tf, onnxruntime as ort
ref = tf.lite.Interpreter(model_path="birds_V1.tflite"); ref.allocate_tensors()
i, o = ref.get_input_details()[0]["index"], ref.get_output_details()[0]["index"]
sess = ort.InferenceSession("bird_v2.onnx", providers=["CPUExecutionProvider"])
oname = sess.get_inputs()[0].name
print("ref in", ref.get_input_details()[0]["shape"], "onnx in", oname)
import glob
mx = 0.0
for f in sorted(glob.glob("calib/*.jpg"))[:25]:
    x = tf.io.decode_image(tf.io.read_file(f), channels=3); x = tf.image.resize(x, [224,224])
    x = tf.cast(tf.clip_by_value(x,0,255), tf.uint8).numpy()          # NHWC uint8
    ref.set_tensor(i, x); ref.invoke()
    r = ref.get_tensor(o)[0]
    nchw = np.transpose(x, (2,0,1))[None]                                  # [1,3,224,224] uint8
    q = sess.run(None, {oname: nchw})[0][0]
    mx = max(mx, np.max(np.abs(r-q)))
print("MAXDIFF (baked-norm, NCHW uint8):", mx)
