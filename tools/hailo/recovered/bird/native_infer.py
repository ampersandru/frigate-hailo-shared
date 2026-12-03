import numpy as np
try:
    from tflite_runtime.interpreter import Interpreter
    src = "tflite_runtime"
except ModuleNotFoundError:
    from ai_edge_litert.interpreter import Interpreter
    src = "ai_edge_litert"
print("using", src)
imgs = np.load("/tmp/test_imgs.npy")
print("imgs", imgs.shape, imgs.dtype)
it = Interpreter(model_path="/config/model_cache/bird/bird.tflite", num_threads=2)
it.allocate_tensors()
i = it.get_input_details()[0]; o = it.get_output_details()[0]
out = []
for im in imgs:
    it.set_tensor(i["index"], im[None]); it.invoke()
    raw = it.get_tensor(o["index"])[0].astype(np.float32)
    out.append(raw * 0.00390625)  # dequant scale=1/256 -> probabilities
np.save("/tmp/native_out.npy", np.stack(out))
print("OK", np.stack(out).shape)
