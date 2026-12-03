"""Hardware-free checks for experimental LPR preparation contracts."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from compile_candidate import load_calibration
from onnx import TensorProto, helper
from prepare import normalize, prepare_model


class TestLprPreparation(unittest.TestCase):
    def test_baked_normalization_preserves_channels_and_collision_names(self):
        graph = helper.make_graph(
            [
                helper.make_node("Identity", ["a/b"], ["a.b"]),
                helper.make_node("Identity", ["a.b"], ["a_b"]),
            ],
            "fixture",
            [helper.make_tensor_value_info("a/b", TensorProto.FLOAT, [1, 3, 48, 192])],
            [helper.make_tensor_value_info("a_b", TensorProto.FLOAT, [1, 3, 48, 192])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 10
        raw = np.empty((1, 3, 48, 192), np.uint8)
        raw[:, 0], raw[:, 1], raw[:, 2] = 0, 127, 255
        for profile in ("orientation", "recognition", "plate", "text"):
            prepared = prepare_model(model, profile)
            onnx.checker.check_model(prepared)
            session = ort.InferenceSession(
                prepared.SerializeToString(), providers=["CPUExecutionProvider"]
            )
            result = session.run(None, {session.get_inputs()[0].name: raw})[0]
            np.testing.assert_allclose(
                result, normalize(raw, profile), rtol=1e-6, atol=1e-6
            )

    def test_calibration_rejects_normalized_and_wrong_layout_tensors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calib.npy"
            for data in (
                np.zeros((2, 48, 320, 3), np.float32),
                np.zeros((2, 3, 48, 320), np.uint8),
                np.zeros((0, 48, 320, 3), np.uint8),
            ):
                np.save(path, data)
                with self.assertRaises(ValueError):
                    load_calibration(path, (48, 320, 3))
            np.save(path, np.zeros((2, 48, 320, 3), np.uint8))
            self.assertEqual(
                load_calibration(path, (48, 320, 3)).shape, (2, 48, 320, 3)
            )


if __name__ == "__main__":
    unittest.main()
