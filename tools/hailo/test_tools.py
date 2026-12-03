"""Hardware-free checks for calibration layout and manifest label provenance."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from add_bird_manifest import read_labels
from compile_model import load_calibration
from make_calibration import make_calibration


class TestModelBuildTools(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"),
        "ONNX conversion dependencies are not installed",
    )
    def test_face_preparation_normalizes_once_and_flattens_node_names(self):
        import onnxruntime as ort
        from onnx import TensorProto, helper
        from prepare_face import prepare_model

        source = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "Identity", ["pixels"], ["embedding"], name="/model.0/id"
                    )
                ],
                "fixture",
                [
                    helper.make_tensor_value_info(
                        "pixels", TensorProto.FLOAT, [1, 3, 112, 112]
                    )
                ],
                [
                    helper.make_tensor_value_info(
                        "embedding", TensorProto.FLOAT, [1, 3, 112, 112]
                    )
                ],
            ),
            opset_imports=[helper.make_opsetid("", 13)],
        )
        source.ir_version = 10
        model = prepare_model(source)
        raw = (
            np.random.default_rng(42)
            .integers(0, 256, (1, 3, 112, 112))
            .astype(np.float32)
        )
        session = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        actual = session.run(None, {"pixels": raw})[0]
        np.testing.assert_allclose(actual, raw / 127.5 - 1, rtol=0, atol=0)
        self.assertTrue(
            all("/" not in n.name and "." not in n.name for n in model.graph.node)
        )
        self.assertEqual(source.graph.node[0].name, "/model.0/id")

    def test_calibration_is_rgb_nhwc_and_does_not_stretch_prepared_faces(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = np.zeros((112, 112, 3), np.uint8)
            image[..., 0] = 255
            cv2.imwrite(str(root / "face.png"), image)
            data = make_calibration(root, 112, 2, True)
            self.assertEqual(data.shape, (1, 112, 112, 3))
            np.testing.assert_array_equal(data[0, 0, 0], [0, 0, 255])
            with self.assertRaises(ValueError):
                make_calibration(root, 224, 2, True)

    def test_compiler_rejects_nchw_and_normalized_float_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calib.npy"
            for data in (
                np.zeros((2, 3, 224, 224), np.uint8),
                np.zeros((2, 224, 224, 3), np.float32),
            ):
                np.save(path, data)
                with self.assertRaises(ValueError):
                    load_calibration(path, 224)

    def test_labels_preserve_source_order_and_reject_missing_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.txt"
            path.write_text(
                "Turdus migratorius (American Robin)\nCyanocitta cristata (Blue Jay)\nbackground\n"
            )
            self.assertEqual(
                read_labels(path, 3), ["American Robin", "Blue Jay", "background"]
            )
            with self.assertRaises(ValueError):
                read_labels(path, 965)
            path.write_text("bird\n\nbackground\n")
            with self.assertRaises(ValueError):
                read_labels(path, 3)


if __name__ == "__main__":
    unittest.main()
