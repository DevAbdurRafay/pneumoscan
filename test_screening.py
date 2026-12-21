import unittest

import base64
import cv2
import numpy as np

from api.image_utils import soften_periphery
from api.model_service import attention_overlay, decide, lower_region_warning


class ScreeningTests(unittest.TestCase):
    cfg = {"T_low": 0.11, "T_high": 0.50}

    def test_border_softening_preserves_center(self):
        image = np.full((224, 224, 3), 240, dtype=np.uint8)
        softened = soften_periphery(image)
        np.testing.assert_array_equal(softened[112, 112], image[112, 112])
        self.assertLess(softened[0, 0, 0], image[0, 0, 0])

    def test_disagreement_requires_review(self):
        self.assertEqual(decide(0.08, 0.7, self.cfg)[0], "CONSULT A DOCTOR")
        self.assertEqual(decide(0.8, 0.3, self.cfg)[0], "CONSULT A DOCTOR")

    def test_agreement_preserves_original_class(self):
        self.assertEqual(decide(0.08, 0.09, self.cfg)[0], "NORMAL")
        self.assertEqual(decide(0.8, 0.7, self.cfg)[0], "PNEUMONIA")
        self.assertEqual(decide(0.3, 0.7, self.cfg)[0], "CONSULT A DOCTOR")

    def test_lower_region_warning_is_geometric(self):
        cam = np.zeros((7, 7), dtype=np.float32)
        self.assertFalse(lower_region_warning(None))
        self.assertFalse(lower_region_warning(cam))
        cam[-1, 2:5] = 1
        self.assertTrue(lower_region_warning(cam))
        cam[:] = 0
        cam[2, 2:5] = 1
        self.assertFalse(lower_region_warning(cam))

    def test_class_specific_map(self):
        class Tensor:
            def __init__(self, value):
                self.value = np.asarray(value)

            def numpy(self):
                return self.value

        state = {"cfg": {"IMG": 8}, "cam_weights": (
            np.array([[1., -1.], [0., 0.]]), np.zeros(2), np.array([1., 1.]))}
        conv = Tensor([[[[2., 0.], [0., 2.]], [[1., 0.], [0., 1.]]]])
        features = Tensor([[1., 1.]])
        # Use an active ReLU head with opposite channel contributions.
        state["cam_weights"] = (np.eye(2), np.ones(2), np.array([1., -1.]))
        image = np.full((8, 8, 3), 100, dtype=np.uint8)
        positive = attention_overlay(state, image, conv, features, "PNEUMONIA")
        negative = attention_overlay(state, image, conv, features, "NORMAL")
        self.assertNotEqual(positive, negative)
        for value in (positive, negative):
            raw = base64.b64decode(value.split(",")[1])
            self.assertIsNotNone(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR))


if __name__ == "__main__":
    unittest.main()
