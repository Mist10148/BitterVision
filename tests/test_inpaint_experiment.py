import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from scripts.inpaint_experiment import (
    composite_prediction,
    load_case,
    prepare_tensors,
    resize_and_pad,
    validate_arrays,
)


class InpaintPreprocessingTest(unittest.TestCase):
    def test_white_mask_pixels_are_replaced_and_black_pixels_are_preserved(self):
        image = torch.tensor([[[[0.1, 0.8]], [[0.2, 0.7]], [[0.3, 0.6]]]], dtype=torch.float32)
        mask = torch.tensor([[[[1.0, 0.0]]]], dtype=torch.float32)
        prediction = torch.full_like(image, 0.25)

        result = composite_prediction(image, mask, prediction)

        torch.testing.assert_close(result[0, :, 0, 0], torch.full((3,), 0.25))
        torch.testing.assert_close(result[0, :, 0, 1], image[0, :, 0, 1])

    def test_asymmetric_non_square_resize_and_symmetric_padding_stay_aligned(self):
        image = np.zeros((11, 17, 3), dtype=np.uint8)
        mask = np.zeros((11, 17), dtype=np.uint8)
        image[3:8, 8:13] = 255
        mask[3:8, 8:13] = 255

        prepared = resize_and_pad(image, mask, 13, cv2, np)

        self.assertEqual((prepared.width, prepared.height), (13, 8))
        self.assertEqual((prepared.padded_width, prepared.padded_height), (16, 8))
        self.assertEqual(prepared.image.shape, (8, 16, 3))
        self.assertEqual(prepared.mask.shape, (8, 16))
        image_y, image_x = np.where(prepared.image[:, :, 0] > 127)
        mask_y, mask_x = np.where(prepared.mask == 255)
        self.assertLessEqual(abs(float(image_x.mean()) - float(mask_x.mean())), 1.0)
        self.assertLessEqual(abs(float(image_y.mean()) - float(mask_y.mean())), 1.0)
        self.assertFalse(prepared.mask[:, 13:].any())

        image_tensor, mask_tensor = prepare_tensors(prepared, torch, torch.device("cpu"))
        self.assertEqual(tuple(image_tensor.shape), (1, 3, 8, 16))
        self.assertEqual(tuple(mask_tensor.shape), (1, 1, 8, 16))
        self.assertEqual(mask_tensor.dtype, torch.float32)
        self.assertEqual(mask_tensor.max().item(), 1.0)
        self.assertEqual(mask_tensor.min().item(), 0.0)

    def test_invalid_shapes_values_and_empty_masks_are_rejected(self):
        image = np.zeros((8, 12, 3), dtype=np.uint8)
        valid_mask = np.zeros((8, 12), dtype=np.uint8)
        valid_mask[2:4, 3:5] = 255

        with self.assertRaisesRegex(ValueError, "do not match"):
            validate_arrays(image, np.zeros((7, 12), dtype=np.uint8))
        invalid_mask = valid_mask.copy()
        invalid_mask[0, 0] = 127
        with self.assertRaisesRegex(ValueError, "binary"):
            validate_arrays(image, invalid_mask)
        with self.assertRaisesRegex(ValueError, "empty"):
            validate_arrays(image, np.zeros_like(valid_mask))
        with self.assertRaisesRegex(ValueError, "three-channel RGB"):
            validate_arrays(np.zeros((8, 12), dtype=np.uint8), valid_mask)

    def test_unreadable_and_mismatched_files_return_actionable_errors(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bad_file = root / "broken.png"
            bad_file.write_bytes(b"not an image")
            mask_path = root / "mask.png"
            Image.fromarray(np.ones((8, 8), dtype=np.uint8) * 255, mode="L").save(mask_path)
            with self.assertRaisesRegex(ValueError, "could not read"):
                load_case("broken", bad_file, mask_path)

            image_path = root / "source.png"
            Image.fromarray(np.zeros((8, 12, 3), dtype=np.uint8), mode="RGB").save(image_path)
            with self.assertRaisesRegex(ValueError, "do not match"):
                load_case("mismatched", image_path, mask_path)


if __name__ == "__main__":
    unittest.main()
