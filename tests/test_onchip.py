import unittest
from robofidelity.onchip import dense_elliptic


class OnChip(unittest.TestCase):
    def test_pinned_go2(self):
        r = dense_elliptic(18, 160, 2)
        self.assertEqual((r.padded, r.jacobian_rows, r.value_rows, r.capacity_limit), (20, 40, 92, 368))

    def test_mask_and_capacity_separate(self):
        for mask in range(8):
            self.assertEqual(bool(dense_elliptic(18, 368, mask).blockers), bool(mask & 4))
            self.assertEqual(len(dense_elliptic(18, 369, mask).blockers), 1 + int(bool(mask & 4)))

    def test_reject_unsupported(self):
        for args in [(33, 160, 2), (18, 0, 2), (18, 160, 8), (True, 160, 2)]:
            with self.assertRaises(ValueError):
                dense_elliptic(*args)
