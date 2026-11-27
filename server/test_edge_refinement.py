import cv2
import numpy as np
from recolor.edge_refinement import refine_edge_alpha, composite_refined
from recolor import ops


def fixture():
    src = np.full((80, 100, 3), (230, 230, 230), np.uint8)
    src[15:65, 20:80] = (210, 30, 25)
    mask = np.zeros(src.shape[:2], bool)
    mask[15:65, 22:80] = True  # 2-pixel under-segmentation
    ai = src.copy()
    ai[mask] = (40, 50, 200)
    return src, ai, mask


def test_recover_undersegmented_edge_without_repainting_background():
    src, ai, mask = fixture()
    matte = refine_edge_alpha(src, mask, 2)
    out = composite_refined(src, ai, matte)
    assert matte.alpha[40, 20] > .5
    assert int(out[40, 20, 2]) > 100
    assert np.array_equal(out[:, :20], src[:, :20])
    assert np.array_equal(out[20:60, 26:76], ai[20:60, 26:76])
    assert np.array_equal(out[matte.alpha == 0], src[matte.alpha == 0])
    dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    assert np.array_equal(out[dist > 2], src[dist > 2])


def test_oversegmented_background_not_recoloured():
    src, ai, mask = fixture()
    mask[15:65, 18:80] = True
    ai[mask] = (40, 50, 200)
    matte = refine_edge_alpha(src, mask, 2)
    out = composite_refined(src, ai, matte)
    assert matte.alpha[40, 19] < .2
    assert np.max(np.abs(out[40, 19].astype(int) - src[40, 19])) < 35


def test_protected_point_and_low_contrast_fallback():
    src, ai, mask = fixture()
    matte = refine_edge_alpha(src, mask, 2, [(20, 40)])
    assert matte.alpha[40, 20] == 0
    assert np.array_equal(composite_refined(src, ai, matte)[40, 20], src[40, 20])
    uniform = np.full_like(src, 100)
    matte = refine_edge_alpha(uniform, mask, 2)
    assert np.array_equal(matte.alpha, ops.feather_mask(mask, 1.25))


def test_zero_feather_and_empty_mask():
    src, ai, mask = fixture()
    assert np.array_equal(composite_refined(src, ai, refine_edge_alpha(src, mask, 0)), ai)
    assert np.array_equal(composite_refined(src, ai, refine_edge_alpha(src, np.zeros_like(mask), 2)), src)


def test_feather_valid_for_large_widths():
    _, _, mask = fixture()
    for width in (0.1, 1.25, 2, 3, 8):
        a = ops.feather_mask(mask, width)
        assert np.all(a[~mask] == 0)
        assert np.isfinite(a).all()
