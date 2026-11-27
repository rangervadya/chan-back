"""Local colour-guided alpha estimation for the SAM2 silhouette.

Only a narrow band may change. The hard segmentation remains the selection
used by FLUX; this is a compositing matte, not another object detector.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt

from . import ops


@dataclass
class EdgeMatte:
    alpha: np.ndarray
    # Coordinates of confidently estimated boundary pixels and their interior
    # reference pixels, used to transfer colour without the old-colour fringe.
    y: np.ndarray
    x: np.ndarray
    fy: np.ndarray
    fx: np.ndarray
    weight: np.ndarray
    projected: np.ndarray
    base_alpha: np.ndarray


def refine_edge_alpha(original, mask, feather_px=2.0, negative_points=()):
    src = np.asarray(original, dtype=np.uint8)
    m = ops.to_mask_array(mask)
    width = min(max(0.0, float(feather_px)), 1.25)
    alpha = ops.feather_mask(m, width).astype(np.float32)
    empty = np.empty(0, dtype=np.intp)
    fallback = EdgeMatte(alpha, empty, empty, empty, empty, empty, empty, alpha)
    if width == 0 or not m.any() or m.all():
        return fallback

    # Keep the search local at native image resolution, without shrinking
    # thin features or altering the full object mask.
    radius = min(3.0, max(1.5, float(feather_px)))
    inside = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    outside = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
    fg = m & (inside > radius)
    bg = (~m) & (outside > radius)
    if not fg.any() or not bg.any():
        return fallback
    band = (m & ~fg) | (~m & ~bg)
    y, x = np.nonzero(band)
    fi = distance_transform_edt(~fg, return_distances=False, return_indices=True)
    bi = distance_transform_edt(~bg, return_distances=False, return_indices=True)
    fy, fx = fi[:, y, x]
    by, bx = bi[:, y, x]
    # The local two-colour model is only meaningful when both samples are
    # close, distinct, and the observed pixel lies near their colour segment.
    f = src[fy, fx].astype(np.float32)
    b = src[by, bx].astype(np.float32)
    p = src[y, x].astype(np.float32)
    d = f - b
    den = np.einsum('ij,ij->i', d, d)
    t = np.einsum('ij,ij->i', p - b, d) / np.maximum(den, 1.0)
    a = np.clip(t, 0.0, 1.0)
    residual = np.linalg.norm(p - (b + a[:, None] * d), axis=1)
    close = ((fy-y)**2 + (fx-x)**2 <= (2*radius+2)**2) & ((by-y)**2 + (bx-x)**2 <= (2*radius+2)**2)
    good = close & (den >= 60.0**2) & (residual <= np.maximum(9.0, np.sqrt(den)*0.12)) & (t >= -0.15) & (t <= 1.15)
    # Explicit negative clicks are never expanded over. Preserve their local
    # exclusion neighbourhood even if foreground/background colours match.
    for nx, ny in negative_points or ():
        good &= m[y, x] | ((x-float(nx))**2 + (y-float(ny))**2 > (radius+1)**2)
    # Reject isolated colour matches (e.g. texture noise on an occluding
    # object). Soft confidence avoids switching abruptly between estimators.
    support = np.zeros(m.shape, dtype=np.float32)
    support[y, x] = good.astype(np.float32)
    support = cv2.GaussianBlur(support, (5, 5), .8)
    weight = np.clip((support[y, x] - .40) / .40, 0., 1.) * good
    use = weight > 0
    y, x, fy, fx, a, weight = y[use], x[use], fy[use], fx[use], a[use], weight[use]
    a = np.where(a < .035, 0.0, np.where(a > .965, 1.0, a))
    base = alpha.copy()
    alpha[y, x] = base[y, x] * (1-weight) + a * weight
    return EdgeMatte(alpha, y, x, fy, fx, weight, a, base)


def composite_refined(original, painted, matte):
    """Preserve AI in the core, transfer its local colour delta on mixed edges."""
    src = np.asarray(original, dtype=np.uint8)
    ai = np.asarray(painted, dtype=np.uint8)
    alpha = matte.base_alpha
    out = src.copy()
    solid = alpha >= 1.0
    out[solid] = ai[solid]
    soft = (alpha > 0) & ~solid
    if soft.any():
        a = alpha[soft, None]
        out[soft] = np.rint(ai[soft].astype(np.float32)*a + src[soft].astype(np.float32)*(1-a)).astype(np.uint8)
    y, x = matte.y, matte.x
    if y.size:
        # Original edge already includes background in the correct proportion.
        # Change only its foreground contribution using the nearest reliable
        # interior AI/source pair (avoids mixing the old object colour back).
        delta = ai[matte.fy, matte.fx].astype(np.float32) - src[matte.fy, matte.fx].astype(np.float32)
        val = src[y, x].astype(np.float32) + matte.projected[:, None]*delta
        w = matte.weight[:, None]
        mixed = out[y, x].astype(np.float32)*(1-w) + val*w
        out[y, x] = np.clip(np.rint(mixed), 0, 255).astype(np.uint8)
    return out
