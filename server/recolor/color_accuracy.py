"""Conservative finish calibration. Never synthesize a material or repaint misses."""
from __future__ import annotations
import cv2
import numpy as np

# Specular metals, glass and bronze intentionally excluded: a single target
# colour is not a reliable model for their reflectance.
CALIBRATED_MATERIALS = frozenset({'wood', 'leather', 'fabric', 'plastic', 'ceramic', 'concrete', 'no_texture'})


def calibrate_color(painted, original, mask, target_rgb, material, strength=0.65):
    ai = np.asarray(painted, dtype=np.uint8)
    src = np.asarray(original, dtype=np.uint8)
    m = np.asarray(mask, dtype=bool)
    info = {'status': 'disabled_or_material', 'eligible_fraction': 0.0, 'changed_pixels': 0}
    if material not in CALIBRATED_MATERIALS or strength <= 0 or not m.any():
        return ai, info
    # Float OpenCV Lab: L in [0,100], a/b signed. Estimate a single offset
    # from a coherent population of already recoloured, target-hued pixels.
    target = cv2.cvtColor(np.asarray([[target_rgb]], np.float32)/255, cv2.COLOR_RGB2LAB)[0, 0]
    tc = float(np.linalg.norm(target[1:]))
    if tc < 20:
        info['status'] = 'neutral_target'; return ai, info
    lab = cv2.cvtColor(ai.astype(np.float32)/255, cv2.COLOR_RGB2LAB)
    L = lab[..., 0]; ab = lab[..., 1:]; chroma = np.linalg.norm(ab, axis=2)
    similarity = np.sum(ab * target[1:], axis=2) / np.maximum(chroma * tc, 1e-6)
    edit = np.linalg.norm(ai.astype(np.float32)-src.astype(np.float32), axis=2)
    eligible = m & (chroma >= 15) & (similarity >= .85) & (edit >= 18) & (L >= 15) & (L <= 90)
    fraction = float(eligible.sum()/m.sum()); info['eligible_fraction'] = round(fraction, 5)
    if fraction < .55 or eligible.sum() < 64:
        info['status'] = 'insufficient_coherent_color'; return ai, info
    median = np.median(lab[eligible], axis=0)
    s = float(np.clip(strength, 0, 1))
    # Only brighten dark generations; no forced median-to-HEX, no spatial
    # smoothing of RGB/Lab and no replacement of the original texture.
    dl = float(np.clip((target[0]-median[0]-4)*.45, 0, 10)*s)
    dab = (target[1:]-median[1:])*.18*s
    dab *= min(1., 4./max(float(np.linalg.norm(dab)), 1e-6))
    if dl < .5 and np.linalg.norm(dab) < .5:
        info['status'] = 'already_close'; return ai, info
    # Smooth confidence in chroma, shadows, highlights and source change.
    # Neutral hardware/lettering and unchanged pixels remain bit-exact.
    weight = np.clip((chroma-15)/12,0,1)*np.clip((similarity-.85)/.12,0,1)
    weight *= np.clip((edit-18)/24,0,1)*np.clip((L-15)/12,0,1)*np.clip((90-L)/12,0,1)
    weight *= eligible
    use = weight > 0
    if not use.any():
        info['status'] = 'no_weight'; return ai, info
    corrected = lab.copy()
    corrected[...,0] = np.clip(L+weight*dl,0,100)
    corrected[...,1:] = ab + weight[...,None]*dab
    rgb = np.rint(np.clip(cv2.cvtColor(corrected, cv2.COLOR_LAB2RGB),0,1)*255).astype(np.uint8)
    out = ai.copy(); out[use] = rgb[use]
    info.update(status='applied', delta_l=round(dl,3), delta_ab=[round(float(x),3) for x in dab],
                changed_pixels=int(np.any(out != ai,axis=2).sum()), median_lab_before=[round(float(x),3) for x in median])
    return out, info


def texture_diagnostics(painted, original, mask):
    """An advisory high-frequency change signal, not a material classifier."""
    m = np.asarray(mask, dtype=np.uint8)
    core = cv2.erode(m, np.ones((7,7),np.uint8)).astype(bool)
    if core.sum() < 64:
        return {'status':'insufficient_core'}
    def detail(img):
        gray = cv2.cvtColor(np.asarray(img,dtype=np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32)
        return gray-cv2.GaussianBlur(gray,(0,0),1.5)
    a,b = detail(original)[core],detail(painted)[core]
    return {'status':'advisory_only', 'source_detail_rms':round(float(np.sqrt(np.mean(a*a))),3),
            'generated_detail_rms':round(float(np.sqrt(np.mean(b*b))),3),
            'detail_difference_rms':round(float(np.sqrt(np.mean((a-b)**2))),3)}
