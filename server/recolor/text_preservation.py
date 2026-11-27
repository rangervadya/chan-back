"""V8: conservative restoration of detected printed glyphs, not whole text boxes.
OCR is used solely to locate text; no recognized text is returned or logged.
"""
from __future__ import annotations
import csv
import io
import os
import shutil
import subprocess
import time
import cv2
import numpy as np



def detect_words(source, mask):
    """Bounded local text localization with support for single letters,
    digits, short logos and rotated text. Missing OCR is fail-open.
    """
    if not shutil.which("tesseract"):
        return [], "detector_unavailable"

    ys, xs = np.where(mask)
    if not len(xs):
        return [], "empty_mask"

    h, w = mask.shape

    x0 = max(0, int(xs.min()) - 8)
    x1 = min(w, int(xs.max()) + 9)
    y0 = max(0, int(ys.min()) - 8)
    y1 = min(h, int(ys.max()) + 9)

    crop = source[y0:y1, x0:x1].copy()

    # Hide unrelated text outside the selected SAM2 mask.
    crop[~mask[y0:y1, x0:x1]] = 127

    # Upscale small text, but keep processing bounded.
    scale = min(3.0, 1800.0 / max(crop.shape[:2]))

    scaled = cv2.resize(
        crop,
        None,
        fx=scale,
        fy=scale,
        interpolation=(
            cv2.INTER_CUBIC if scale > 1
            else cv2.INTER_AREA
        ),
    )

    sh, sw = scaled.shape[:2]

    boxes = []
    successful = False
    deadline = time.monotonic() + 4.0

    # Try normal orientation first.
    # Rotated layouts are used only if no text was detected.
    for rotation, psm in (
        (0, 11),
        (0, 6),
        (90, 11),
        (270, 11),
    ):
        remaining = deadline - time.monotonic()

        if remaining < 0.4 or boxes:
            break

        if rotation == 0:
            view = scaled
        elif rotation == 90:
            view = cv2.rotate(
                scaled,
                cv2.ROTATE_90_CLOCKWISE,
            )
        else:
            view = cv2.rotate(
                scaled,
                cv2.ROTATE_90_COUNTERCLOCKWISE,
            )

        ok, png = cv2.imencode(
            ".png",
            cv2.cvtColor(view, cv2.COLOR_RGB2BGR),
        )

        if not ok:
            continue

        try:
            result = subprocess.run(
                [
                    "tesseract",
                    "stdin",
                    "stdout",
                    "-l",
                    os.getenv(
                        "CHAMELION_TEXT_LANG",
                        "eng+rus",
                    ),
                    "--psm",
                    str(psm),
                    "tsv",
                ],
                input=png.tobytes(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=remaining,
                check=True,
                env={
                    **os.environ,
                    "OMP_THREAD_LIMIT": "1",
                },
            )

        except (
            OSError,
            subprocess.SubprocessError,
        ):
            break

        successful = True

        reader = csv.DictReader(
            io.StringIO(
                result.stdout.decode(
                    "utf-8",
                    errors="replace",
                )
            ),
            delimiter="\t",
        )

        for row in reader:
            try:
                word = row["text"].strip()
                confidence = float(row["conf"])

                # Count actual letters and digits,
                # ignoring punctuation and whitespace.
                alnum_count = sum(
                    char.isalnum()
                    for char in word
                )

                if alnum_count == 0:
                    continue

                # Confidence thresholds:
                # Single characters need especially
                # reliable recognition to avoid false positives.
                if alnum_count == 1:
                    min_confidence = 92.0
                elif alnum_count == 2:
                    min_confidence = 90.0
                else:
                    min_confidence = 75.0

                if (
                    not np.isfinite(confidence)
                    or confidence < min_confidence
                ):
                    continue

                x, y, bw, bh = [
                    int(row[key])
                    for key in (
                        "left",
                        "top",
                        "width",
                        "height",
                    )
                ]

                if bw <= 0 or bh <= 0:
                    continue

                # Transform OCR coordinates back
                # to the original orientation.
                if rotation == 90:
                    x, y, bw, bh = (
                        y,
                        sh - x - bw,
                        bh,
                        bw,
                    )

                elif rotation == 270:
                    x, y, bw, bh = (
                        sw - y - bh,
                        x,
                        bh,
                        bw,
                    )

                # Convert coordinates from scaled crop
                # back to the original photograph.
                a = max(
                    0,
                    x0 + int(np.floor(x / scale)),
                )

                b = max(
                    0,
                    y0 + int(np.floor(y / scale)),
                )

                c = min(
                    w,
                    x0 + int(np.ceil((x + bw) / scale)),
                )

                d = min(
                    h,
                    y0 + int(np.ceil((y + bh) / scale)),
                )

                box_w = c - a
                box_h = d - b

                # Reject implausibly small or large boxes.
                if (
                    box_w >= 3
                    and box_h >= 3
                    and 5 <= min(box_w, box_h) <= 100
                    and max(box_w, box_h) <= 450
                ):
                    boxes.append((a, b, c, d))

                    if len(boxes) >= 80:
                        break

            except (
                ValueError,
                KeyError,
                AttributeError,
                TypeError,
            ):
                continue

        if len(boxes) >= 80:
            break

    return (
        boxes[:80],
        "ok" if successful else "detector_failed",
    )

def _strokes(rgb, height, polarity=None):
    gray=cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # A local envelope estimates the unprinted surface, preserving thin strokes.
    k=int(np.clip(round(height*.6),5,31)) | 1
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
    light=gray-cv2.morphologyEx(gray,cv2.MORPH_OPEN,kernel)
    dark=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,kernel)-gray
    if polarity is None:
        # Prefer the polarity with coherent stronger strokes.
        polarity=1 if np.percentile(light,88)>np.percentile(dark,88) else -1
    residual=light if polarity==1 else dark
    peak=float(np.percentile(residual,94))
    threshold=max(16.,peak*.35)
    binary=(residual>=threshold).astype(np.uint8)
    n, labels, stats, _=cv2.connectedComponentsWithStats(binary,8)
    clean=np.zeros_like(binary)
    for i in range(1,n):
        x,y,w,h,area=stats[i]
        if area>=2 and min(h,w)<=height*1.25+2 and max(h,w)<=max(3,height*5) and area<=binary.size*.35:
            clean[labels==i]=1
    alpha=np.clip(residual/max(peak,25.),0,1)*clean
    return alpha.astype(np.float32), polarity, peak


def restore_text(painted, original, mask, boxes=None):
    ai=np.asarray(painted,dtype=np.uint8); src=np.asarray(original,dtype=np.uint8)
    m=np.asarray(mask,dtype=bool)
    if ai.shape!=src.shape or m.shape!=src.shape[:2]:
        raise ValueError('invalid text restoration shapes')
    out=ai.copy(); protection=np.zeros(m.shape,np.uint8)
    info={'status':'no_confident_text','detected_boxes':0,'restored_boxes':0,'changed_pixels':0}
    if not m.any(): return out, protection, info
    if boxes is None:
        boxes,status=detect_words(src,m)
        if status!='ok':
            info['status']=status; return out,protection,info
    info['detected_boxes']=len(boxes)
    core=cv2.erode(m.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    for x,y,x2,y2 in boxes:
        if not (0<=x<x2<=m.shape[1] and 0<=y<y2<=m.shape[0]): continue
        height=min(y2-y,x2-x); width=max(y2-y,x2-x)
        if height<5 or width<3 or not core[y:y2,x:x2].all(): continue
        pad=max(3,min(10,height//4))
        l,t,r,b=max(0,x-pad),max(0,y-pad),min(m.shape[1],x2+pad),min(m.shape[0],y2+pad)
        a=src[t:b,l:r]; g=ai[t:b,l:r]
        allowed=np.zeros(a.shape[:2],bool); allowed[y-t:y2-t,x-l:x2-l]=True
        alpha,pol,peak=_strokes(a,height)
        # Reject long structural edges passing through the OCR box (key gaps,
        # seams, borders). True glyphs may touch the tight box but should not
        # continue far into the surrounding padding.
        n, labels, stats, _ = cv2.connectedComponentsWithStats((alpha>.30).astype(np.uint8),8)
        for j in range(1,n):
            part=labels==j; inside=int((part&allowed).sum())
            if inside and inside < .55*int(stats[j,cv2.CC_STAT_AREA]):
                alpha[part]=0
        alpha*=allowed & core[t:b,l:r]
        strokes=alpha>.30
        ratio=strokes.sum()/max(1,width*height)
        if peak<25 or not .035<=ratio<=.50: continue
        # Don't process an OCR box if the source has no discernible ink or the
        # generated photo already has the same glyphs with near-identical ink.
        strong=alpha>=.75
        if strong.sum()<3: continue
        err=np.mean(np.abs(g[strong].astype(np.float32)-a[strong].astype(np.float32)))
        disagreement=np.mean(np.max(np.abs(g[strong].astype(np.float32)-a[strong].astype(np.float32)),axis=1)>24)
        if err<9 and disagreement<.04: continue
        # Remove only nearby generated strokes to avoid double lettering.
        # No whole rectangles, no restoration of the old material around text.
        ga,_,gp=_strokes(g,height,pol)
        near=cv2.dilate(strokes.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
        possible=(ga>.30)&allowed
        if gp>=25 and possible.sum()>0 and (possible & ~near).sum()>max(8,.65*possible.sum()):
            continue
        erase=((possible&near)|strokes)&allowed&core[t:b,l:r]
        if erase.sum()>(.68 if peak>=70 else .57)*width*height: continue
        # Inpaint only glyph pixels to remove ghost strokes, then reconstruct
        # original ink with soft alpha on the generated local surface.
        clean=cv2.inpaint(g,erase.astype(np.uint8),2,cv2.INPAINT_TELEA)
        ink=np.median(a[strong],axis=0).astype(np.float32)
        # Preserve glyph contrast on the new material. Do not paste original
        # photographic lighting onto a darker/brighter generated substrate.
        surrounding=allowed & ~erase
        if surrounding.sum()<8: continue
        bg=np.median(clean[surrounding],axis=0).astype(np.float32)
        lum=np.array([.299,.587,.114],np.float32)
        ink_l=float(ink@lum); bg_l=float(bg@lum)
        if pol<0 and ink_l>bg_l-35:
            ink*=max(0.,bg_l-35)/max(ink_l,1.)
        elif pol>0 and ink_l<bg_l+35:
            ink+=(255.-ink)*min(1.,max(0.,bg_l+35-ink_l)/max(255.-ink_l,1.))
        rebuilt=np.rint(clean.astype(np.float32)*(1-alpha[...,None])+ink*alpha[...,None]).clip(0,255).astype(np.uint8)
        use=erase | (alpha>0)
        out[t:b,l:r][use]=rebuilt[use]
        protection[t:b,l:r][use]=255
        info['restored_boxes']+=1
    info['changed_pixels']=int(np.any(out!=ai,axis=2).sum())
    if info['changed_pixels']: info['status']='applied'
    return out,protection,info
