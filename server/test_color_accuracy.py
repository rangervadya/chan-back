import numpy as np
import cv2
import pytest
from recolor.color_accuracy import calibrate_color, texture_diagnostics


def sample():
    h,w=96,128
    src=np.full((h,w,3), 150,np.uint8)
    ai=src.copy(); m=np.zeros((h,w),bool); m[10:86,10:118]=True
    yy,xx=np.indices((h,w)); variation=(12*np.sin(xx/3)).astype(np.int16)
    colors=np.stack([130+variation,35+variation,30+variation],axis=2).astype(np.uint8)
    ai[m]=colors[m]; ai[25:35,25:35]=[220,220,220]; ai[40:50,40:50]=src[40:50,40:50]
    return src,ai,m


def test_bounded_calibration_and_protection():
    src,ai,m=sample(); out,info=calibrate_color(ai,src,m,(211,47,47),'wood')
    assert info['status']=='applied'
    assert 0 < info['delta_l'] <= 6.5
    assert np.linalg.norm(info['delta_ab']) <= 4.001
    assert np.array_equal(out[~m],ai[~m])
    assert np.array_equal(out[25:35,25:35],ai[25:35,25:35])
    assert np.array_equal(out[40:50,40:50],ai[40:50,40:50])
    a=cv2.cvtColor(ai.astype(np.float32)/255,cv2.COLOR_RGB2LAB)[55:75,20:100,0]
    b=cv2.cvtColor(out.astype(np.float32)/255,cv2.COLOR_RGB2LAB)[55:75,20:100,0]
    assert b.mean()>a.mean()
    assert .85 < b.std()/a.std() < 1.15

@pytest.mark.parametrize('material,target,strength', [('metal',(211,47,47),.65),('glass',(211,47,47),.65),('wood',(220,220,220),.65),('wood',(211,47,47),0),('wood',(40,140,40),.65)])
def test_skip_uncertain(material,target,strength):
    src,ai,m=sample(); out,info=calibrate_color(ai,src,m,target,material,strength)
    assert info['status']!='applied'
    assert np.array_equal(out,ai)


def test_diagnostic_only():
    src,ai,m=sample(); d=texture_diagnostics(ai,src,m)
    assert d['status']=='advisory_only' and d['detail_difference_rms']>0

@pytest.mark.parametrize('mode,expected', [('0','disabled_or_material'),('1','applied'),('error','error_fallback_v6')])
def test_backend_calibration_is_optional_and_fail_open(mode,expected,monkeypatch,tmp_path):
    import json
    from recolor import backends,sam2_segmenter,color_accuracy
    from recolor.base import RecolorRequest,SegmentationResult
    from recolor.diagnostic import DiagnosticCollector
    src,ai,m=sample()
    monkeypatch.setenv('CHAMELION_COLOR_CALIBRATION',mode)
    monkeypatch.setattr(sam2_segmenter,'segment_with_sam2',lambda *a,**kw:SegmentationResult(m,'mock',float(m.mean()),.99))
    monkeypatch.setattr(backends,'_diag',DiagnosticCollector('req-v7',enabled=True,base_dir=str(tmp_path)))
    monkeypatch.setattr(backends,'_crop_for_generation',lambda image,mask:(image,mask,None))
    if mode=='error':
        def broken(*a,**kw): raise ValueError('simulated calibration failure')
        monkeypatch.setattr(color_accuracy,'calibrate_color',broken)
    class Client:
        is_configured=True
        klein_model='mock'
        calls=0
        def recolor_klein(self,*args,**kw):
            self.calls+=1; return ai.copy()
    client=Client()
    req=RecolorRequest(src,60,50,material='wood',target_rgb=(211,47,47),object_name='object')
    result=backends.CloudflareBackend(client).run(req)
    baseline=backends._hybrid_finish(ai,src,m,req.target_rgb,'wood',2.0,request=req)
    assert client.calls==1
    assert np.array_equal(result.image_rgb[~m],src[~m])
    assert np.array_equal(result.image_rgb,baseline)==(mode!='1')
    d=tmp_path/'debug_output'/'req-v7'
    assert (d/'04b_color_calibrated.png').exists()
    assert json.loads((d/'diagnostic.json').read_text())['metrics']['color_calibration_v7']['status']==expected
