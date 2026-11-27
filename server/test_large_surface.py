"""Regression tests for large masks and adaptive Klein retries, without a live model."""
import numpy as np
import pytest
from recolor import sam2_segmenter, backends
from recolor.base import RecolorRequest, SegmentationResult
from recolor.cloudflare_ai import CloudflareAIError

@pytest.mark.parametrize('fraction,score,allowed', [(0.836,.997,True),(.96,.98,True),(.836,.70,False),(1.,.997,False)])
def test_large_mask(fraction,score,allowed,monkeypatch):
    class Predictor:
        def set_image(self,image): pass
        def predict(self, **kwargs):
            mask=np.zeros((100,100),bool)
            mask[:round(fraction*100)]=True
            return np.stack([mask]*3), np.array([score]*3), None
    monkeypatch.setattr(sam2_segmenter,'_get_predictor',lambda *a: Predictor())
    image=np.full((100,100,3),150,np.uint8)
    if allowed:
        result=sam2_segmenter.segment_with_sam2(image,50,40)
        assert result.area_ratio > .78
    else:
        with pytest.raises(sam2_segmenter.Sam2UnavailableError,match='implausible'):
            sam2_segmenter.segment_with_sam2(image,50,40)

@pytest.mark.parametrize('fraction,fail_first',[(.84,False),(.12,False),(.12,True),(.84,True)])
def test_surface_route(fraction,fail_first,monkeypatch):
    image=np.full((100,100,3),150,np.uint8)
    mask=np.zeros((100,100),bool); mask[:round(fraction*100)]=True
    seg=SegmentationResult(mask=mask,method='mock-sam2',area_ratio=float(mask.mean()),confidence=.99)
    monkeypatch.setattr(sam2_segmenter,'segment_with_sam2',lambda *a,**kw:seg)
    class Client:
        is_configured=True
        klein_model='mock-klein'
        klein_guidance=3.5
        def __init__(self): self.prompts=[]; self.describes=0
        def describe(self,*a): self.describes+=1; return 'outlet'
        def recolor_klein(self,image,mask,prompt,**kw):
            self.prompts.append(prompt)
            result=image.copy()
            if not (fail_first and len(self.prompts)==1): result[mask]=(46,125,50)
            return result
    client=Client()
    request=RecolorRequest(image_rgb=image,point_x=50,point_y=5,material='plastic',color_r=46,color_g=125,color_b=50,color_hex=0x2E7D32,object_name='object')
    result=backends.CloudflareBackend(client).run(request)
    assert client.describes == int(fraction<.35)
    assert ('outlet' in client.prompts[0]) == (fraction<.35)
    assert len(client.prompts)==1+int(fail_first)
    if fail_first:
        assert client.prompts[0]!=client.prompts[1]
        assert 'outlet' not in client.prompts[1]
    assert np.array_equal(result.image_rgb[~mask], image[~mask])
    assert np.array_equal(result.image_rgb[5,50], np.array([46,125,50]))
