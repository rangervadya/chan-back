"""Prompt and routing regressions; no live Cloudflare call."""
import numpy as np
import pytest
from recolor import backends, sam2_segmenter
from recolor.base import RecolorRequest, SegmentationResult


@pytest.mark.parametrize('material,feature', [
    ('wood', 'wood grain'), ('leather', 'pebbled grain'), ('fabric', 'woven threads'),
    ('metal', 'metallic reflections'), ('bronze', 'metallic microtexture'),
    ('plastic', 'molded plastic'), ('ceramic', 'glaze'), ('concrete', 'mineral aggregate'),
    ('glass', 'glass-like finish'), ('no_texture', 'without visible grain'),
])
def test_target_finish_all_prompt_routes(material, feature):
    request = RecolorRequest(np.zeros((10,10,3),np.uint8), 5, 5, material=material,
                             target_rgb=(255,82,82))
    for prompt in [backends.build_recolor_prompt(request, 'curtains', 'red'),
                   backends._surface_recolor_prompt(request),
                   backends._surface_recolor_prompt(request, retry=True)]:
        assert f'TARGET MATERIAL: {material}.' in prompt
        assert feature in prompt
        assert 'The selected surface should look like' in prompt
        assert 'If the original material is different' not in prompt
        assert len(prompt) < 950
        assert '#FF5252' in prompt
        assert 'black stays unchanged' in prompt
        assert 'silhouette' in prompt and 'folds' in prompt
        assert 'preserve the source material' not in prompt.lower()


@pytest.mark.parametrize('material', ['wood','leather'])
@pytest.mark.parametrize('fraction', [.12,.84])
def test_retry_keeps_requested_finish(material,fraction,monkeypatch):
    image=np.full((100,100,3),150,np.uint8)
    mask=np.zeros((100,100),bool); mask[:round(fraction*100)]=True
    seg=SegmentationResult(mask=mask,method='mock-sam2',area_ratio=float(mask.mean()),confidence=.99)
    monkeypatch.setattr(sam2_segmenter,'segment_with_sam2',lambda *a,**kw:seg)
    class Client:
        is_configured=True
        klein_model='mock-klein'
        klein_guidance=3.5
        def __init__(self): self.prompts=[]
        def describe(self,*a): return 'curtains'
        def recolor_klein(self,image,mask,prompt,**kw):
            self.prompts.append(prompt)
            result=image.copy()
            if len(self.prompts)>1: result[mask]=(255,82,82)
            return result
    client=Client()
    request=RecolorRequest(image,50,5,material=material,target_rgb=(255,82,82))
    result=backends.CloudflareBackend(client).run(request)
    assert len(client.prompts)==2
    assert client.prompts[0]!=client.prompts[1]
    assert all(f'TARGET MATERIAL: {material}.' in p for p in client.prompts)
    assert np.array_equal(result.image_rgb[~mask],image[~mask])
    assert np.array_equal(result.image_rgb[5,50],np.array([255,82,82]))
