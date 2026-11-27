import json
import numpy as np
import pytest
from recolor import backends, sam2_segmenter
from recolor.base import RecolorRequest, SegmentationResult
from recolor.cloudflare_ai import CloudflareAIError, _parse_error
from recolor.diagnostic import DiagnosticCollector

@pytest.mark.parametrize('fraction', [.08, .48, .84])
@pytest.mark.parametrize('label', ['object','wooden door'])
def test_mask_priority_and_metadata(fraction,label,tmp_path,monkeypatch):
    img=np.full((100,100,3),150,np.uint8)
    mask=np.zeros((100,100),bool); mask[:round(fraction*100)]=True
    monkeypatch.setattr(sam2_segmenter,'segment_with_sam2',lambda *a,**kw:SegmentationResult(mask,'mock',fraction,.99))
    diag=DiagnosticCollector('req-test',enabled=True,base_dir=str(tmp_path))
    monkeypatch.setattr(backends,'_diag',diag)
    class Client:
        is_configured=True
        klein_model='mock'
        def describe(self,*args): raise AssertionError('Vision called')
        def recolor_klein(self,image,mask,prompt,**kw):
            self.prompt=prompt
            result=image.copy(); result[mask]=(211,47,47); return result
    client=Client()
    request=RecolorRequest(img,50,3,material='leather',target_rgb=(211,47,47),object_name=label)
    result=backends.CloudflareBackend(client).run(request)
    assert ('wooden door' in client.prompt) == (label!='object')
    assert 'pebbled grain' in client.prompt
    assert 'keys' in client.prompt
    assert np.array_equal(result.image_rgb[~mask],img[~mask])
    meta=json.loads((tmp_path/'debug_output'/'req-test'/'diagnostic.json').read_text())['metrics']
    assert meta['prompt_attempt_1']==client.prompt
    assert meta['target_rgb']==[211,47,47]


def test_provider_refusal_terminal(tmp_path,monkeypatch):
    img=np.full((100,100,3),150,np.uint8); mask=np.zeros((100,100),bool); mask[:40]=True
    monkeypatch.setattr(sam2_segmenter,'segment_with_sam2',lambda *a,**kw:SegmentationResult(mask,'mock',.4,.99))
    monkeypatch.setattr(backends,'_diag',DiagnosticCollector('req-flag',enabled=True,base_dir=str(tmp_path)))
    orig_cfg=backends._cfg
    monkeypatch.setattr(backends,'_cfg',lambda k,d: True if k=='CLOUDFLARE_ALLOW_LOCAL_FALLBACK' else orig_cfg(k,d))
    class Client:
        is_configured=True
        klein_model='mock'
        calls=0
        def recolor_klein(self,*args,**kw):
            self.calls+=1; raise CloudflareAIError('[error 3030] Your output has been flagged', status=400)
    client=Client()
    with pytest.raises(CloudflareAIError,match='3030'):
        backends.CloudflareBackend(client).run(RecolorRequest(img,50,10,material='metal',target_rgb=(224,224,224)))
    assert client.calls==1
    meta=json.loads((tmp_path/'debug_output'/'req-flag'/'diagnostic.json').read_text())['metrics']
    assert '3030' in meta['generation_error']
    assert 'prompt_attempt_2' not in meta
    class Response:
        status_code=200
        text=''
        def json(self): return {'errors':[{'code':3030,'message':'flagged'}]}
    assert _parse_error(Response())[1] is False


def test_rgb_and_color_name_agree():
    r=RecolorRequest(np.zeros((5,5,3),np.uint8),1,1,material='leather',target_rgb=(255,82,82))
    prompt=backends._surface_recolor_prompt(r)
    assert '#FF5252' in prompt
    assert 'Apply black (' not in prompt
