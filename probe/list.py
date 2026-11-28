import json, urllib.request
REPOS = ['Phamhapaa1/Model-Piper', 'laonama/viet-pipertts', 'fox3000foxy/piper-voices-collection',
         'CakeByVPBank/piper-pgl-v4-vi_VN-version39_epoch39', 'congchualong/piper-voices',
         'nmh19xx/mhtools-piper-voices', 'hoangquocviet/PIPER_MODELS', 'psilab/piper-tts-finetune']
for r in REPOS:
    try:
        info = json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/{r}?blobs=true'))
    except Exception as e:
        print('ERR', r, e); continue
    print('REPO', r, info.get('sha'), 'license', (info.get('cardData') or {}).get('license'))
    for s in info.get('siblings', []):
        f = s['rfilename']
        if f.endswith('.onnx') or f.endswith('.json') or f.lower().endswith('readme.md'):
            lfs = s.get('lfs') or {}
            print('  ', f, s.get('size'), lfs.get('sha256', ''))
