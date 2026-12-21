"""Thử giọng CSA v3 (CakeByVPBank) bằng sherpa-onnx 2.0.4 + lexicon-vi + vietnamese_tn,
cho máy nhận dạng tiếng Việt nghe lại, in tỉ lệ từ sai (có dấu / bỏ dấu) cho từng người đọc."""
import json, re, sys, tarfile, unicodedata, urllib.request
from pathlib import Path
import onnx, sherpa_onnx, soundfile as sf

W = Path('work'); W.mkdir(exist_ok=True)
SHA = '8ea50134bea762f6a1faac671e1a33c41871289c'
HF = f'https://huggingface.co/CakeByVPBank/piper-pgl-v4-vi_VN-version39_epoch39/resolve/{SHA}'
REL = 'https://github.com/k2-fsa/sherpa-onnx/releases/download'

def get(url, dest):
    if not Path(dest).exists():
        print('Tải', url, flush=True); urllib.request.urlretrieve(url, dest)

get(f'{HF}/vi_VN-csa-voice-piper-v3-medium.onnx', W/'raw.onnx')
get(f'{HF}/vi_VN-csa-voice-piper-v3-medium.onnx.json', W/'cfg.json')
cfg = json.load(open(W/'cfg.json'))
m = onnx.load(W/'raw.onnx')
del m.metadata_props[:]
for k, v in {'model_type': 'vits', 'comment': 'piper', 'language': 'Vietnamese', 'voice': 'vi',
             'has_espeak': '1', 'n_speakers': str(cfg['num_speakers']),
             'sample_rate': str(cfg['audio']['sample_rate'])}.items():
    p = m.metadata_props.add(); p.key, p.value = k, v
onnx.save(m, W/'csa.onnx')
with open(W/'tokens.txt', 'w') as f:
    for s, ids in cfg['phoneme_id_map'].items():
        if len(s) == 1: f.write(f'{s} {ids[0]}\n')
get(f'{REL}/tts-models/lexicon-vi.txt', W/'lexicon-vi.txt')
get(f'{REL}/tts-models/vietnamese-tn.tar.bz2', W/'tn.tar.bz2')
tarfile.open(W/'tn.tar.bz2').extractall(W, filter='data')
get(f'{REL}/asr-models/sherpa-onnx-zipformer-vi-int8-2025-04-20.tar.bz2', W/'asr.tar.bz2')
tarfile.open(W/'asr.tar.bz2').extractall(W, filter='data')
A = W/'sherpa-onnx-zipformer-vi-int8-2025-04-20'
asr = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=str(A/'encoder-epoch-12-avg-8.int8.onnx'), decoder=str(A/'decoder-epoch-12-avg-8.onnx'), joiner=str(A/'joiner-epoch-12-avg-8.int8.onnx'), tokens=str(A/'tokens.txt'), num_threads=4)
tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=str(W/'csa.onnx'), tokens=str(W/'tokens.txt'), lexicon=str(W/'lexicon-vi.txt')), num_threads=4), rule_fsts=str(W/'vietnamese-tn/vietnamese_tn.fst')))
norm = lambda s: re.sub(r'[^\w\s]', '', s.lower()).split()
strip = lambda w: ''.join(c for c in unicodedata.normalize('NFD', w) if unicodedata.category(c) != 'Mn').replace('đ', 'd')
def ed(a, b):
    d = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j]+1, d[j-1]+1, p+(x != y))
    return d[-1]
refs = [l.strip() for l in open('probe/sents.txt')]
skip = {3, 4, 6, 9}
for sid, speed in [(0, 1.0), (1, 1/1.2), (2, 1/1.2), (3, 1/1.2), (4, 1.0)]:
    E = Es = N = 0; dur = 0
    for i, ref in enumerate(refs):
        a = tts.generate(ref, sid=sid, speed=speed)
        dur += len(a.samples)/a.sample_rate
        if i in skip: continue
        st = asr.create_stream(); st.accept_waveform(a.sample_rate, a.samples); asr.decode_stream(st)
        h = norm(st.result.text); r = norm(ref)
        E += ed(r, h); Es += ed([strip(w) for w in r], [strip(w) for w in h]); N += len(r)
        if i in (0, 2): print(f'  sid{sid} câu {i}: {st.result.text}')
    print(f'sid {sid}: lỗi có dấu {100*E/N:.1f}% / bỏ dấu {100*Es/N:.1f}%, tổng {dur:.1f}s', flush=True)
