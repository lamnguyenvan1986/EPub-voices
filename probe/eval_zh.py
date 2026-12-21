"""Thử giọng zh_CN-chaowen (phoneme pinyin) bằng sherpa-onnx 2.0.4 với lexicon pinyin, so với
huayan (lexicon espeak của app). Paraformer nghe lại, in tỉ lệ chữ sai."""
import json, re, tarfile, urllib.request, subprocess, sys
from pathlib import Path
import onnx, sherpa_onnx

W = Path('work'); W.mkdir(exist_ok=True)
HF = 'https://huggingface.co/rhasspy/piper-voices/resolve/496a42ec36e99a5b544de784a102fbbb35b9967d/zh/zh_CN'
REL = 'https://github.com/k2-fsa/sherpa-onnx/releases/download'
SENTS = ['我今天去银行取钱，然后走路回家。', '这本书很长，我还没有读完。',
         '他是一个很有名的医生，大家都很尊敬他。', '春天来了，公园里的花都开了。',
         '请你把门关上，外面太吵了。', '我们明天早上八点在学校门口见面。']

def get(url, dest):
    if not Path(dest).exists():
        print('Tải', url, flush=True); urllib.request.urlretrieve(url, dest)

subprocess.run([sys.executable, 'probe/make_pinyin_lexicon.py', str(W/'lex-pinyin.txt')], check=True)
get(f'{HF}/chaowen/medium/zh_CN-chaowen-medium.onnx', W/'cw.raw.onnx')
get(f'{HF}/chaowen/medium/zh_CN-chaowen-medium.onnx.json', W/'cw.json')
cfg = json.load(open(W/'cw.json', encoding='utf-8'))
with open(W/'cw-tokens.txt', 'w', encoding='utf-8') as f:
    for s, ids in cfg['phoneme_id_map'].items():
        if s.strip(): f.write(f'{s} {ids[0]}\n')

def make_model(dest, meta):
    m = onnx.load(W/'cw.raw.onnx'); del m.metadata_props[:]
    for k, v in meta.items():
        p = m.metadata_props.add(); p.key, p.value = k, v
    onnx.save(m, dest)

base = {'model_type': 'vits', 'language': 'Chinese', 'n_speakers': '1',
        'sample_rate': str(cfg['audio']['sample_rate']), 'add_blank': '0'}
make_model(W/'cw-plain.onnx', {**base, 'comment': 'pinyin'})
make_model(W/'cw-jieba.onnx', {**base, 'comment': 'pinyin', 'jieba': '1'})

get(f'{REL}/tts-models/vits-melo-tts-zh_en.tar.bz2', W/'melo.tar.bz2')
tarfile.open(W/'melo.tar.bz2').extractall(W, filter='data')
get(f'{REL}/asr-models/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2', W/'asr.tar.bz2')
tarfile.open(W/'asr.tar.bz2').extractall(W, filter='data')
A = W/'sherpa-onnx-paraformer-zh-2023-09-14'
asr = sherpa_onnx.OfflineRecognizer.from_paraformer(paraformer=str(A/'model.int8.onnx'), tokens=str(A/'tokens.txt'), num_threads=4)

get(f'{REL}/tts-models/vits-piper-zh_CN-huayan-medium.tar.bz2', W/'hy.tar.bz2')
tarfile.open(W/'hy.tar.bz2').extractall(W, filter='data')
get('https://github.com/lamnguyenvan1986/EPub-voices/releases/download/tts-lexicons/lexicon-zh.txt', W/'lex-zh.txt')
HY = W/'vits-piper-zh_CN-huayan-medium'

def cer(r, h):
    r = re.sub(r'[^\u4e00-\u9fff]', '', r); h = re.sub(r'[^\u4e00-\u9fff]', '', h)
    d = list(range(len(h)+1))
    for i, x in enumerate(r, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(h, 1): p, d[j] = d[j], min(d[j]+1, d[j-1]+1, p+(x != y))
    return d[-1], len(r)

def run(label, vits, noise=(0.667, 0.8)):
    try:
        tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(noise_scale=noise[0], noise_scale_w=noise[1], **vits), num_threads=4)))
    except Exception as e:
        print(label, 'lỗi', e, flush=True); return
    E = N = 0; dur = 0
    for s in SENTS * 2:
        a = tts.generate(s, sid=0, speed=1.0)
        dur += len(a.samples) / a.sample_rate
        st = asr.create_stream(); st.accept_waveform(a.sample_rate, a.samples); asr.decode_stream(st)
        e, n = cer(s, st.result.text); E += e; N += n
        if s in SENTS[:2]: print(f'  [{label}] {st.result.text}', flush=True)
    print(f'{label}: chữ sai {100*E/N:.1f}%, {dur:.1f}s', flush=True)

run('huayan (đang có)', dict(model=str(next(HY.glob('*.onnx'))), tokens=str(HY/'tokens.txt'), lexicon=str(W/'lex-zh.txt')))
run('chaowen lexicon', dict(model=str(W/'cw-plain.onnx'), tokens=str(W/'cw-tokens.txt'), lexicon=str(W/'lex-pinyin.txt')))
run('chaowen lexicon noise piper', dict(model=str(W/'cw-plain.onnx'), tokens=str(W/'cw-tokens.txt'), lexicon=str(W/'lex-pinyin.txt')), (0.5, 0.333))
run('chaowen jieba', dict(model=str(W/'cw-jieba.onnx'), tokens=str(W/'cw-tokens.txt'), lexicon=str(W/'lex-pinyin.txt'), dict_dir=str(W/'vits-melo-tts-zh_en/dict')), (0.5, 0.333))
