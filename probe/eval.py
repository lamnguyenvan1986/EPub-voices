"""Dò và chấm giọng Piper tiếng Việt trên Hugging Face (danh sách PiperHub)."""
import glob, hashlib, json, os, re, shutil, subprocess, sys, tarfile, unicodedata, urllib.parse, urllib.request
import numpy as np, onnx, sherpa_onnx, librosa

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import package as pkg

W = os.path.abspath('work'); os.makedirs(W, exist_ok=True)
OUT = os.path.abspath('samples'); os.makedirs(OUT, exist_ok=True)
REPOS = ['Phamhapaa1/Model-Piper', 'laonama/viet-pipertts', 'vongocanhthi/acut-piper-vietnamese',
         'congchualong/piper-voices', 'nmh19xx/mhtools-piper-voices', 'hoangquocviet/PIPER_MODELS']
SKIP = re.compile(r'mytam|ngochuyen|ngọc huyền|tranthanh|vietthao|ngocngan|trump|john|mattheo|indo|vais1000', re.I)
SENT = [
 'Hôm nay trời nắng đẹp, chúng tôi đi dạo quanh hồ.', 'Cuốn sách này kể về một ngôi làng nhỏ ven biển.',
 'Mẹ tôi nấu canh chua cá lóc rất ngon.', 'Anh ấy đã học tiếng Anh được ba năm rồi.',
 'Những cơn mưa mùa hạ thường đến rất bất ngờ.', 'Thư viện mở cửa từ bảy giờ sáng đến chín giờ tối.',
 'Cô giáo khen em viết chữ đẹp và cẩn thận.', 'Chiếc xe đạp cũ vẫn chạy tốt sau nhiều năm.',
 'Người nông dân thu hoạch lúa vào cuối tháng mười.', 'Bà kể cho cháu nghe chuyện cổ tích mỗi tối.',
 'Thành phố về đêm lung linh ánh đèn.', 'Tôi muốn uống một ly cà phê sữa đá.',
 'Đứa trẻ cười khúc khích khi thấy chú mèo con.', 'Con đường này dẫn tới ngọn núi cao nhất vùng.',
 'Học sinh xếp hàng ngay ngắn trước cổng trường.', 'Ông ấy là một bác sĩ giỏi và tận tâm.',
 'Gió thổi nhẹ làm lá cây xào xạc.', 'Chúng ta cần bảo vệ môi trường sống.',
 'Bữa cơm gia đình luôn ấm áp và vui vẻ.', 'Hãy đọc kỹ hướng dẫn trước khi sử dụng.']

def fetch(url, dest):
    if not os.path.exists(dest):
        urllib.request.urlretrieve(url, dest)
    return dest

def md5(p):
    return pkg.md5(p)

def strip(s):
    s = unicodedata.normalize('NFD', s.lower().replace('đ', 'd'))
    return ''.join(c for c in s if unicodedata.category(c) != 'Mn')

def words(s):
    return re.sub(r'[^\w\s]', ' ', s.lower()).split()

def wer(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[len(hyp)] / max(1, len(ref))

# Công cụ chấm
rel = 'https://github.com/k2-fsa/sherpa-onnx/releases/download'
asr_tar = fetch(f'{rel}/asr-models/sherpa-onnx-zipformer-vi-int8-2025-04-20.tar.bz2', f'{W}/asr.tar.bz2')
tarfile.open(asr_tar).extractall(W)
ad = glob.glob(f'{W}/sherpa-onnx-zipformer-vi-int8-2025-04-20')[0]
g = lambda pat: glob.glob(f'{ad}/{pat}')[0]
asr = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=g('encoder*.onnx'), decoder=g('decoder*.onnx'),
      joiner=g('joiner*.onnx'), tokens=g('tokens.txt'), num_threads=4, decoding_method='greedy_search')
spk_model = fetch(f'{rel}/speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx', f'{W}/spk.onnx')
spk = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=spk_model, num_threads=4))
vt = fetch(pkg.ESPEAK_SOURCE, f'{W}/vais.tar.bz2')
tarfile.open(vt).extractall(W)
ESPEAK = f'{W}/vits-piper-vi_VN-vais1000-medium/espeak-ng-data'

def make_tts(model, tokens):
    cfg = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=model, tokens=tokens, data_dir=ESPEAK), num_threads=4))
    return sherpa_onnx.OfflineTts(cfg)

def evaluate(name, model, tokens, sample=True):
    tts = make_tts(model, tokens)
    w1 = w2 = 0; embs = []; f0s = []; allwav = []
    for i, s in enumerate(SENT):
        a = tts.generate(s, sid=0, speed=1.0)
        x = np.array(a.samples, dtype=np.float32); sr = a.sample_rate
        st = asr.create_stream(); st.accept_waveform(sr, x); asr.decode_stream(st)
        hyp = st.result.text
        w1 += wer(words(s), words(hyp)); w2 += wer(words(strip(s)), words(strip(hyp)))
        es = spk.create_stream(); es.accept_waveform(sr, x); es.input_finished()
        embs.append(np.array(spk.compute(es)))
        if i < 5:
            f0, vf, _ = librosa.pyin(librosa.resample(x, orig_sr=sr, target_sr=16000), fmin=60, fmax=500, sr=16000)
            f0s.extend(f0[~np.isnan(f0)].tolist())
        if i < 4:
            allwav.append(x); allwav.append(np.zeros(int(sr * 0.4), np.float32))
    e = np.mean(embs, 0); e /= np.linalg.norm(e)
    if sample:
        import soundfile as sf
        wav = f'{W}/{name}.wav'; sf.write(wav, np.concatenate(allwav), sr)
        import imageio_ffmpeg; subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-y', '-i', wav, '-b:a', '64k', f'{OUT}/{name}.mp3'], check=True)
    return dict(wer=round(100 * w1 / len(SENT)), wer_nodia=round(100 * w2 / len(SENT)), f0=round(float(np.median(f0s))) if f0s else 0), e

def prepare(raw, config_path, dest_dir):
    """Như package.py: thêm metadata sherpa, tạo tokens.txt."""
    cfg = json.load(open(config_path, encoding='utf-8'))
    os.makedirs(dest_dir, exist_ok=True)
    m = onnx.load(raw)
    meta = {'model_type': 'vits', 'comment': 'piper', 'language': 'Vietnamese', 'voice': cfg['espeak']['voice'],
            'has_espeak': '1', 'n_speakers': str(cfg.get('num_speakers', 1)), 'sample_rate': str(cfg['audio']['sample_rate'])}
    del m.metadata_props[:]
    for k, v in meta.items():
        p = m.metadata_props.add(); p.key, p.value = k, v
    onnx.save(m, f'{dest_dir}/model.onnx')
    open(f'{dest_dir}/tokens.txt', 'w', encoding='utf-8').write(pkg.tokens(cfg))
    return f'{dest_dir}/model.onnx', f'{dest_dir}/tokens.txt', cfg

# Giọng đang có trong app
existing = {}
known_md5 = {v['md5']: v['id'] for v in pkg.VOICES}
for v in pkg.VOICES:
    vid = v['id']; d = f'{W}/old/{vid}'
    t = fetch(f'https://github.com/lamnguyenvan1986/EPub-voices/releases/download/tts-voices/vits-piper-{vid}.tar.bz2', f'{W}/{vid}.tar.bz2')
    with tarfile.open(t) as tf:
        tf.extractall(f'{W}/old', members=[m for m in tf.getmembers() if 'espeak-ng-data' not in m.name])
    base = f'{W}/old/vits-piper-{vid}'
    _, existing[vid] = evaluate('cu_' + vid, f'{base}/{vid}.onnx', f'{base}/tokens.txt', sample=False)
    os.remove(t)
_, existing['vi_VN-vais1000-medium'] = evaluate('cu_vais', f'{W}/vits-piper-vi_VN-vais1000-medium/vi_VN-vais1000-medium.onnx',
                                                f'{W}/vits-piper-vi_VN-vais1000-medium/tokens.txt', sample=False)
print('Đã chấm', len(existing), 'giọng cũ', flush=True)

seen = {}
results = []
for repo in REPOS:
    try:
        info = json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}?blobs=true'))
    except Exception as e:
        print('ERR', repo, e); continue
    sha = info['sha']; lic = (info.get('cardData') or {}).get('license')
    files = [s['rfilename'] for s in info['siblings']]
    print('REPO', repo, sha, lic, len(files), 'file', flush=True)
    for f in files:
        if not f.endswith('.onnx'):
            continue
        print('  file', f, flush=True)
        if SKIP.search(f):
            print('    bỏ (tên)'); continue
        cands = [f + '.json', f[:-5] + '.json'] + [x for x in files if x.endswith('.json') and os.path.dirname(x) == os.path.dirname(f) and x.startswith(f[:-5])]
        cands += [x for x in files if x.endswith('.onnx.json') and os.path.dirname(x) == os.path.dirname(f)]
        conf = next((c for c in cands if c in files), None)
        if not conf:
            print('    không có json'); continue
        url = lambda p: f'https://huggingface.co/{repo}/resolve/{sha}/' + urllib.parse.quote(p)
        raw = f'{W}/dl.onnx'; cp = f'{W}/dl.json'
        for p in (raw, cp):
            if os.path.exists(p): os.remove(p)
        fetch(url(f), raw); fetch(url(conf), cp)
        h = md5(raw)
        if h in seen:
            print('    trùng', seen[h]); continue
        seen[h] = f'{repo}/{f}'
        if h in known_md5:
            print('    trùng giọng app', known_md5[h]); continue
        try:
            cfg = json.load(open(cp, encoding='utf-8'))
            ok = cfg['espeak']['voice'].startswith('vi') and '1' in cfg['phoneme_id_map']
            nsp = cfg.get('num_speakers', 1)
        except Exception as e:
            print('    json lỗi', e); continue
        if not ok or nsp != 1:
            print('    bỏ: espeak', cfg['espeak']['voice'], 'speakers', nsp); continue
        name = re.sub(r'[^a-z0-9]+', '-', strip(os.path.basename(f[:-5]))).strip('-') or 'x'
        name = f"{repo.split('/')[0].lower()}--{name}"
        try:
            m, t, cfg = prepare(raw, cp, f'{W}/new/{name}')
            r, e = evaluate(name, m, t)
        except Exception as ex:
            print('    lỗi chấm', ex); continue
        sim = sorted(((float(e @ v), k) for k, v in existing.items()), reverse=True)[:2]
        r.update(name=name, repo=repo, sha=sha, file=f, config=conf, md5=h, license=lic, espeak=cfg['espeak']['voice'],
                 piper=cfg.get('piper_version'), sr=cfg['audio']['sample_rate'], nearest=[(round(s, 3), k) for s, k in sim])
        print('    KQ', json.dumps(r, ensure_ascii=False), flush=True)
        results.append((r, e))
        shutil.rmtree(f'{W}/new/{name}')

# Độ giống nhau giữa các giọng mới
for i, (r, e) in enumerate(results):
    r['near_new'] = sorted(((round(float(e @ e2), 3), r2['name']) for j, (r2, e2) in enumerate(results) if j != i), reverse=True)[:2]
json.dump([r for r, _ in results], open(f'{OUT}/results.json', 'w'), ensure_ascii=False, indent=1)
for r, _ in results:
    print('TONG', r['name'], 'wer', r['wer'], r['wer_nodia'], 'f0', r['f0'], 'gan', r['nearest'][0], r['near_new'][:1], r['license'])
