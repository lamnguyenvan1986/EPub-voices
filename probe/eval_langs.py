"""Thử giọng Piper ngôn ngữ khác (bản mới trên rhasspy/piper-voices) bằng sherpa-onnx 2.0.4
+ lexicon của app, cho Whisper nghe lại, in tỉ lệ từ sai. Giọng "base" là giọng app đang có,
để so sánh. Với model có nguyên âm đôi gộp (dòng hifi_tts_92) thử thêm lexicon đã gộp."""
import json, re, sys, tarfile, urllib.parse, urllib.request
from pathlib import Path
import onnx, sherpa_onnx

W = Path('work'); W.mkdir(exist_ok=True)
SHA = sys.argv[1] if len(sys.argv) > 1 else 'main'
HF = f'https://huggingface.co/rhasspy/piper-voices/resolve/{SHA}'
REL = 'https://github.com/k2-fsa/sherpa-onnx/releases/download'
OWN = 'https://github.com/lamnguyenvan1986/EPub-voices/releases/download/tts-lexicons'

TEXT = {
 'en': ['The old man walked slowly down the road toward the village.',
        'She opened the window and looked at the bright morning sky.',
        'Reading a good book every night helps you sleep better.'],
 'de': ['Der alte Mann ging langsam die Straße hinunter zum Dorf.',
        'Sie öffnete das Fenster und sah in den hellen Morgenhimmel.',
        'Jeden Abend ein gutes Buch zu lesen hilft beim Einschlafen.'],
 'fr': ["Le vieil homme marchait lentement sur la route vers le village.",
        "Elle ouvrit la fenêtre et regarda le ciel clair du matin.",
        "Lire un bon livre chaque soir aide à mieux dormir."],
 'es': ['El anciano caminaba despacio por el camino hacia el pueblo.',
        'Ella abrió la ventana y miró el cielo claro de la mañana.',
        'Leer un buen libro cada noche ayuda a dormir mejor.'],
 'pt': ['O velho caminhava devagar pela estrada em direção à aldeia.',
        'Ela abriu a janela e olhou para o céu claro da manhã.',
        'Ler um bom livro todas as noites ajuda a dormir melhor.'],
 'ru': ['Старик медленно шёл по дороге в деревню.',
        'Она открыла окно и посмотрела на ясное утреннее небо.',
        'Чтение хорошей книги каждый вечер помогает лучше спать.'],
 'pl': ['Stary człowiek szedł powoli drogą do wioski.',
        'Otworzyła okno i spojrzała na jasne poranne niebo.',
        'Czytanie dobrej książki każdego wieczoru pomaga lepiej spać.'],
 'it': ["Il vecchio camminava lentamente lungo la strada verso il villaggio.",
        "Lei aprì la finestra e guardò il cielo chiaro del mattino.",
        "Leggere un buon libro ogni sera aiuta a dormire meglio."],
}
# (thư mục, ngôn ngữ, các sid, là giọng đang có)
VOICES = [
 ('en/en_US/kristin/medium', 'en', [0], True),
 ('en/en_US/ljspeech/medium', 'en', [0], False),
 ('en/en_US/mike/medium', 'en', [0], False),
 ('en/en_US/sam/medium', 'en', [0], False),
 ('de/de_DE/thorsten/medium', 'de', [0], True),
 ('de/de_DE/kerstin/medium', 'de', [0], False),
 ('fr/fr_FR/siwis/medium', 'fr', [0], True),
 ('fr/fr_FR/upmc/medium', 'fr', [0, 1], False),
 ('es/es_ES/davefx/medium', 'es', [0], True),
 ('es/es_ES/sharvard/medium', 'es', [0, 1], False),
 ('es/es_MX/ald/medium', 'es', [0], False),
 ('pt/pt_BR/faber/medium', 'pt', [0], True),
 ('pt/pt_BR/cadu/medium', 'pt', [0], False),
 ('pt/pt_BR/jeff/medium', 'pt', [0], False),
 ('pt/pt_BR/edresson/medium', 'pt', [0], False),
 ('pt/pt_PT/tugão/medium', 'pt', [0], False),
 ('ru/ru_RU/dmitri/medium', 'ru', [0], True),
 ('ru/ru_RU/denis/medium', 'ru', [0], False),
 ('ru/ru_RU/natasha/medium', 'ru', [0], False),
 ('pl/pl_PL/gosia/medium', 'pl', [0], True),
 ('pl/pl_PL/darkman/medium', 'pl', [0], False),
 ('pl/pl_PL/mc_speech/medium', 'pl', [0], False),
 ('it/it_IT/paola/medium', 'it', [0], True),
]
CLUSTERS = [('a', 'ɪ'), ('a', 'ʊ'), ('e', 'ɪ'), ('o', 'ʊ'), ('ɔ', 'ɪ')]

def get(url, dest):
    if not Path(dest).exists():
        print('Tải', url, flush=True); urllib.request.urlretrieve(url, dest)

def lexicon(lang):
    if lang == 'en':
        get(f'{REL}/tts-models/lexicon-en-us.txt', W/'lex-en.txt')
        get(f'{REL}/tts-models/english-tn.tar.bz2', W/'en-tn.tar.bz2')
        tarfile.open(W/'en-tn.tar.bz2').extractall(W, filter='data')
        return W/'lex-en.txt', str(W/'english-tn/english_tn.fst')
    get(f'{OWN}/lexicon-{lang}.txt', W/f'lex-{lang}.txt')
    return W/f'lex-{lang}.txt', ''

def merged_lexicon(src, dest):
    """Gộp nguyên âm đôi thành một token ("a ɪ" -> "aɪ") như lúc huấn luyện."""
    out = []
    for line in open(src, encoding='utf-8'):
        if '||' in line:
            w, ph = line.rstrip('\n').split('||', 1); sep = '||'
        else:
            parts = line.rstrip('\n').split(' ', 1)
            if len(parts) < 2: out.append(line); continue
            w, ph = parts; sep = ' '
        toks = ph.split(); res = []; i = 0
        while i < len(toks):
            if i + 1 < len(toks) and (toks[i], toks[i+1]) in CLUSTERS:
                res.append(toks[i] + toks[i+1]); i += 2
            else:
                res.append(toks[i]); i += 1
        out.append(f'{w}{sep}{" " + " ".join(res) if sep == "||" else " ".join(res)}\n')
    open(dest, 'w', encoding='utf-8').writelines(out)

get(f'{REL}/asr-models/sherpa-onnx-whisper-small.tar.bz2', W/'whisper.tar.bz2')
tarfile.open(W/'whisper.tar.bz2').extractall(W, filter='data')
A = W/'sherpa-onnx-whisper-small'
ASR = {}
def asr(lang):
    if lang not in ASR:
        ASR[lang] = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(A/'small-encoder.int8.onnx'), decoder=str(A/'small-decoder.int8.onnx'),
            tokens=str(A/'small-tokens.txt'), language=lang, task='transcribe', num_threads=4)
    return ASR[lang]

norm = lambda s: re.sub(r'[^\w\s]', ' ', s.lower()).split()
def ed(a, b):
    d = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j]+1, d[j-1]+1, p+(x != y))
    return d[-1]

for path, lang, sids, base in VOICES:
    name = path.split('/')[2]
    vid = f'{path.split("/")[1]}-{name}-medium'
    q = urllib.parse.quote(f'{path}/{vid}.onnx')
    try:
        get(f'{HF}/{q}', W/f'{vid}.raw.onnx'); get(f'{HF}/{q}.json', W/f'{vid}.json')
    except Exception as e:
        print(f'{vid}: không tải được ({e})', flush=True); continue
    cfg = json.load(open(W/f'{vid}.json', encoding='utf-8'))
    pim = cfg['phoneme_id_map']
    multi = [s for s in pim if len(s) > 1]
    m = onnx.load(W/f'{vid}.raw.onnx'); del m.metadata_props[:]
    for k, v in {'model_type': 'vits', 'comment': 'piper', 'language': lang, 'voice': cfg['espeak']['voice'],
                 'has_espeak': '1', 'n_speakers': str(cfg.get('num_speakers', 1)),
                 'sample_rate': str(cfg['audio']['sample_rate'])}.items():
        p = m.metadata_props.add(); p.key, p.value = k, v
    onnx.save(m, W/f'{vid}.onnx')
    lex, tn = lexicon(lang)
    variants = [('tách', lex, False)]
    if any(a + b in pim for a, b in CLUSTERS):
        ml = W/f'lex-{lang}-merged.txt'
        if not ml.exists(): merged_lexicon(lex, ml)
        variants.append(('gộp', ml, True))
    print(f'== {vid} ({"đang có" if base else "mới"}), speakers {cfg.get("num_speakers",1)} '
          f'{cfg.get("speaker_id_map", {})}, ký hiệu nhiều chữ: {multi}', flush=True)
    for label, lx, keep_multi in variants:
        with open(W/'tokens.txt', 'w', encoding='utf-8') as f:
            for s, ids in pim.items():
                if len(s) == 1 or keep_multi: f.write(f'{s} {ids[0]}\n')
        try:
            tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=str(W/f'{vid}.onnx'), tokens=str(W/'tokens.txt'), lexicon=str(lx)),
                num_threads=4), rule_fsts=tn))
        except Exception as e:
            print(f'  {label}: lỗi tạo engine {e}', flush=True); continue
        for sid in sids:
            E = N = 0
            for ref in TEXT[lang]:
                a = tts.generate(ref, sid=sid, speed=1.0)
                st = asr(lang).create_stream(); st.accept_waveform(a.sample_rate, a.samples); asr(lang).decode_stream(st)
                r, h = norm(ref), norm(st.result.text)
                E += ed(r, h); N += len(r)
                if ref is TEXT[lang][0]: print(f'  [{label} sid{sid}] {st.result.text}', flush=True)
            print(f'  {label} sid {sid}: lỗi {100*E/N:.1f}%', flush=True)
