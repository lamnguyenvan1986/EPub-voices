#!/usr/bin/env python3
"""Đóng gói giọng Piper (tiếng Việt của cộng đồng và vài giọng ngôn ngữ khác) thành gói sherpa-onnx.

Mỗi gói vits-piper-<id>.tar.bz2 có cùng cấu trúc với gói của sherpa-onnx để app
tải và giải nén như giọng VAIS1000 (không kèm espeak-ng-data: sherpa-onnx 2.x đọc bằng
lexicon tiếng Việt, app tự tải):
  vits-piper-<id>/<id>.onnx       model gốc, thêm metadata sherpa-onnx (không đổi trọng số)
  vits-piper-<id>/<id>.onnx.json  cấu hình Piper gốc
  vits-piper-<id>/tokens.txt      tạo từ phoneme_id_map
  vits-piper-<id>/MODEL_CARD      nguồn và thay đổi

Chạy: python3 package.py <thư mục ra>   (cần: pip install onnx)
Workflow .github/workflows/offline_voices.yml chạy script này, đưa gói lên bản
phát hành tts-voices và model gốc (cho bản web) lên nhánh web của repo công khai
lamnguyenvan1986/EPub-voices. Danh sách phải khớp offlineViVoices trong
lib/services/neural_tts/offline_voices.dart của repo app (lamnguyenvan1986/EPub).
"""
import hashlib
import json
import os
import shutil
import sys
import tarfile
import urllib.request

import onnx

from pinyin import make_lexicon, model as pinyin_model

# Chỉ giữ giọng có giấy phép cho phép phân phối (2026-12-21). Đã bỏ: InfoRe
# (phatjkk/vits-tts-vietnamese) và Misuka (lenhuthuc/Misuka): kho gốc không ghi giấy phép;
# 17 giọng NGHI-TTS (bản sao trên Google Drive): model không có giấy phép, nhiều giọng
# trùng tên giọng thương mại (FPT.AI, ElevenLabs); TT, Mwe, NH (hoangquocviet/PIPER_MODELS):
# không ghi giấy phép.
VOICES = []

# Giọng nữ tiếng Việt trên Hugging Face, chọn từ danh sách PiperHub
# (https://piperhub.org/vi/voices/language/vi/?traits=female) ngày 2026-11-28, ghim commit.
# Đã bỏ: bản sao giọng đã có (cùng md5 hoặc giống giọng từ 0,9 theo wespeaker), giọng nhái
# người nổi tiếng (Mỹ Tâm, Ngọc Huyền...), giọng nhiều người nói, giọng đọc sai nhiều.
# Bản web tải thẳng model trên Hugging Face (có CORS) nên không đưa lên nhánh web.
# (id, tên, URL model, URL cấu hình, md5 của .onnx)
HF_FILES = [
    ('vi_VN-tv12-medium', 'TV12',
     'https://huggingface.co/Phamhapaa1/Model-Piper/resolve/72a74aaad0b4981b3cdfdfd773ce25b1a7ba9912/Model/TV12.onnx',
     'https://huggingface.co/Phamhapaa1/Model-Piper/resolve/72a74aaad0b4981b3cdfdfd773ce25b1a7ba9912/Model/piper.onnx.json',
     '9b83286ceca3f6aaec14d93a377b43c7'),
    ('vi_VN-bongcuc-medium', 'Bông Cúc',
     'https://huggingface.co/Phamhapaa1/Model-Piper/resolve/72a74aaad0b4981b3cdfdfd773ce25b1a7ba9912/Model/B%C3%B4ng%20C%C3%BAc%F0%9F%92%9D.onnx',
     'https://huggingface.co/Phamhapaa1/Model-Piper/resolve/72a74aaad0b4981b3cdfdfd773ce25b1a7ba9912/Model/piper.onnx.json',
     '0f0202886845e7ed36aa79a9fb5d7e08'),
    ('vi_VN-doanhdoanh-medium', 'Doanh Doanh',
     'https://huggingface.co/congchualong/piper-voices/resolve/f792c6a4e0d8c628a109d7b0b54cc4c8ec1726d2/doanhdoanh.onnx',
     'https://huggingface.co/congchualong/piper-voices/resolve/f792c6a4e0d8c628a109d7b0b54cc4c8ec1726d2/doanhdoanh.onnx.json',
     '66ab791ad806113dee14fb3e9f7b5cee'),
    ('vi_VN-dungdien-medium', 'Dung Điền',
     'https://huggingface.co/congchualong/piper-voices/resolve/f792c6a4e0d8c628a109d7b0b54cc4c8ec1726d2/dungdien.onnx',
     'https://huggingface.co/congchualong/piper-voices/resolve/f792c6a4e0d8c628a109d7b0b54cc4c8ec1726d2/dungdien.onnx.json',
     '8ea4ff4f1fc6029be22f523ecf8c56f4'),
    ('vi_VN-hoaimy-medium', 'Hoài My',
     'https://huggingface.co/congchualong/piper-voices/resolve/f792c6a4e0d8c628a109d7b0b54cc4c8ec1726d2/hoaimy.onnx',
     'https://huggingface.co/congchualong/piper-voices/resolve/f792c6a4e0d8c628a109d7b0b54cc4c8ec1726d2/hoaimy.onnx.json',
     'acb95850ea8c338cf695a28df4e4af4c'),
    ('vi_VN-huyenngoc-medium', 'Huyền Ngọc',
     'https://huggingface.co/congchualong/piper-voices/resolve/f792c6a4e0d8c628a109d7b0b54cc4c8ec1726d2/huyenngoc.onnx',
     'https://huggingface.co/congchualong/piper-voices/resolve/f792c6a4e0d8c628a109d7b0b54cc4c8ec1726d2/huyenngoc.onnx.json',
     'bacd3edefab5ed6db886dc05aaf396b2'),
    ('vi_VN-leyen-medium', 'Lê Yến',
     'https://huggingface.co/congchualong/piper-voices/resolve/f792c6a4e0d8c628a109d7b0b54cc4c8ec1726d2/leyen.onnx',
     'https://huggingface.co/congchualong/piper-voices/resolve/f792c6a4e0d8c628a109d7b0b54cc4c8ec1726d2/leyen.onnx.json',
     '44b71e7fb36ff5238573ecf83f5612b2'),
    ('vi_VN-mailinh-medium', 'Mai Linh',
     'https://huggingface.co/congchualong/piper-voices/resolve/f792c6a4e0d8c628a109d7b0b54cc4c8ec1726d2/mailinh250626.onnx',
     'https://huggingface.co/congchualong/piper-voices/resolve/f792c6a4e0d8c628a109d7b0b54cc4c8ec1726d2/mailinh250626.onnx.json',
     '8b5a1ab9ea2bbeea0965f763e122ee01'),
]
HF_LICENSE = {
    'Phamhapaa1/Model-Piper': 'Apache-2.0',
    'congchualong/piper-voices': 'Apache-2.0',
}


def _hf_card(label, model):
    repo = '/'.join(model.split('/')[3:5])
    return (f'Giọng Piper tiếng Việt "{label}" (giọng nữ).\n'
            f'Nguồn: https://huggingface.co/{repo} (liệt kê trên PiperHub). '
            f'Giấy phép: {HF_LICENSE.get(repo, "không rõ")}.\n')


VOICES += [
    {'id': vid, 'model': model, 'config': config, 'md5': digest, 'web': False,
      'card': _hf_card(label, model)}
    for vid, label, model, config, digest in HF_FILES
]

# CSA Voice v3 của CakeByVPBank (giấy phép MIT), thêm 2026-12-21: một model 5 người đọc
# (sid 0 Ngọc Lan, 1 Minh Anh, 2 Quang Huy (nam), 3 Thu Hà, 4 Yến Nhi (miền Nam)). App chọn
# người đọc bằng sid nên 5 giọng dùng chung một gói. Ghim commit trên Hugging Face.
_CSA = ('https://huggingface.co/CakeByVPBank/piper-pgl-v4-vi_VN-version39_epoch39/resolve/'
        '8ea50134bea762f6a1faac671e1a33c41871289c/vi_VN-csa-voice-piper-v3-medium.onnx')
VOICES.append({
    'id': 'vi_VN-csa-medium', 'model': _CSA, 'web': False,
    'card': ('Giọng Piper tiếng Việt "CSA Voice v3", 5 người đọc: Ngọc Lan, Minh Anh, '
             'Quang Huy (nam), Thu Hà, Yến Nhi (miền Nam).\n'
             'Nguồn: https://huggingface.co/CakeByVPBank/piper-pgl-v4-vi_VN-version39_epoch39 '
             '(CakeByVPBank). Giấy phép: MIT.\n'
             'Dựa trên Piper TTS (Michael Hansen, https://github.com/OHF-Voice/piper1-gpl) và '
             'rhasspy/piper-voices.\n'),
})

# Giọng ngôn ngữ khác bản mới trên rhasspy/piper-voices (thêm 2026-12-21), ghim commit.
# Gói sherpa-onnx tts-models của các giọng này là bản cũ (có thể huấn luyện tiếp từ
# en_US-lessac, dữ liệu chỉ cho nghiên cứu) nên đóng gói lại từ bản mới. Đã thử đọc bằng
# sherpa-onnx 2.0.4 + lexicon của app và cho Whisper nghe lại; bỏ giọng đọc sai nhiều
# (pt_BR jeff, pt_PT tugão, pl_PL darkman/mc_speech, es_MX ald, ru_RU denis, pt_BR edresson).
# (id, ngôn ngữ, tên ngôn ngữ, thư mục, md5, mô tả nguồn/giấy phép)
_RHASSPY = ('https://huggingface.co/rhasspy/piper-voices/resolve/'
            '496a42ec36e99a5b544de784a102fbbb35b9967d')
RHASSPY_FILES = [
    ('en_US-mike-medium', 'en', 'English', 'en/en_US/mike/medium',
     '4d59d1813484bedfb99a44204ce6e991', 'Mike, nam. Dữ liệu OHF-Voice/voice-datasets, CC0.'),
    ('en_US-sam-medium', 'en', 'English', 'en/en_US/sam/medium',
     '30617b087cfcfbb5ec3acfcdbb7da121',
     'Sam, giọng phi nhị nguyên. Dữ liệu Sam-Accenture-Non-Binary-Voice, Apache-2.0.'),
    ('en_US-ljspeech-medium', 'en', 'English', 'en/en_US/ljspeech/medium',
     '109d552e9dd78d92d1169a7edd6de38d', 'LJSpeech, nữ. Dữ liệu LJ Speech, phạm vi công cộng.'),
    ('de_DE-kerstin-medium', 'de', 'German', 'de/de_DE/kerstin/medium',
     '0013e471e4790f35b89d140b7fec8706', 'Kerstin, nữ. Dữ liệu OHF-Voice/voice-datasets, CC0.'),
    ('fr_FR-upmc-medium', 'fr', 'French', 'fr/fr_FR/upmc/medium',
     '4ba2957995b89edfef5596b031015efb',
     'UPMC, 2 người đọc: Jessica (nữ, sid 0), Pierre (nam, sid 1). Dữ liệu MaryTTS '
     'upmc-jessica/pierre, CC BY-SA 4.0.'),
    ('es_ES-sharvard-medium', 'es', 'Spanish', 'es/es_ES/sharvard/medium',
     'f1c228def498dbfefe3b946369510748',
     'Sharvard, 2 người đọc: nam (sid 0), nữ (sid 1). Dữ liệu Sharvard (Đại học Edinburgh), '
     'CC BY 3.0.'),
    ('pt_BR-cadu-medium', 'pt', 'Portuguese', 'pt/pt_BR/cadu/medium',
     '323b2ccfbe2d82de949cac94813855e7', 'Cadu. Dữ liệu OHF-Voice/voice-datasets, CC0.'),
    ('ru_RU-natasha-medium', 'ru', 'Russian', 'ru/ru_RU/natasha/medium',
     '6df7d9f7b24daefa589c92bc83eea408', 'Natasha, nữ. Dữ liệu SOVA TTS, CC BY 4.0.'),
]
# Giọng trước đây app tải gói tts-models của sherpa-onnx (bản cũ, huấn luyện tiếp từ
# en_US-lessac, dữ liệu lessac chỉ cho nghiên cứu). Bản mới trên rhasspy huấn luyện lại từ
# hifi_tts_92 (Hi-Fi TTS, CC BY 4.0) hoặc rdh (CC0) nên đóng gói lại (2026-12-21). Gói mang
# đuôi -v2 để máy đã cài bản cũ tải lại (app xoá thư mục bản cũ).
RHASSPY_V2_FILES = [
    ('vi_VN-vais1000-medium', 'vi', 'Vietnamese', 'vi/vi_VN/vais1000/medium',
     'VAIS1000, nữ. Dữ liệu VAIS-1000 (IEEE DataPort), CC BY 4.0. Huấn luyện tiếp từ '
     'hifi_tts_92 (Hi-Fi TTS, CC BY 4.0).'),
    ('fr_FR-siwis-medium', 'fr', 'French', 'fr/fr_FR/siwis/medium',
     'Siwis, nữ. Dữ liệu SIWIS (Đại học Edinburgh), CC BY 4.0. Huấn luyện tiếp từ hifi_tts_92.'),
    ('de_DE-thorsten-medium', 'de', 'German', 'de/de_DE/thorsten/medium',
     'Thorsten, nam. Dữ liệu Thorsten-Voice, CC0. Huấn luyện tiếp từ rdh (CC0).'),
    ('es_ES-davefx-medium', 'es', 'Spanish', 'es/es_ES/davefx/medium',
     'Davefx, nam. Dữ liệu OHF-Voice/voice-datasets, CC0. Huấn luyện tiếp từ rdh (CC0).'),
    ('it_IT-paola-medium', 'it', 'Italian', 'it/it_IT/paola/medium',
     'Paola, nữ. Dữ liệu OHF-Voice/voice-datasets, CC0. Huấn luyện tiếp từ hifi_tts_92.'),
    ('pt_BR-faber-medium', 'pt', 'Portuguese', 'pt/pt_BR/faber/medium',
     'Faber, nam. Dữ liệu OHF-Voice/voice-datasets, CC0. Huấn luyện tiếp từ hifi_tts_92.'),
    ('ru_RU-dmitri-medium', 'ru', 'Russian', 'ru/ru_RU/dmitri/medium',
     'Dmitri, nam. Dữ liệu OHF-Voice/voice-datasets, CC0. Huấn luyện tiếp từ hifi_tts_92.'),
    ('pl_PL-gosia-medium', 'pl', 'Polish', 'pl/pl_PL/gosia/medium',
     'Gosia, nữ. Dữ liệu OHF-Voice/voice-datasets, CC0. Huấn luyện tiếp từ hifi_tts_92.'),
]


def _rhasspy_card(vid, folder, about):
    return (f'Giọng Piper {vid}: {about}\nNguồn: https://huggingface.co/rhasspy/piper-voices '
            f'({folder}), xem MODEL_CARD gốc ở đó.\n')


VOICES += [
    {'id': vid, 'lang': lang, 'language': language,
     'model': f'{_RHASSPY}/{folder}/{vid}.onnx', 'md5': digest, 'web': False,
     'card': _rhasspy_card(vid, folder, about)}
    for vid, lang, language, folder, digest, about in RHASSPY_FILES
]
VOICES += [
    {'id': f'{vid}-v2', 'lang': lang, 'language': language,
     'model': f'{_RHASSPY}/{folder}/{vid}.onnx', 'web': False,
     'card': _rhasspy_card(vid, folder, about)}
    for vid, lang, language, folder, about in RHASSPY_V2_FILES
]

# Giọng tiếng Trung Chaowen (CC0, 2026-12-21): huấn luyện bằng pinyin (phoneme_type "pinyin")
# chứ không phải âm vị espeak. Gói kèm lexicon chữ Hán -> pinyin (dữ liệu pypinyin, MIT),
# luật đọc số/ngày/điện thoại (*.fst của gói vits-melo-tts-zh_en của sherpa-onnx) và model
# đã sửa đầu vào để sherpa-onnx đọc qua đường vits thường (pinyin/model.py). Bản web tải
# model gốc trên Hugging Face, lexicon trên nhánh web.
VOICES.append({
    'id': 'zh_CN-chaowen-medium', 'lang': 'cmn', 'language': 'Chinese', 'pinyin': True,
    'model': f'{_RHASSPY}/zh/zh_CN/chaowen/medium/zh_CN-chaowen-medium.onnx',
    'web': False,
    'card': ('Giọng Piper zh_CN-chaowen-medium (超文, nam, tiếng phổ thông). Dữ liệu '
             'OHF-Voice/voice-datasets, CC0. Nguồn: https://huggingface.co/rhasspy/piper-voices '
             '(zh/zh_CN/chaowen/medium).\n'
             'lexicon.txt: chữ/từ Hán -> pinyin, sinh từ dữ liệu pypinyin (MIT, '
             'https://github.com/mozillazg/python-pinyin). date.fst, phone.fst, number.fst: '
             'từ gói vits-melo-tts-zh_en của sherpa-onnx (k2-fsa, Apache-2.0).\n'
             'Model đã sửa đầu vào (x, x_length, noise_scale, length_scale, noise_scale_w; tự '
             'thêm ^ và $) để sherpa-onnx đọc bằng lexicon nhiều ký tự. Không đổi trọng số.\n'),
})
_MELO = 'https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-melo-tts-zh_en.tar.bz2'

# Giọng tiếng Trung Chaowen (CC0, 2026-12-21): huấn luyện bằng pinyin (phoneme_type "pinyin")
# chứ không phải âm vị espeak. Gói kèm lexicon chữ Hán -> pinyin (dữ liệu pypinyin, MIT),
# luật đọc số/ngày/điện thoại (*.fst của gói vits-melo-tts-zh_en của sherpa-onnx) và model
# đã sửa đầu vào để sherpa-onnx đọc qua đường vits thường (pinyin/model.py). Bản web tải
# model gốc trên Hugging Face, lexicon trên nhánh web.
VOICES.append({
    'id': 'zh_CN-chaowen-medium', 'lang': 'cmn', 'language': 'Chinese', 'pinyin': True,
    'model': f'{_RHASSPY}/zh/zh_CN/chaowen/medium/zh_CN-chaowen-medium.onnx',
    'web': False,
    'card': ('Giọng Piper zh_CN-chaowen-medium (超文, nam, tiếng phổ thông). Dữ liệu '
             'OHF-Voice/voice-datasets, CC0. Nguồn: https://huggingface.co/rhasspy/piper-voices '
             '(zh/zh_CN/chaowen/medium).\n'
             'lexicon.txt: chữ/từ Hán -> pinyin, sinh từ dữ liệu pypinyin (MIT, '
             'https://github.com/mozillazg/python-pinyin). date.fst, phone.fst, number.fst: '
             'từ gói vits-melo-tts-zh_en của sherpa-onnx (k2-fsa, Apache-2.0).\n'
             'Model đã sửa đầu vào (x, x_length, noise_scale, length_scale, noise_scale_w; tự '
             'thêm ^ và $) để sherpa-onnx đọc bằng lexicon nhiều ký tự. Không đổi trọng số.\n'),
})
_MELO = 'https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-melo-tts-zh_en.tar.bz2'

CARD_FOOTER = ('\nĐóng gói lại cho sherpa-onnx để dùng trong app LibriAudio: thêm metadata '
               'sherpa-onnx vào .onnx, tạo tokens.txt từ phoneme_id_map. Không đổi trọng số.\n')


def fetch(url, dest):
    print('Tải', url, flush=True)
    with urllib.request.urlopen(url) as res, open(dest, 'wb') as f:
        shutil.copyfileobj(res, f)


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def tokens(config):
    """tokens.txt cho sherpa-onnx: mỗi dòng "<ký hiệu> <id>".

    sherpa-onnx chỉ nhận ký hiệu một ký tự; Piper 1.5 thêm vài nguyên âm đôi tiếng Anh
    nhiều ký tự (aɪ, oʊ...) mà espeak tiếng Việt không sinh ra, nên bỏ đi.
    """
    lines = []
    for symbol, ids in config['phoneme_id_map'].items():
        if len(symbol) == 1:
            lines.append(f'{symbol} {ids[0]}\n')
    return ''.join(lines)


def package(voice, out_dir, work):
    vid = voice['id']
    name = f'vits-piper-{vid}'
    dest = os.path.join(work, name)
    os.makedirs(dest)
    raw = os.path.join(work, f'{vid}.raw.onnx')
    config_path = os.path.join(dest, f'{vid}.onnx.json')
    fetch(voice['model'], raw)
    fetch(voice.get('config', voice['model'] + '.json'), config_path)
    digest = md5(raw)
    print(f'{vid}: md5 {digest}', flush=True)
    if voice.get('md5') and digest != voice['md5']:
        raise SystemExit(f'{vid}: md5 không khớp, model gốc đã đổi')
    with open(config_path, encoding='utf-8') as f:
        config = json.load(f)
    lang = voice.get('lang', 'vi')
    if not config['espeak']['voice'].startswith(lang):
        raise SystemExit(f'{vid}: model không phải ngôn ngữ {lang}')
    if lang == 'vi' and '1' not in config['phoneme_id_map']:
        raise SystemExit(f'{vid}: model tiếng Việt không có ký hiệu thanh điệu')

    if voice.get('pinyin'):
        _package_pinyin(voice, config, raw, dest, out_dir, work)
    else:
        _package_espeak(voice, config, raw, dest, out_dir)
    archive = os.path.join(out_dir, f'{name}.tar.bz2')
    with tarfile.open(archive, 'w:bz2') as tar:
        tar.add(dest, arcname=name)
    print('Xong', archive, flush=True)


def _package_pinyin(voice, config, raw, dest, out_dir, work):
    vid = voice['id']
    pinyin_model.make(raw, os.path.join(dest, f'{vid}.onnx'), {
        'model_type': 'vits', 'comment': 'pinyin', 'language': 'Chinese', 'jieba': '1',
        'add_blank': '0', 'n_speakers': str(config.get('num_speakers', 1)),
        'sample_rate': str(config['audio']['sample_rate']),
    })
    with open(os.path.join(dest, 'tokens.txt'), 'w', encoding='utf-8') as f:
        for symbol, ids in config['phoneme_id_map'].items():
            if symbol.strip():
                f.write(f'{symbol} {ids[0]}\n')
    lexicon = os.path.join(dest, 'lexicon.txt')
    make_lexicon.write(lexicon)
    melo = os.path.join(work, 'melo.tar.bz2')
    if not os.path.exists(melo):
        fetch(_MELO, melo)
    with tarfile.open(melo) as tar:
        for fst in ('date.fst', 'phone.fst', 'number.fst'):
            src = tar.extractfile(f'vits-melo-tts-zh_en/{fst}')
            with open(os.path.join(dest, fst), 'wb') as f:
                shutil.copyfileobj(src, f)
    with open(os.path.join(dest, 'MODEL_CARD'), 'w', encoding='utf-8') as f:
        f.write(voice['card'])
    web_dir = os.path.join(out_dir, 'web')
    os.makedirs(web_dir, exist_ok=True)
    shutil.copy(lexicon, os.path.join(web_dir, f'{vid}.lexicon.txt'))


def _package_espeak(voice, config, raw, dest, out_dir):
    vid = voice['id']
    config_path = os.path.join(dest, f'{vid}.onnx.json')
    model = onnx.load(raw)
    meta = {
        'model_type': 'vits', 'comment': 'piper', 'language': voice.get('language', 'Vietnamese'),
        # vi, vi-vn-x-central (giọng Trung) hoặc vi-vn-x-south (giọng Nam)
        'voice': config['espeak']['voice'],
        'has_espeak': '1', 'n_speakers': str(config.get('num_speakers', 1)),
        'sample_rate': str(config['audio']['sample_rate']),
    }
    del model.metadata_props[:]
    for key, value in meta.items():
        prop = model.metadata_props.add()
        prop.key, prop.value = key, value
    onnx.save(model, os.path.join(dest, f'{vid}.onnx'))

    with open(os.path.join(dest, 'tokens.txt'), 'w', encoding='utf-8') as f:
        f.write(tokens(config))
    with open(os.path.join(dest, 'MODEL_CARD'), 'w', encoding='utf-8') as f:
        f.write(voice['card'] + CARD_FOOTER)

    # Bản web: model gốc và cấu hình, workflow đưa lên nhánh web
    # (raw.githubusercontent.com cho phép CORS). Giọng trên Hugging Face thì web tải thẳng.
    if voice.get('web', True):
        _copy_web(raw, config_path, vid, out_dir)


def _copy_web(raw, config_path, vid, out_dir):
    web_dir = os.path.join(out_dir, 'web')
    os.makedirs(web_dir, exist_ok=True)
    shutil.copy(raw, os.path.join(web_dir, f'{vid}.onnx'))
    shutil.copy(config_path, os.path.join(web_dir, f'{vid}.onnx.json'))


def main():
    out_dir = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else 'build/offline_voices')
    os.makedirs(out_dir, exist_ok=True)
    work = os.path.join(out_dir, 'work')
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    for voice in VOICES:
        package(voice, out_dir, work)
    shutil.rmtree(work)


if __name__ == '__main__':
    main()
