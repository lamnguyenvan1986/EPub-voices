"""Tạo file nghe thử (MP3 ngắn) cho từng giọng offline có sẵn của LibriAudio.

App phát file này khi người dùng bấm "Nghe thử" trên một giọng chưa tải, để nghe
giọng trước khi tải cả model (khoảng 64 MB). Workflow voice_samples.yml chạy script
rồi đưa file lên nhánh "samples":
  https://raw.githubusercontent.com/lamnguyenvan1986/EPub-voices/samples/<id>.mp3

voices.json là danh sách giọng của app (id, link gói sherpa-onnx, ngôn ngữ, câu đọc
thử), lấy từ lib/services/neural_tts/offline_voices.dart của repo app. Thêm giọng
trong app thì thêm dòng vào đây.

Cách chạy: python3 make_samples.py <thư mục ra> [id ...]
Cần: pip install sherpa-onnx==2.0.4 imageio-ffmpeg numpy

Từ sherpa-onnx 2.0 không còn espeak-ng: mỗi giọng đọc bằng lexicon (trường "lexicon"
trong voices.json), giọng tiếng Việt và tiếng Anh Mỹ thêm luật TN ("tn"). Giọng có
"lexicon": null (tiếng Anh Anh) được bỏ qua, app cũng ẩn các giọng này.
"""

import json
import subprocess
import time
import sys
import tarfile
import tempfile
import urllib.request
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import sherpa_onnx

HERE = Path(__file__).resolve().parent

# Câu dài hơn câu nghe thử trong app một chút để nghe rõ ngữ điệu
VI_TEXT = ('Xin chào, đây là giọng đọc sách của bạn. '
           'Chúc bạn có những giờ phút nghe sách thật thú vị.')


def download(url: str, dest: Path) -> None:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(dest, 'wb') as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            return
        except Exception as e:  # mạng chập chờn hoặc gói đang được đưa lên lại: chờ rồi thử
            print(f'  lỗi tải ({e}), thử lại', flush=True)
            time.sleep(30 * (attempt + 1))
    raise RuntimeError(f'không tải được {url}')


def synthesize(voice: dict, work: Path) -> tuple[np.ndarray, int]:
    voice_dir = work / 'voice'
    voice_dir.mkdir()
    archive = work / 'voice.tar.bz2'
    download(voice['url'], archive)
    with tarfile.open(archive) as tar:
        tar.extractall(voice_dir, filter='data')
    archive.unlink()
    folder = next(p for p in voice_dir.iterdir() if p.is_dir())
    model = folder / f"{voice['id']}.onnx"
    if not model.exists():
        model = next(folder.glob('*.onnx'))

    lexicon = work / 'lexicon.txt'
    rule_fsts = ''
    noise = {}
    if voice.get('bundled'):
        # Giọng pinyin (Chaowen): lexicon và luật đọc số nằm trong gói
        lexicon = folder / 'lexicon.txt'
        rule_fsts = ','.join(str(folder / f) for f in ('date.fst', 'phone.fst', 'number.fst'))
        noise = {'noise_scale': 0.5, 'noise_scale_w': 0.333}
    else:
        download(voice['lexicon'], lexicon)
    if voice.get('tn'):
        tn_dir = work / 'tn'
        tn_dir.mkdir()
        tn_archive = work / 'tn.tar.bz2'
        download(voice['tn']['url'], tn_archive)
        with tarfile.open(tn_archive) as tar:
            tar.extractall(tn_dir, filter='data')
        rule_fsts = str(tn_dir / voice['tn']['path'])

    config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(model),
                tokens=str(folder / 'tokens.txt'),
                lexicon=str(lexicon),
                **noise,
            ),
            num_threads=2,
        ),
        rule_fsts=rule_fsts,
    )
    tts = sherpa_onnx.OfflineTts(config)
    text = VI_TEXT if voice['language'] == 'vi' else voice['text']
    # Model nhiều người đọc (CSA): "sid" chọn người đọc, "length_scale" là tốc độ khuyên dùng
    audio = tts.generate(text, sid=voice.get('sid', 0),
                         speed=1.0 / voice.get('length_scale', 1.0))
    return np.asarray(audio.samples, dtype=np.float32), audio.sample_rate


def write_mp3(samples: np.ndarray, rate: int, wav: Path, mp3: Path) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype('<i2')
    with wave.open(str(wav), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-i', str(wav),
         '-ac', '1', '-ar', '22050', '-b:a', '48k', str(mp3)],
        check=True)


def make_one(voice_id: str, out: Path) -> None:
    voice = next(v for v in load_voices() if v['id'] == voice_id)
    with tempfile.TemporaryDirectory() as tmp:
        samples, rate = synthesize(voice, Path(tmp))
        write_mp3(samples, rate, Path(tmp) / 'a.wav', out / f'{voice_id}.mp3')


def load_voices() -> list[dict]:
    return json.loads((HERE / 'voices.json').read_text(encoding='utf-8'))


def main() -> None:
    if sys.argv[1:2] == ['--one']:
        make_one(sys.argv[2], Path(sys.argv[3]))
        return
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'build/samples').resolve()
    only = set(sys.argv[2:])
    out.mkdir(parents=True, exist_ok=True)
    voices = load_voices()
    failed = []
    for voice in voices:
        if only and voice['id'] not in only:
            continue
        if not voice.get('lexicon') and not voice.get('bundled'):
            print(f"{voice['id']}: bỏ qua, chưa có lexicon", flush=True)
            continue
        print(f"{voice['id']}", flush=True)
        # Mỗi giọng một tiến trình để một lỗi không kéo theo các giọng sau.
        result = subprocess.run(
            [sys.executable, '-I', __file__, '--one', voice['id'], str(out)])
        if result.returncode != 0:
            print('  LỖI', flush=True)
            failed.append(voice['id'])
    if failed:
        sys.exit(f'Không tạo được: {", ".join(failed)}')


if __name__ == '__main__':
    main()
