"""Tạo bản nén int8 của model giọng offline cho bản web của LibriAudio.

Bản web chạy model Piper bằng onnxruntime-web trên CPU của điện thoại, tốn pin và
làm máy nóng khi nghe lâu. Bản nén int8 (quantize_dynamic, trọng số 8 bit) nhỏ hơn
khoảng 3 lần (64 -> 19 MB) và chạy nhanh hơn khoảng 20% với onnxruntime-web 1.31.
Workflow web_int8.yml chạy script rồi đưa file lên nhánh "web-int8":
  https://raw.githubusercontent.com/lamnguyenvan1986/EPub-voices/web-int8/<id>.onnx
App web tải file này trước, không có (404) thì tải model gốc như cũ. File .onnx.json
vẫn lấy ở chỗ cũ.

Danh sách giọng lấy từ samples/voices.json (cùng danh sách với file nghe thử).
Mỗi model nén xong được chạy thử: phải ra audio dài gần bằng model gốc, không thì bỏ.

Cách chạy: python3 int8/quantize_web.py <thư mục ra> [id ...]
Cần: pip install onnxruntime onnx numpy
"""

import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parent.parent


def download(url: str, dest: Path) -> None:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(dest, 'wb') as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            return
        except Exception as e:  # mạng chập chờn: thử lại
            print(f'  lỗi tải ({e}), thử lại', flush=True)
    raise RuntimeError(f'không tải được {url}')


def run(model: Path) -> int:
    """Số mẫu audio model tạo ra cho một chuỗi phoneme cố định (không nhiễu)."""
    sess = ort.InferenceSession(str(model), providers=['CPUExecutionProvider'])
    ids = [1, 0] + [v for i in range(60) for v in (20 + i % 30, 0)] + [2]
    feeds = {
        'input': np.array([ids], dtype=np.int64),
        'input_lengths': np.array([len(ids)], dtype=np.int64),
        'scales': np.array([0.0, 1.0, 0.0], dtype=np.float32),
    }
    if any(i.name == 'sid' for i in sess.get_inputs()):
        feeds['sid'] = np.array([0], dtype=np.int64)
    return sess.run(None, feeds)[0].size


def convert(voice: dict, work: Path, out: Path) -> None:
    archive = work / 'voice.tar.bz2'
    download(voice['url'], archive)
    with tarfile.open(archive) as tar:
        model = next(m for m in tar.getmembers() if m.name.endswith('.onnx'))
        tar.extract(model, work, filter='data')
    archive.unlink()
    source = work / model.name
    target = work / 'int8.onnx'
    quantize_dynamic(str(source), str(target), weight_type=QuantType.QUInt8)
    original, quantized = run(source), run(target)
    ratio = quantized / original
    print(f'  {source.stat().st_size >> 20} MB -> {target.stat().st_size >> 20} MB, '
          f'độ dài audio {ratio:.2f}', flush=True)
    if not 0.9 < ratio < 1.1:
        raise RuntimeError('audio bản nén khác bản gốc quá nhiều')
    shutil.move(target, out / f"{voice['id']}.onnx")


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[2:])
    voices = json.loads((ROOT / 'samples' / 'voices.json').read_text())
    failed = []
    for voice in voices:
        if only and voice['id'] not in only:
            continue
        print(voice['id'], flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            try:
                convert(voice, Path(tmp), out)
            except Exception as e:
                print(f'  BỎ QUA: {e}', flush=True)
                failed.append(voice['id'])
    if failed:
        # Giọng lỗi không có bản nén: app web tự dùng model gốc
        print('Không nén được:', ', '.join(failed))


if __name__ == '__main__':
    main()
