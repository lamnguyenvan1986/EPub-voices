# Lexicon cho giọng Piper offline (release `tts-lexicons`)

Các file `lexicon-<mã>.txt` ở bản phát hành [`tts-lexicons`](https://github.com/lamnguyenvan1986/EPub-voices/releases/tag/tts-lexicons) là từ điển chữ -> âm vị cho giọng Piper offline của app LibriAudio, dùng với sherpa-onnx 2.x (thư viện này không còn espeak-ng).

## Giấy phép: GPL-3.0-or-later

Phiên âm trong các file được sinh bằng [espeak-ng](https://github.com/espeak-ng/espeak-ng) (GPL-3.0-or-later), chạy ngoài app một lần. Để tránh mọi tranh cãi về tác phẩm phái sinh, **các file lexicon được phát hành theo GPL-3.0-or-later** (toàn văn ở [LICENSE](LICENSE)). Bạn được dùng, sửa và phân phối lại theo GPL.

- Mã nguồn của chương trình sinh phiên âm: https://github.com/espeak-ng/espeak-ng
- Dạng nguồn để sửa của dữ liệu: chính các file `.txt` (văn bản thuần, mỗi dòng `từ || âm_vị_1 âm_vị_2 ...`).
- Danh sách từ (trừ `lexicon-zh.txt`): [FrequencyWords](https://github.com/hermitdave/FrequencyWords) của Hermit Dave, dựa trên phụ đề OpenSubtitles, giấy phép CC-BY-SA-4.0 (tương thích một chiều sang GPL-3.0).
- `lexicon-zh.txt`: phiên âm từng chữ GB2312 (6.763 chữ) bằng espeak-ng với dữ liệu espeak đi kèm giọng huayan, mỗi âm vị xen `_` (token đệm).

App LibriAudio chỉ tải các file này lúc chạy như dữ liệu và đọc chúng qua sherpa-onnx, không gộp vào mã của app, nên giấy phép GPL của dữ liệu không áp lên app.

Lexicon tiếng Việt (`lexicon-vi.txt`) và tiếng Anh Mỹ (`lexicon-en-us.txt`) app tải thẳng từ bản phát hành `tts-models` của [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), không nằm ở đây.
