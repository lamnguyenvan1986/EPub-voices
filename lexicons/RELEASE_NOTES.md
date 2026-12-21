Lexicon (từ điển chữ -> âm vị) cho giọng Piper offline của LibriAudio, dùng với sherpa-onnx 2.x (không còn espeak-ng).

Mỗi file: một dòng `từ || âm_vị_1 âm_vị_2 ...`, âm vị theo bộ `tokens.txt` của giọng Piper tương ứng.

| File | Ngôn ngữ |
|---|---|
| lexicon-ru.txt | Nga |
| lexicon-de.txt | Đức |
| lexicon-fr.txt | Pháp |
| lexicon-es.txt | Tây Ban Nha |
| lexicon-it.txt | Ý |
| lexicon-pt.txt | Bồ Đào Nha (Brazil) |
| lexicon-pl.txt | Ba Lan |
| lexicon-tr.txt | Thổ Nhĩ Kỳ |
| lexicon-id.txt | Indonesia |
| lexicon-en.txt | Anh (Mỹ) |
| lexicon-zh.txt | Trung (Quan thoại), cho giọng huayan. Định dạng `ký_tự âm_vị...` (không có `\|\|`), mỗi âm vị được xen `_` (pad) như giọng Piper huấn luyện |

Giấy phép: **GPL-3.0-or-later** (toàn văn: https://github.com/lamnguyenvan1986/EPub-voices/blob/main/lexicons/LICENSE).
- Phiên âm sinh bằng espeak-ng (GPL-3.0-or-later), chạy ngoài app một lần. Mã nguồn espeak-ng: https://github.com/espeak-ng/espeak-ng
- Dạng nguồn để sửa của dữ liệu là chính các file .txt này (văn bản thuần).
- Danh sách từ: FrequencyWords (hermitdave, https://github.com/hermitdave/FrequencyWords), dựa trên phụ đề OpenSubtitles, CC-BY-SA-4.0.
- lexicon-zh.txt: phiên âm từng chữ GB2312 (6.763 chữ) bằng espeak-ng với dữ liệu espeak đi kèm giọng huayan. Không dùng danh sách tần suất.
- Chi tiết: https://github.com/lamnguyenvan1986/EPub-voices/blob/main/lexicons/README.md
