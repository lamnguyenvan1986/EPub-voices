# EPub-voices

Giọng đọc offline tiếng Việt (Piper, chạy bằng sherpa-onnx) cho app LibriAudio.
Repo này để công khai để app tải giọng không cần đăng nhập; code app nằm ở repo khác.

- `package.py`: tải model gốc (9 giọng nữ trên Hugging Face chọn từ PiperHub, và gói `vi_VN-csa-medium`: model CSA Voice v3 của CakeByVPBank, giấy phép MIT, 5 người đọc trong một file, app chọn người đọc bằng sid; 8 gói giọng ngôn ngữ khác bản mới của rhasspy/piper-voices: Mike, Sam, LJSpeech (Anh Mỹ), Kerstin (Đức), UPMC 2 người đọc (Pháp), Sharvard 2 người đọc (Tây Ban Nha), Cadu (Bồ Đào Nha), Natasha (Nga); chỉ giọng có giấy phép cho phép phân phối), kiểm tra md5, đóng gói thành `vits-piper-<id>.tar.bz2` (không kèm espeak-ng-data). Ngày 2026-12-21 đã bỏ NGHI-TTS, InfoRe, Misuka, TT, Mwe, NH vì không có giấy phép; workflow xoá luôn gói cũ của chúng khỏi bản phát hành.
- `.github/workflows/offline_voices.yml`: chạy `package.py` khi sửa script hoặc chạy tay, rồi
  - đưa gói lên bản phát hành [`tts-voices`](https://github.com/lamnguyenvan1986/EPub-voices/releases/tag/tts-voices) (app mobile tải ở đây),
  - đưa model gốc `.onnx` + `.onnx.json` lên nhánh `web` (bản web tải qua raw.githubusercontent.com, có CORS). Giọng lấy từ Hugging Face (`'web': False`) không đưa lên đây, bản web tải thẳng từ Hugging Face. Hiện không còn giọng nào cần nhánh này, nhánh chỉ còn README.

Nguồn và giấy phép của từng giọng ghi trong file `MODEL_CARD` trong mỗi gói.
Danh sách giọng phải khớp `offlineViVoices` trong `lib/services/neural_tts/offline_voices.dart` của app.
- `samples/make_samples.py` + `.github/workflows/voice_samples.yml`: đọc một câu bằng từng giọng có sẵn của app (`samples/voices.json`, cả giọng tiếng Việt và ngôn ngữ khác), lưu thành MP3 khoảng 25 KB và đưa lên nhánh `samples`. App phát file `https://raw.githubusercontent.com/lamnguyenvan1986/EPub-voices/samples/<id>.mp3` khi bấm "Nghe thử" trên giọng chưa tải. Thêm giọng trong app thì thêm dòng vào `samples/voices.json`.
- `int8/quantize_web.py` + `.github/workflows/web_int8.yml`: nén int8 model của từng giọng trong `samples/voices.json` (nhỏ hơn khoảng 3 lần, chạy nhanh hơn khoảng 20% trên onnxruntime-web 1.31, đỡ nóng máy) và đưa lên nhánh `web-int8`. Bản web của app tải `https://raw.githubusercontent.com/lamnguyenvan1986/EPub-voices/web-int8/<id>.onnx` trước, không có thì tải model gốc. Giọng nén lỗi (audio lệch quá 10% so với bản gốc) bị bỏ qua.
- `lexicons/`: giấy phép (GPL-3.0-or-later, vì phiên âm sinh bằng espeak-ng) và nguồn của các file lexicon ở bản phát hành [`tts-lexicons`](https://github.com/lamnguyenvan1986/EPub-voices/releases/tag/tts-lexicons) (giọng ngôn ngữ khác và tiếng Trung). Ghi chú của bản phát hành đó lấy từ `lexicons/RELEASE_NOTES.md` (sửa tay trên GitHub). Xem `lexicons/README.md`.
