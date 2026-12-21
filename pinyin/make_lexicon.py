"""Tạo lexicon chữ Hán -> âm tiết pinyin cho giọng Piper dùng phoneme_type "pinyin"
(zh_CN-chaowen). Mỗi âm tiết thành: thanh mẫu (hoặc Ø) + vận mẫu + thanh điệu (1-5) + "_"
(Piper chèn ký hiệu đệm sau mỗi âm tiết). Dữ liệu chữ/từ của pypinyin (giấy phép MIT).
Dùng: write(dest); hoặc python3 pinyin/make_lexicon.py <file ra>"""
import sys
from pypinyin import Style, lazy_pinyin
from pypinyin.constants import PHRASES_DICT, PINYIN_DICT

INITIALS = ['zh', 'ch', 'sh', 'b', 'p', 'm', 'f', 'd', 't', 'n', 'l', 'g', 'k', 'h', 'j',
            'q', 'x', 'r', 'z', 'c', 's', 'y', 'w']
FINALS = {'a', 'o', 'e', 'ai', 'ei', 'ao', 'ou', 'an', 'en', 'ang', 'eng', 'ong', 'i', 'ia',
          'ie', 'iao', 'iu', 'ian', 'in', 'iang', 'ing', 'iong', 'u', 'ua', 'uo', 'uai', 'ui',
          'uan', 'un', 'uang', 'ueng', 'v', 've', 'van', 'vn', 'er', 'ue'}


def syllable(s):
    """'hang2' -> ['h', 'ang', '2', '_']; None nếu không phải âm tiết pinyin hợp lệ."""
    if not s or s[-1] not in '12345':
        return None
    base, tone = s[:-1].replace('ü', 'v'), s[-1]
    ini = next((c for c in INITIALS if base.startswith(c) and base != c), '')
    fin = base[len(ini):]
    if fin not in FINALS:
        return None
    return [ini or 'Ø', fin, tone, '_']


# Âm đọc thường gặp nhất khi chữ đứng riêng (pypinyin để âm khác lên đầu)
OVERRIDES = {'长': 'chang2', '得': 'de5'}
PUNCT = '，。、？！：；'


def convert(word):
    if word in OVERRIDES:
        return syllable(OVERRIDES[word])
    out = []
    for s in lazy_pinyin(word, style=Style.TONE3, neutral_tone_with_five=True, v_to_u=False):
        p = syllable(s)
        if p is None:
            return None
        out += p
    return out


def write(dest):
    words = {chr(cp) for cp in PINYIN_DICT}
    words |= {w for w in PHRASES_DICT if 2 <= len(w) <= 6}
    n = 0
    with open(dest, 'w', encoding='utf-8') as f:
        for w in sorted(words):
            if not all('\u3400' <= c <= '\u9fff' for c in w):
                continue
            p = convert(w)
            if p:
                f.write(w + ' ' + ' '.join(p) + '\n'); n += 1
        # Dấu câu: Piper chèn "_" sau dấu câu như sau âm tiết
        for c in PUNCT:
            f.write(f'{c} {c} _\n')
    print(f'{n} mục -> {dest}')


if __name__ == '__main__':
    write(sys.argv[1])
