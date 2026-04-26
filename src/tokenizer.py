import re
from functools import lru_cache
from typing import List, Optional, Tuple


UNITS_MASC = {
    1: "один", 2: "два", 3: "три", 4: "четыре", 5: "пять",
    6: "шесть", 7: "семь", 8: "восемь", 9: "девять",
}

UNITS_FEM = {
    1: "одна", 2: "две", 3: "три", 4: "четыре", 5: "пять",
    6: "шесть", 7: "семь", 8: "восемь", 9: "девять",
}

TEENS = {
    10: "десять", 11: "одиннадцать", 12: "двенадцать", 13: "тринадцать",
    14: "четырнадцать", 15: "пятнадцать", 16: "шестнадцать",
    17: "семнадцать", 18: "восемнадцать", 19: "девятнадцать",
}

TENS = {
    20: "двадцать", 30: "тридцать", 40: "сорок", 50: "пятьдесят",
    60: "шестьдесят", 70: "семьдесят", 80: "восемьдесят", 90: "девяносто",
}

HUNDREDS = {
    100: "сто", 200: "двести", 300: "триста", 400: "четыреста",
    500: "пятьсот", 600: "шестьсот", 700: "семьсот",
    800: "восемьсот", 900: "девятьсот",
}

THOUSAND_FORMS = {"тысяча", "тысячи", "тысяч"}


def norm_text(s: str) -> str:
    s = str(s).lower().strip().replace("ё", "е")
    s = re.sub(r"[^а-я\s]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def triplet_to_words(n: int, gender: str = "masc") -> List[str]:
    assert 1 <= n <= 999
    words: List[str] = []

    h = n // 100 * 100
    rest = n % 100

    if h:
        words.append(HUNDREDS[h])

    if rest == 0:
        return words

    if 10 <= rest <= 19:
        words.append(TEENS[rest])
        return words

    t = rest // 10 * 10
    u = rest % 10

    if t:
        words.append(TENS[t])

    if u:
        units = UNITS_FEM if gender == "fem" else UNITS_MASC
        words.append(units[u])

    return words


def thousand_form(high: int) -> str:
    assert 1 <= high <= 999
    last_two = high % 100
    last = high % 10

    if 11 <= last_two <= 14:
        return "тысяч"
    if last == 1:
        return "тысяча"
    if 2 <= last <= 4:
        return "тысячи"
    return "тысяч"


@lru_cache(maxsize=None)
def number_to_words_ru(n: int) -> str:
    n = int(n)
    assert 1000 <= n <= 999_999

    high = n // 1000
    low = n % 1000

    words: List[str] = []
    words.extend(triplet_to_words(high, gender="fem"))
    words.append(thousand_form(high))

    if low > 0:
        words.extend(triplet_to_words(low, gender="masc"))

    return " ".join(words)


def _build_triplet_reverse():
    rev = {"": 0}
    for n in range(1, 1000):
        rev[" ".join(triplet_to_words(n, "masc"))] = n
        rev[" ".join(triplet_to_words(n, "fem"))] = n
    return rev


REV_TRIPLET = _build_triplet_reverse()


def parse_triplet(words: List[str]) -> Optional[int]:
    return REV_TRIPLET.get(norm_text(" ".join(words)), None)


def parse_number_words_ru(text: str) -> Optional[int]:
    text = norm_text(text)
    if not text:
        return None

    words = text.split()
    tpos = [i for i, w in enumerate(words) if w in THOUSAND_FORMS]

    if len(tpos) != 1:
        return None

    t = tpos[0]
    high_words = words[:t]
    low_words = words[t + 1:]

    high = parse_triplet(high_words)
    if high is None or high < 1:
        return None

    low = 0
    if low_words:
        low = parse_triplet(low_words)
        if low is None:
            return None

    n = high * 1000 + low
    if 1000 <= n <= 999_999:
        return n

    return None


class WordTokenizer:
    def __init__(self):
        vocab = set()
        for n in range(1000, 1_000_000):
            vocab.update(number_to_words_ru(n).split())

        self.blank = "<blank>"
        self.id2tok = [self.blank] + sorted(vocab)
        self.tok2id = {t: i for i, t in enumerate(self.id2tok)}
        self.blank_id = 0

    @property
    def vocab_size(self) -> int:
        return len(self.id2tok)

    def encode(self, text: str) -> List[int]:
        return [self.tok2id[w] for w in norm_text(text).split()]

    def decode_ctc_ids(self, ids: List[int]) -> str:
        out: List[str] = []
        prev = None
        for x in ids:
            x = int(x)
            if x == self.blank_id:
                prev = x
                continue
            if x == prev:
                prev = x
                continue
            out.append(self.id2tok[x])
            prev = x
        return " ".join(out)

    def number_to_token_ids(self, n: int) -> Tuple[int, ...]:
        return tuple(self.encode(number_to_words_ru(int(n))))
