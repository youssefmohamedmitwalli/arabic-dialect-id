"""Hand-written dialect markers, used as extra features next to the n-grams.

Each entry is a word (normalized: ة->ه, ى->ي, أ/إ/آ->ا) or a prefix ending
in "-" that marks a dialect. The model learns how much to trust each group,
so the lists don't have to be perfect.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .model import normalize

MARKERS = {
    "gulf": [
        "شلون", "وش", "ابي", "ابغي", "ابغا", "ابغى", "تبي", "تبون", "تبغي", "ابيها",
        "وايد", "الحين", "هالحين", "باكر", "مب", "حياك", "تامر", "عيل", "ترا",
        "الياي", "ريال", "يعطيك", "عساك", "اسوي", "قاعد", "زين",
        "هال-",
    ],
    "egyptian": [
        "عايز", "عاوز", "عاوزين", "عايزين", "ازاي", "دلوقتي", "كده", "بتاع",
        "بتاعك", "اوي", "فين", "امتي", "ده", "دي", "مش", "ايه", "ليه", "النهارده",
        "بكره", "حضرتك", "اهو", "خالص", "مفيش", "احنا", "بص", "باظ", "لسه",
        "معاد", "امبارح", "بكام", "قالي",
        "هن-", "هت-", "هق-",
    ],
    "levantine": [
        "بدي", "بدك", "بدنا", "بدكن", "هلق", "كتير", "منيح", "هيك", "لسا", "شو",
        "هيدا", "هيدي", "هون", "تبعك", "قديش", "رح", "عم", "فيك",
        "يسلمو", "ناطرك", "عجقه", "هيني", "تعا", "لانو", "بكرا", "مبارح", "خلص",
        "عال-",
    ],
    "msa": [
        "سوف", "الذي", "التي", "لماذا", "ماذا", "ليس", "يمكنك", "يمكنني", "نود",
        "اود", "هل", "لدي", "لدينا", "لقد", "لن", "توجد", "جدا", "الان", "متي",
        "نرغب", "سنلتقي", "ستنتهي", "يرجي", "القادمه", "الغد", "انتظارك",
        "ست-", "سن-", "لت-",
    ],
}
GROUPS = list(MARKERS)


def marker_counts(text: str) -> list[float]:
    words = normalize(text).split()
    row = []
    for g in GROUPS:
        n = 0
        for m in MARKERS[g]:
            if m.endswith("-"):
                p = m[:-1]
                # prefix only counts on longer words, so "هن" doesn't match "هنا"
                n += sum(1 for w in words if w.startswith(p) and len(w) > len(p) + 2)
            else:
                n += words.count(m)
        row.append(n)
    total = sum(row) or 1
    return row + [x / total for x in row]


class MarkerFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([marker_counts(t) for t in X], dtype=float)
