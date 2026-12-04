import csv
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

LABELS = ["egyptian", "gulf", "levantine", "msa"]

_TASHKEEL = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u0640]")


def normalize(text: str) -> str:
    text = _TASHKEEL.sub("", text)
    text = re.sub("[أإآ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("چ", "ك")
    return re.sub(r"\s+", " ", text).strip()


def load(path: str, with_groups: bool = False):
    """Read a TSV with text, label and (optionally) group columns.

    Rows with the same group are the same sentence written in different
    dialects. They must stay in the same CV fold, otherwise the model is
    tested on a sentence whose twins it trained on.
    """
    texts, labels, groups = [], [], []
    with open(path, encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f, delimiter="\t")):
            texts.append(row["text"])
            labels.append(row["label"])
            groups.append(row.get("group") or f"row{i}")
    if with_groups:
        return texts, labels, groups
    return texts, labels


def build() -> Pipeline:
    # Two kinds of features side by side:
    # - character n-grams inside word boundaries, which pick up prefixes and
    #   suffixes like هـ future (Egyptian), رح (Levantine), بـ verb prefix
    # - counts of hand-written dialect marker words (lexicon.py)
    # With ~100 sentences the n-grams alone mostly learn topic words, and the
    # markers are what keeps it stable. See README for the numbers.
    from .lexicon import MarkerFeatures  # avoid circular import

    features = FeatureUnion([
        ("chars", TfidfVectorizer(
            preprocessor=normalize,
            analyzer="char_wb",
            ngram_range=(2, 5),
            sublinear_tf=True,
        )),
        ("markers", Pipeline([("count", MarkerFeatures()), ("scale", StandardScaler())])),
    ])
    return Pipeline([
        ("features", features),
        ("clf", LogisticRegression(C=1, max_iter=5000)),
    ])
