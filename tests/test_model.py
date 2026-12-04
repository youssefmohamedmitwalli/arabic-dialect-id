import pytest

from dialect_id.lexicon import GROUPS, marker_counts
from dialect_id.model import LABELS, build, load, normalize


@pytest.fixture(scope="module")
def model():
    X, y = load("data/sentences.tsv")
    return build().fit(X, y)


def test_data_is_balanced_and_labelled():
    X, y, groups = load("data/sentences.tsv", with_groups=True)
    assert set(y) == set(LABELS)
    for label in LABELS:
        assert y.count(label) >= 25
    assert len(X) == len(groups)


def test_test_set_has_no_overlap_with_training():
    train, _ = load("data/sentences.tsv")
    test, _ = load("data/test.tsv")
    assert not {normalize(t) for t in train} & {normalize(t) for t in test}


def test_normalize():
    assert normalize("إمتى") == "امتي"
    assert normalize("چم") == "كم"


def test_marker_counts_shape_and_hits():
    row = marker_counts("عايز اعرف ازاي")
    assert len(row) == 2 * len(GROUPS)
    assert row[GROUPS.index("egyptian")] == 2


def test_prefix_markers_ignore_short_words():
    # "هو" starts with ه but shouldn't count as the Egyptian future prefix
    assert marker_counts("هو")[GROUPS.index("egyptian")] == 0


@pytest.mark.parametrize("text,label", [
    ("شلون اقدر اوصل للمطار", "gulf"),
    ("عايز اعرف الحساب كام", "egyptian"),
    ("بدي روح عالبيت هلق", "levantine"),
    ("يرجى إرسال المستندات المطلوبة", "msa"),
])
def test_obvious_sentences(model, text, label):
    assert model.predict([text])[0] == label


def test_held_out_accuracy_floor(model):
    Xt, yt = load("data/test.tsv")
    assert model.score(Xt, yt) >= 0.85
