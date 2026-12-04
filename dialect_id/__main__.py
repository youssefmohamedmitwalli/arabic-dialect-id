"""
python -m dialect_id eval              # grouped 5-fold CV + held-out test
python -m dialect_id train             # fit on all data, save model.joblib
python -m dialect_id predict "نص"      # predict one or more sentences
"""
import argparse
import sys

import joblib
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold, cross_val_predict

from .model import LABELS, build, load

DATA = "data/sentences.tsv"
TEST = "data/test.tsv"
MODEL = "model.joblib"


def report(y, pred):
    print(classification_report(y, pred, labels=LABELS, digits=2, zero_division=0))
    print("confusion matrix (rows = true, cols = predicted)")
    print("            " + " ".join(f"{l[:5]:>6}" for l in LABELS))
    for label, row in zip(LABELS, confusion_matrix(y, pred, labels=LABELS)):
        print(f"{label:<11} " + " ".join(f"{n:>6}" for n in row))


def evaluate(args):
    X, y, groups = load(args.data, with_groups=True)
    pred = cross_val_predict(build(), X, y, cv=GroupKFold(n_splits=5), groups=groups)
    print(f"== {len(X)} training sentences, grouped 5-fold CV ==\n")
    report(y, pred)

    Xt, yt = load(args.test)
    test_pred = build().fit(X, y).predict(Xt)
    print(f"\n== held-out test set, {len(Xt)} sentences ==\n")
    report(yt, test_pred)

    if args.show_errors:
        print("\nmistakes (CV):")
        for text, t, p in zip(X, y, pred):
            if t != p:
                print(f"  [{t} -> {p}] {text}")
        print("mistakes (test):")
        for text, t, p in zip(Xt, yt, test_pred):
            if t != p:
                print(f"  [{t} -> {p}] {text}")


def train(args):
    X, y = load(args.data)
    model = build().fit(X, y)
    joblib.dump(model, args.out)
    print(f"saved {args.out}")


def predict(args):
    try:
        model = joblib.load(args.model)
    except FileNotFoundError:
        X, y = load(DATA)
        model = build().fit(X, y)
    for text in args.text:
        probs = model.predict_proba([text])[0]
        ranked = sorted(zip(model.classes_, probs), key=lambda x: -x[1])
        top = ", ".join(f"{c} {p:.2f}" for c, p in ranked[:2])
        print(f"{ranked[0][0]:<10} ({top})  {text}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="dialect_id")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("eval")
    e.add_argument("--data", default=DATA)
    e.add_argument("--test", default=TEST)
    e.add_argument("--show-errors", action="store_true")
    e.set_defaults(func=evaluate)

    t = sub.add_parser("train")
    t.add_argument("--data", default=DATA)
    t.add_argument("--out", default=MODEL)
    t.set_defaults(func=train)

    pr = sub.add_parser("predict")
    pr.add_argument("text", nargs="+")
    pr.add_argument("--model", default=MODEL)
    pr.set_defaults(func=predict)

    args = p.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
