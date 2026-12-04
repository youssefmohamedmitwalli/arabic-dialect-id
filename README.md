# arabic-dialect-id

A small classifier that tells Gulf, Egyptian, Levantine and MSA Arabic apart, plus notes on what I got wrong while evaluating it.

I needed this for [Flowra](https://github.com/youssefmohamedmitwalli/flowra-ai-receptionist): if a customer writes in Egyptian, the bot should answer in Egyptian, not in Gulf. The rule-based checker in [arabic-llm-eval](https://github.com/youssefmohamedmitwalli/arabic-llm-eval) does this with a word list. This repo asks if a trained model does better.

```bash
pip install -r requirements.txt
python -m dialect_id eval --show-errors
python -m dialect_id predict "شلون اقدر اوصل للمطار" "عايز اعرف الحساب كام"
pytest
```

```
gulf       (gulf 0.98, levantine 0.01)  شلون اقدر اوصل للمطار
egyptian   (egyptian 0.97, msa 0.02)  عايز اعرف الحساب كام
```

## Data

- `data/sentences.tsv`: 111 sentences I wrote, about 28 per dialect. Most Egyptian, Levantine and MSA rows are the *same sentence* in each dialect (the `group` column links them), so the model can't cheat by learning topics.
- `data/test.tsv`: 40 different sentences, 10 per dialect, written separately and only used for the final check.

I speak Egyptian and Gulf Arabic. Levantine is the one I know least, so those rows are the most likely to have mistakes. Corrections are welcome.

This is far too small for real use. For that you'd train on a real corpus like MADAR or the NADI shared-task data. The point here was to learn how to evaluate properly on small data.

## Results

| Model | Normal 5-fold CV | Grouped 5-fold CV | Held-out test |
|---|---|---|---|
| word unigrams + logistic regression | 0.38 | 0.47 | 0.95 |
| char n-grams (2–5) + LR | 0.39 | 0.52 | 1.00 |
| marker lexicon only | 0.88 | 0.89 | 0.95 |
| **char n-grams + markers (final)** | 0.88 | **0.89** | **0.95** |

### What went wrong first

My first run said **39%** accuracy. The cause wasn't the model, it was the split. With normal cross validation, when the Egyptian «انا تعبان خالص ومش قادر اذاكر» is in the test fold, its Levantine and MSA twins are still in training. They share words like تعبان and اذاكر, so the model gets pulled toward the wrong dialect. Putting all versions of a sentence in the same fold (`GroupKFold`) fixes the leak.

The n-gram models still jump from ~0.5 in grouped CV to 0.95–1.0 on the test set. With ~100 sentences a model like that mostly memorizes words, and the score depends on how close the test set happens to be to the training set. I don't trust either number.

The marker lexicon (`lexicon.py`: words like شلون، وايد، دلوقتي، هلق، سوف, plus prefixes like the Egyptian future هـ) stays around 0.9 on every split, which is why it's in the final model. One caveat: I wrote the list after reading the training sentences, so its numbers are probably a bit optimistic.

### Where it fails

```
[gulf -> msa]       وين حطيت مفاتيح السيارة
[levantine -> gulf] كيف الشغل معك هالايام
```

- Sentences with no clear dialect word fall back to MSA.
- Gulf and Levantine share a lot (وين، ليش، شو، هال-), which explains most of the Gulf/Levantine confusion.

## Files

| File | |
|---|---|
| `dialect_id/model.py` | normalization, data loading, the pipeline |
| `dialect_id/lexicon.py` | marker words per dialect and the feature transformer |
| `dialect_id/__main__.py` | `eval`, `train`, `predict` commands |
| `tests/` | data checks, feature checks, accuracy floor on the test set |

## Next

- [ ] Train and test on MADAR's city-level dialects
- [ ] Add Iraqi and Maghrebi
- [ ] Use it inside arabic-llm-eval in place of the plain word list
