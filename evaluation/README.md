# Engine tests on real recordings

The unit tests in `test/` run anywhere. These need the graphics card, the models and recordings of
your own, which are not in git (`incoming/`).

| File | What it does |
| --- | --- |
| `battery.py` | Regression and safety run over real videos, damaged copies and speech that is no Quran |
| `soak.py` | One long run in random order, with broken files mixed in |
| `engine_suite.py`, `synthetic/` | Built clips with known timings, and how the engine scores on them |
| `repeat_edit.py`, `verse_skip_repeat.py` | Cut out or double a phrase or a verse: it must be hidden or shown accordingly |
| `render_fit_check.py` | Measures the drawn subtitles |
| `witness_check.py`, `listen.py`, `gemini_listen.py` | A second listener for clips nobody has labelled |
| `train_caption_judge.py` | Trains and tests the judge for text laid over a video |

Generated subtitles are never ground truth. Only hand-checked data belongs in `benchmarks/`.
