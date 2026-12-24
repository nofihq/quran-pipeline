# What the licence covers

This project's own code, and the changes it made to the model below, are under the
[MIT licence](LICENSE). These parts belong to others and keep their own terms:

| Part | From | Terms |
| --- | --- | --- |
| `scripts/lib/muaalem/configuration_multi_level_ctc.py`, `modeling_multi_level_ctc.py` | [Quran Muaalem](https://github.com/obadx/quran-muaalem), pinned in `provenance.json` | MIT, Copyright (c) 2025 Abdullah |
| `wise-v1-50.pt` (a release download) | [Tilawa v0.2.0](https://github.com/yazinsai/tilawa), trained further here on recitations from Quran.com | MIT, Copyright (c) 2026 yazinsai |
| Arabic text in `models/quran-corpus/` | Quran.com | Do not change the text |
| `tools/quran-phonetics/deps/quran_transcript/` | [Tanzil](https://tanzil.net) text, in the quran-transcript package | [Its notice](tools/quran-phonetics/deps/quran_transcript-0.6.1.dist-info/licenses/LICENSE) |
| English in `models/quran-corpus/`, and its words in `translation-owners.json` (a release download) | Saheeh International; Fadel Soliman, Bridges; T. Usmani; fetched from Quran.com | Belong to their translators and publishers. **The MIT licence does not cover them** |
| Fonts | see [their notice](assets/fonts/licenses/NOTICE.txt) | Each has its own licence |

The other models and the Python packages are downloaded from their makers by `scripts/setup.py`,
under the terms their makers set.

The permission and warranty text in [LICENSE](LICENSE) is the MIT text that also applies to the
two MIT parts above, with their own copyright lines.
