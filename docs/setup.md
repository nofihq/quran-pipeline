# Setup

## 1. Programs

On Ubuntu:

```bash
sudo apt install python3.12 python3.12-venv ffmpeg xvfb
```

Install [Google Chrome](https://www.google.com/chrome/) and the NVIDIA driver too. Chrome
reads the list of accounts you follow and does the posting. Xvfb gives it an invisible
screen, so no window opens while you work.

## 2. Everything else

```bash
python3 scripts/setup.py
```

This checks the computer, makes two Python environments (`.venv` for the subtitle engine,
`.venv-flow` for the rest), downloads the models and checks each file's checksum. At the end
it says "Ready", or lists what is missing and how to fix it. You can run it again at any
time: it only does what is left, and continues a download that stopped.

To look without changing anything:

```bash
python3 scripts/setup.py --check
```

If you already have the models on this computer, `--models-from FOLDER` checks and links them.

### Models

About 8 GB. Exact versions and checksums are in [config/models.json](../config/models.json).

| Model | Used for | Licence |
| --- | --- | --- |
| [Muaalem v3.2](https://huggingface.co/obadx/muaalem-model-v3_2) | hearing the sounds of the Quran | MIT at the pinned version; newer versions differ |
| [Quran phoneme w2v-BERT](https://huggingface.co/uabbas79/quran-phoneme-w2v-bert) | a second opinion | MIT |
| [Tilawa](https://github.com/yazinsai/tilawa) | finding the passage | MIT |
| [quran-asr-small](https://huggingface.co/Abdou/quran-asr-small) | repeated and skipped words | MIT |
| [ECAPA voice model](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | telling reciters apart | Apache 2.0 |
| [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) | matching backgrounds by look | none stated on its page |
| `quranpipeline-aligner` (two files) | confirming unclear words; cutting the English where the Arabic is cut | **not published yet** |

The last row was made by this project. Until it is published, setup ends with "Not ready" and
the flow does not sort anything:

- `translation-owners.json` is needed for every video.
- `wise-v1-50.pt` is needed when a word in a recording is unclear.

If someone gives you the files, put them in `models/quranpipeline-aligner/` and run setup
again to check them.

Setup also builds a table of the sounds of every ayah, which takes some minutes once. The
on-screen text reader downloads its own small model on first use.

## 3. Your accounts

Your own choices go in two files that git ignores. The defaults stay untouched.

**Either** let it use everyone you follow on TikTok. Create `config/flow.local.json`:

```json
{
  "timezone": "Europe/London",
  "tiktok_self": "your_tiktok_name"
}
```

Then sign in once. A normal Chrome window opens; sign in and close it.

```bash
.venv-flow/bin/python scripts/flow/run.py login tiktok
```

**Or** list accounts by hand, with no sign-in. Create `config/tracked_accounts.local.json`:

```json
{
  "tiktok": [
    {"account": "some_account", "flow": true},
    {"account": "one_reciter_only", "flow": true, "reciter": "Name", "reciter_mapping": "verified"}
  ]
}
```

`"flow": true` is needed; without it the entry is ignored. The second form says every
recitation on that account is by that reciter.

You can do both. Your sign-ins stay in `data/browser-profiles/`, which git ignores.

## 4. First run

```bash
.venv-flow/bin/python scripts/flow/run.py tick
```

The first run has a backlog to work through, so it takes the longest. To see where things are:

```bash
.venv-flow/bin/python scripts/flow/run.py status
```

Next: [running it unattended](running.md), or [changing settings](settings.md).

## Only the subtitle engine

To subtitle one recording without the rest:

```bash
.venv/bin/python scripts/v2/engine.py recording.mp4 --out my-job
```

`my-job/job.json` says `pass` or `hold`. The subtitles are in `my-job/subtitles.ass`.
