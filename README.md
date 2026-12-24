# Quran Pipeline

Takes Quran recitations from the TikTok accounts you follow, works out which verses are
being recited, and makes calm videos with matching Arabic and English subtitles. If you
want, it also posts them to TikTok, Instagram and YouTube.

It runs on your own computer, with your own accounts. There is no server and nothing to pay.

```mermaid
flowchart TD
    A[TikTok accounts you follow] --> B[Download new posts]
    S[Pexels and Pixabay<br>optional] --> B
    B --> C{Is it a recitation?}
    C -- yes, and certain --> D[Recitation library]
    C -- yes, but not certain --> E[review folder<br>never used in a video]
    C -- no, clean scenery --> F[Background library]
    C -- anything else --> G[Not kept]
    D --> H[Make a video:<br>recitation + background + subtitles]
    F --> H
    H --> I[Finished videos on your disk]
    I --> J[Post at set times<br>off until you turn it on]
```

## Before you start

> **A fresh clone cannot make videos yet.** Two files made by this project (460 MB) are not
> published, and the subtitle engine needs them. Setup tells you when they are missing. See
> [setup](docs/setup.md#models).

| You need | Notes |
| --- | --- |
| Linux, 64-bit | Tested on Ubuntu only. Windows and macOS are untested. |
| NVIDIA graphics card | Tested on one 12 GB card (RTX 4070 SUPER). The engine used about 4.3 GB. Without an NVIDIA card the full flow does not run. |
| Python 3.12, ffmpeg, Google Chrome, Xvfb | Setup checks for each one and says how to install it. |
| About 25 GB of disk | 7 for Python packages, 8 for models, up to 10 for videos and audio. |

## Quick start

```bash
git clone https://github.com/nofihq/quran-pipeline.git && cd quran-pipeline
```

```bash
python3 scripts/setup.py
```

Then tell it [which accounts to use](docs/setup.md#3-your-accounts), and run it once:

```bash
.venv-flow/bin/python scripts/flow/run.py tick
```

Finished videos appear in `data/flow/ready/`. Nothing is posted until you turn posting on.

## Read more

- [Setup](docs/setup.md): install, models, your accounts, signing in
- [The rules](docs/rules.md): what is accepted, held, skipped or posted, and what you can change
- [Settings](docs/settings.md): every option, and the optional extras
- [Running it](docs/running.md): running unattended, posting, storage, backlog, tracked accounts
- [How it works](docs/flow.md): the rules behind each step
- [Problems](docs/troubleshooting.md): what common messages mean

## What it will not do

The full list, with what you can change, is in [the rules](docs/rules.md).

- Guess. The verses come from the sound alone, and an uncertain recitation is held back.
- Show machine-written Quran text. The Arabic is always the established text, and the
  English is the translation of those same verses.
- Browse for content. It only looks at accounts you chose.

## What is where

```text
scripts/setup.py   gets a clone ready
scripts/v2/        subtitle engine
scripts/flow/      everything around it: download, sort, make videos, post, clean up
config/            default settings and Quran data; your own settings go in *.local.json
docs/              the pages above
test/              tests: test_flow_* and test_v2_*
deploy/systemd/    the timer for unattended running
evaluation/        tools that test the engine on real recordings
data/, review/     your library, videos and held recitations (never in git)
```

Earlier versions and their experiments are kept under the tag `archive/before-cleanup-2026-12-24`.

## Credits and licence

No licence has been chosen for this code yet, so for now all rights are reserved.
The [models](docs/setup.md#models) and [fonts](assets/fonts/licenses/) have their own licences.
The Quran text and translations were fetched from Quran.com.
Reposting other people's recitations and footage can need their permission. That is up to you.
