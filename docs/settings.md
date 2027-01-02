# Settings

The defaults are in [config/flow.json](../config/flow.json). Do not edit that file. Put only
what you want to change in `config/flow.local.json`, in the same shape. Git ignores it, so
updates never overwrite it. For example, two posting times on YouTube only:

```json
{
  "timezone": "Asia/Riyadh",
  "publish": {
    "platforms": ["youtube"],
    "slots": {"youtube": ["09:00", "21:00"]}
  }
}
```

A list replaces the whole default list. Changes apply from the next run.
What each one decides, step by step, is in [the rules](rules.md).

## General

| Setting | Default | What it does |
| --- | --- | --- |
| `timezone` | `UTC` | The time zone of the posting times. |
| `tiktok_self` | empty | Your TikTok name, to read who you follow. Your own posts are never used. |
| `storage_cap_gb` | 10 | Downloads pause when the flow's files reach this size. |
| `review_cap_gb` | 1.5 | Space for held recitations; the oldest go first. |
| `buffer_ready_posts` | 6 | How many finished videos to keep ready for each platform. |
| `posted_keep_days` | 0 | Days to keep a video after every platform has it. 0 deletes it at once. |
| `background_accounts` | none | Accounts always treated as sources of backgrounds. |

## Getting posts: `intake`

| Setting | Default | What it does |
| --- | --- | --- |
| `poll_hours` | 12 | Hours between looks for new posts. |
| `poll_threads` | 6 | How many accounts are looked at together. |
| `probe_posts` | 5 | Newest posts used to learn what a new account is. |
| `backfill_scan` | 150 | How far back to look in an account that turns out useful. |
| `backfill_per_account` | 30 | How many of those to take from a recitation account, most viewed first. |
| `background_backfill` | 12 | The same for a background account. |
| `new_per_poll` | 15 | Newest posts read at each later look. |
| `min_seconds`, `max_seconds` | 6, 130 | Shorter and longer posts are never downloaded. |
| `max_download_mb` | 120 | Larger files are refused. |
| `ignore_accounts` | none | Accounts to take nothing new from, even if you follow them. What the library has of them stays; unfollow to remove that. |
| `reprobe_days` | 30 | Days before an account with nothing useful gets another look. |

## Choosing and reusing: `sorting` and `library`

| Setting | Default | What it does |
| --- | --- | --- |
| `sorting.refuse_text_on_screen` | true | False also accepts backgrounds and own pictures that have text on them. |
| `sorting.use_own_picture` | true | False never uses the picture a recitation was posted with. |
| `sorting.background_min_seconds` | 5 | Shortest clip kept as a background. |
| `sorting.background_max_keep_seconds` | 60 | Longer backgrounds are cut to this. |
| `library.skip_repeats` | true | False also uses reposts, and the same reciter in the same verses. |
| `library.audio_cooldown_days` | 30 | Days before a recitation is used again. |
| `library.background_cooldown_days` | 14 | Days before a background is used again. If nothing rested fits any recitation, one may return after 4 days. |
| `library.background_keep_days` | 60 | Used backgrounds older than this are deleted... |
| `library.background_keep_at_least` | 80 | ...while at least this many remain. |
| `library.post_max_seconds` | 170 | Longer recitations are split at the end of an ayah. |
| `library.part_min_seconds` | 25 | Shortest part of a split. |
| `library.part_target_seconds` | 75 | The length parts aim for. |

Splitting only matters if you raise `intake.max_seconds` above 170.

## Look

| Setting | Default | What it does |
| --- | --- | --- |
| `look.game_sources` | {} | Optional map from single-game source handle to game name, e.g. `{"example": "minecraft"}`. Keep this in `flow.local.json`. Mixed sources rely on per-clip evidence. |
| `look.word_shade` | 0.25 | Softens bright spots right behind the words. 0 is off, 0.5 is strong. |

Fonts, sizes, place on screen and fades are in
[config/subtitle_style_v2.json](../config/subtitle_style_v2.json): `font_size` for each
language, `layout.block_center` for height (0.5 is the middle), and under `transition` the
fade in, fade out and cross-fade in milliseconds. To use your own, copy the file, change the
copy, and start the flow with `QP_SUBTITLE_STYLE` set to its path. It applies to recitations
sorted after that. The defaults were tuned together, so check a video after changing sizes.

The slow opening from black and the closing are set at the top of
[scripts/video_edges.py](../scripts/video_edges.py).

## Posting: `publish`

| Setting | Default | What it does |
| --- | --- | --- |
| `enabled` | false | Nothing is posted until this is true. |
| `platforms` | all three | Any of `tiktok`, `instagram`, `youtube`. |
| `slots` | two a day each | Posting times for each platform. |
| `missed_slot_grace_minutes` | 120 | A time missed by more than this is made up for only if the next one is at least this far away. However long the computer was off, that is one video per platform. |
| `schedule_days` | 7 | Videos are handed over this many days ahead, so they go out while the computer is off. Buffer's free plan holds ten at a time per account. 0 posts each one at its time instead. |
| `give_up_days` | 14 | A video some platform has taken counts as finished after this, even if another never did. |
| `hashtags` | five | Added to every caption. Never put two Arabic ones side by side: apps then show the `#` at the wrong word. |
| `youtube.made_for_kids` | false | YouTube's audience question. |

## Reciter names

| Setting | Default | What it does |
| --- | --- | --- |
| `reciter.by_voice` | true | Names a reciter by comparing voices when the caption does not. False uses text only. |

## Optional extras

All are off by default and none needs another. Keys go in a file named `.env`:

```bash
cp .env.example .env
```

### Stock backgrounds: `stock`

Adds free clips from [Pexels](https://www.pexels.com/api/) or
[Pixabay](https://pixabay.com/api/docs/). Get your own free key, put it in `.env`, and turn
on one or both:

```json
{
  "stock": {"pexels": true, "searches": ["ocean waves", "night sky stars"]}
}
```

| Setting | Default | What it does |
| --- | --- | --- |
| `pexels`, `pixabay` | false | Turns each site on. |
| `searches` | five calm scenes | What to search for. |
| `shape` | `portrait` | `portrait`, `landscape` or `any`. The finished video takes the clip's shape. |
| `new_per_day` | 4 | New clips from each site per day. |
| `keep_unused` | 20 | Stops adding when this many of a site's clips are unused. |

Clips go through the same on-screen text check and look matching as every other background.
They appear in `status` as `stock:pexels` and `stock:pixabay`. The maker and site are
credited in the caption, because the sites ask for it. Numbers are kept low on purpose: both
sites forbid copying their collections. Pixabay has few portrait clips, so `any` finds more.

### Reciter names from comments: `comments`

When neither the caption nor the voice gives the reciter's name, this reads a post's comments
through RapidAPI's `tiktok-scraper7`. It needs `TIKTOK_RAPIDAPI_KEY` in `.env`. Videos are
made without it; they just have no reciter name.

| Setting | Default | What it does |
| --- | --- | --- |
| `enabled` | false | Turns it on. |
| `monthly_cap` | 250 | It stops here each month, below the free plan's 300. |

Choose the free plan at RapidAPI: this project cannot see which plan you are on.

### Google AI Studio

Not used. The only code that calls it is `evaluation/gemini_listen.py`, a listening aid for
developing the engine.
