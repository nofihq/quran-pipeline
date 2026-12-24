# The rules

What happens to a post, from being listed to being posted, and which rules you can change.

Where a setting is named, its default is in [config/flow.json](../config/flow.json) and is
explained in [settings](settings.md). To change one, put it in `config/flow.local.json`.
**Fixed** means there is no setting for it.

A post ends in one of these places:

| Result | Where it goes |
| --- | --- |
| Accepted as a recitation | Its sound goes to the library, and its picture too if that is clean |
| Accepted as a background | Its picture goes to the library, without sound |
| Held | A copy goes to `review/`, with the reasons in `reason.json`. It is never used in a video |
| Skipped | It is never downloaded |
| Dropped | It was downloaded and checked, and nothing is kept |

## 1. Which posts are downloaded

| Rule | Why | Change it |
| --- | --- | --- |
| Only accounts you follow or list are looked at. | You choose the sources. | Your follows, `config/tracked_accounts.local.json`, `intake.ignore_accounts` |
| Your own posts are skipped. | They are this program's own videos. | `tiktok_self` |
| Posts that are too short or too long are skipped. | Too short to be useful; long ones are slow and harder to split. | `intake.min_seconds`, `intake.max_seconds` |
| Files that are too large fail. | Saves disk and time. | `intake.max_download_mb` |
| From a new account, only its most viewed posts are taken. Older ones are skipped. | The best first, without downloading everything. | `intake.backfill_per_account`, `intake.background_backfill`, `intake.backfill_scan` |
| An account with no recitations and no clean scenery is left alone for a while. | Saves work. It may change later. | `intake.probe_posts`, `intake.reprobe_days` |
| A post from a background account is skipped if its cover shows a caption. | The clip would be refused anyway. | `sorting.refuse_text_on_screen` |
| Only a file without TikTok's watermark is taken. | A watermark spoils the picture. | Fixed |
| A download or a check that breaks is tried again three times, then given up. | Most faults pass. | Fixed |
| Downloads wait when storage is full. | Protects your disk. | `storage_cap_gb` |

An account's type follows its ten newest checked posts, so it can change:

| Type | When | Change it |
| --- | --- | --- |
| Recitation account | One post was accepted as a recitation, or some were held and clean scenes do not outnumber them. | Fixed |
| Background account | None of that, and at least two clean scenes. | `background_accounts` lists accounts that always count as this |
| Left alone for a while | Neither. | Fixed |

The type decides how many posts are fetched, whether covers are checked first, and how sure the
program must be that an uncertain clip is Quran ([section 3](#3-held-in-review)). A clip that
passes every check is always accepted as a recitation, whatever the account.

## 2. Accepted as a recitation

First, a rare fault is repaired: if the left and right sound cancel each other, the voice would
vanish on a phone and in the checks, so one side is turned back.

Then all of these must be true:

| Rule | Why | Change it |
| --- | --- | --- |
| The passage is identified from the sound, and every accuracy check passes ([section 7](#7-the-accuracy-checks)). | Wrong Quran text must never be shown. | Fixed |
| It is not a recording the library already has, even trimmed or re-encoded. A copy is dropped. | Accounts repost each other. | `library.skip_repeats`; an identical file is always dropped |
| If it is longer than one video may be, it can be split at the end of an ayah, and each part passes again by itself. | No ayah is cut in the middle. | `library.post_max_seconds`, `library.part_min_seconds`, `library.part_target_seconds` |

The post's own picture is kept, and used once, only if no text is found on it. Turn this off with
`sorting.use_own_picture`. Text on the picture never stops the sound from being used.

These do **not** stop a recitation:

- **A slip of one letter.** The correct word of the Quran is shown.
- **A clear mistake by the reciter, or talking around the recitation.** That stretch gets no
  subtitles and the rest does, if enough certain Quran is left.
- **A verse cut off at the start or end of the clip.** The part that is heard is shown.
- **No reciter name.** The video is made without one.

## 3. Held in `review/`

It sounds like Quran, but something is not certain. The folder says what kind of doubt it is.
If there are several, the first row that fits decides.

| Folder | What it means |
| --- | --- |
| `cannot-split/` | A long recitation has no safe place to cut, or a part changed at the cut. |
| `missed-repeat/` | The reciter may have repeated words that the subtitles would miss, or went back in an unexpected way. |
| `other-speech/` | There is speech that is not in the passage, and it could not be explained. |
| `unclear-audio/` | Words were not heard well enough, or seem to be left out. Often echo or noise. |
| `other/` | Any other failed check: a cut or missing word, two passages that fit equally well, too little Quran to be sure, a damaged file, or a subtitle that does not fit. |
| `wrong-result/` | A video you took back yourself with `flag`. |

| Rule | Why | Change it |
| --- | --- | --- |
| An uncertain recitation is held, never guessed. | See section 7. | Fixed |
| A clip that did not pass and matches the Quran too weakly counts as no recitation, and is not held. On a background account the match must be stronger to be held. | Songs under scenery can resemble recitation a little. | Fixed: `NOT_QURAN_SIMILARITY` and `SCENERY_SIMILARITY` in [engine_call.py](../scripts/flow/engine_call.py) |
| A second copy of a held recording is checked again, but not stored twice. | One copy is enough. | Fixed |
| The oldest held clips are deleted when the folder is full. | Protects your disk. | `review_cap_gb` |

## 4. Accepted as a background

The clip has no sound, or counts as no recitation (section 3), and all of these are true:

| Rule | Why | Change it |
| --- | --- | --- |
| It is long enough. | A very short clip cannot fill a video. | `sorting.background_min_seconds` |
| No text is laid over the picture. Signs and shop fronts in the scene are fine. | It would clash with the subtitles. | `sorting.refuse_text_on_screen` |

What the picture shows is never a reason to refuse it: people, animals and mosques are all kept.
The first and last moments are cut off, and long clips are shortened to
`sorting.background_max_keep_seconds`. How text is recognised is fixed; the values are at the top
of [scripts/flow/screen.py](../scripts/flow/screen.py).

Clips from [stock sites](settings.md#stock-backgrounds-stock) follow the same rules.

## 5. Dropped

A post is dropped when it is not a recitation and its picture cannot be used: music, talks or
other speech with text on screen, or a clip that is too short. This is logged and nothing is kept.
A held or accepted recitation is never dropped for its picture.

A recitation so echoing or noisy that it hardly matches the Quran looks like any other sound, so it
can be dropped too, or its clean picture kept as a background. This is a little more likely on a
background account.

If you unfollow an account, its unposted pieces are deleted.

## 6. Making and posting a video

| Rule | Why | Change it |
| --- | --- | --- |
| The same reciter in exactly the same verses is used from one post only. | Avoids near-identical videos. | `library.skip_repeats` |
| A recitation, and a background, rests before it is used again. The same two are never paired twice. | Variety. | `library.audio_cooldown_days`, `library.background_cooldown_days`; the pairing rule is fixed |
| The background closest to the recitation's original video is chosen, by what it shows, its brightness and its warmth. If the original's look is unknown, the reciter's or account's other videos stand in; if those are unknown too, any background will do. | The picture should suit the recitation. | Fixed |
| A recitation with no good match waits while another one has a match. If none has, the rules are loosened one step at a time (see below). | A better picture may arrive, but a posting time should not stay empty. | Fixed: `STEPS` in [compose.py](../scripts/flow/compose.py) |
| Short clips are looped, or joined with clips that look alike. If nothing can fill the time, no video is made yet. | No sudden changes of picture. | Fixed |
| The reciter is named from the account, the caption, a copy of the post, the voice or the comments. If they are unsure, no name is shown. | A missing name is better than a wrong one. | `reciter.by_voice`, `comments.enabled` |
| A finished video with the wrong size, length or sound is thrown away. | Only whole videos are kept. | Fixed |
| Making stops when enough videos are ready. | Saves disk. | `buffer_ready_posts` |

The steps for choosing a background. Each is tried on every recitation before the next one:

1. A good match that has had its normal rest (`library.background_cooldown_days`).
2. A looser match that has had its normal rest.
3. A looser match after a short rest of a few days.
4. Any background after that short rest.

The short rest is never longer than the normal rest you set.

A finished video **is posted** when all of these are true:

| Rule | Why | Change it |
| --- | --- | --- |
| Posting is on. | It is off until you decide. | `publish.enabled` |
| The platform is listed and has a free posting time in the coming week. The site's own scheduler then puts it out at that time. | You choose where and when; the computer may be off by then. | `publish.platforms`, `publish.slots`, `publish.schedule_days`, `timezone` |
| After the computer was off, only the last missed time is made up for, and not when the next one is near. | No burst of late posts. | `publish.missed_slot_grace_minutes` |
| The file is unchanged since it was made. | A damaged video is never posted. | Fixed |
| The platform is not waiting for you. If it asked for a check, or a result was unclear, it stops there. | Avoids posting twice, and never gets around a security check. | Fixed |
| On YouTube, the copyright check has run. A claimed video is posted all the same. | A claim only gives its owner the earnings. YouTube hides a claimed Short over one minute from viewers while the claim stands. | `publish.youtube.skip_claimed` keeps every claimed video private |

A finished video is deleted once every platform is done with it (`posted_keep_days`), or when one
has not taken it after `publish.give_up_days`, if another one has. Used backgrounds and recitations
can be deleted to make room; [storage](running.md#storage) has the details.

## 7. The accuracy checks

**These are fixed on purpose.** Showing a wrong word, or the wrong verse, is worse than having one
video less, so there is no switch to let an uncertain recitation through. A setting that did would
put mistakes in the Quran on people's screens without anyone noticing.

- The verses come only from the sound. Captions and comments can never change them.
- The Arabic is always the established text, never what a machine heard. The English belongs to
  the same verses.
- Every word shown must be supported by the sound, with a second model checking doubtful ones.
  Inside a passage that is already certain, a few faint words may be shown from the text.
- No words of the passage may be missing without a sign that the reciter left them out.
- Repeats must be found and shown each time they are said.
- The passage must be the only one that fits, and a second model must find it too.
- Speech that is not in the passage must be explained.
- Subtitles must not overlap, flash by, outlive the sound or end before a drawn-out letter does.
- If a check itself breaks, the clip is tried again later. It does not pass.

The checks and their exact messages are in [scripts/v2/engine.py](../scripts/v2/engine.py). It also
holds any recording over six minutes, whatever `intake.max_seconds` says.
