# How it works

The details behind each step, for anyone changing the code. For what is accepted, held or
dropped in plain words, see [the rules](rules.md); to run it, [running it](running.md); for the options, [settings](settings.md).

`scripts/flow` takes posts from the TikTok accounts you follow, sorts them, keeps
a small library of recitation audio and clean backgrounds, makes finished
videos with the subtitle engine, and (once you turn it on) posts them. A video
takes its picture's shape: 1080x1920 for portrait pictures, 1920x1080 for
landscape ones, with the subtitles at the same size, centred.

```
followed accounts ─► list posts (yt-dlp) ─► download ─► engine + on-screen text check ─► sort
                                                                      │
       recitation, text on screen ─► audio only ────────────────────►│ library/audio (+ engine job)
       recitation, clean picture  ─► audio + its own picture ───────►│ library/pictures (used once)
       no recitation, clean picture (no burned-in text) ────────────►│ library/backgrounds
       Quran-like but the engine held ─► review/ (for training)       │
       anything else ─► nothing kept                                  ▼
                                   compose: audio + picture ─► data/flow/ready/*.mp4 ─► post at slot times
```

## One run

The flow uses its own Chrome profile on an invisible X display (Xvfb).
The login command opens ordinary Chrome on the desktop using the same profile.
Close the login window when done so other browser steps can acquire the lock.
With one platform specified, the command checks for a session cookie after
Chrome exits. A saved password alone does not establish a session. The site
can still request verification or reject an expired session. Complete any
verification with the site. Repeated login attempts are not automated.

A tick does only what is new: the following list is read once a day (new
follows are probed in the same tick and their popular posts fetched in the next, unfollowed accounts stop being polled and lose their
unposted library pieces, a re-follow brings an account back); every account's
newest posts are listed in parallel (about 15 s for 55 accounts); a creator who
has stopped posting costs one listing and nothing else. Downloads run a few
posts ahead while one warm engine (models loaded once per tick) sorts them.
An unfollow counts only when the account is missing from two complete lists at least 20
hours apart. Accounts TikTok lists without a name stay, and a renamed one is recognised by
its id. A handle taken over by somebody else is not followed. An incomplete list cannot remove accounts, and an empty or suspiciously short list
of an account's posts is asked again instead of believed. When most accounts cannot be
listed, or six posts in a row fail, the internet or the graphics card is the problem: the
tick stops, everything stays queued, and no post uses up its four tries. A failed wider poll leaves that
account's earlier window open for the next poll. Catch-up is bounded by
`backfill_per_account`, currently 30 posts. Posts over `max_seconds` (130) are never
downloaded. Completed downloads have a
temporary receipt with the source URL and file checksum. A restart can reuse
verified files. Partial files and mismatches require a fresh download. Stale
scratch data expires after a day, even for posts still waiting in the queue.

## Posts and drafts

The default posting times (`publish.slots`) are starting points from the 2026 studies by
Buffer, Sprout Social, Metricool and SocialPilot, which partly disagree. Replace them with
what your own statistics show. One platform waiting for you does not stop the others. A
video that a platform never took counts as finished `publish.give_up_days` after another platform
posted it, or once twelve such videos wait.

The `draft` state protects review copies and their source assets. Drafts stay
outside the ready buffer and are excluded from automatic uploads. Saving a
draft in an app is still a separate operation. Check its draft list before
recording success. A local draft does not prove a remote copy exists.

## Rules it follows

- **Accounts.** Every followed account is first probed with its 5 newest posts,
  before older backlog. Then its last 150 posts are listed and the most viewed are
  taken: 30 of a recitation source, 12 of a background source. After that, only what
  is new. What an account is follows its ten newest sorted posts, so one that changes
  its content changes with it: any recitation makes it a recitation source (held clips
  only if they are not outnumbered by clean scenes); none, but two clean clips, a
  background source; ten posts of neither, and it is only looked at
  again monthly. The role only sets how much is fetched; every post is still judged by
  its own sound and picture. Each new post of a background source is checked on its cover image first and skipped if the cover shows
  burned-in text. If the cover is unavailable, the downloaded picture still
  has to pass the full text check. The setting
  `background_accounts` still forces an account in, `ignore_accounts` keeps one out.
- **Text on screen.** Text laid over the picture makes it unusable as a background; a
  street sign, a number plate, a game's health bar or a shop front in the scene does not.
  RapidOCR's PP-OCR detector (CPU, about 0.3 s a frame, one frame a second, at most 40)
  finds text-like shapes. A recitation post's own picture is refused for any such shape in
  two frames, since its creator almost always adds subtitles. For a background account's
  clip, CLIP then looks at the picture around each shape and a small trained judge says
  whether the letters lie on top of the video (`captions.py`); two such frames refuse the
  clip. It runs only when shapes are found in two frames, in the warm engine process. On
  accounts left out of its training, 111 captioned clips scored 0.97 or more and 321 clean
  ones 0.15 or less; the limit is 0.65 (`captions.SURE`), and 0.9 for a cover, which only
  saves a download. `evaluation/train_caption_judge.py` repeats the test. What the text
  says is never used: surah and ayah come from the audio.
  TikTok photo posts give only their sound to yt-dlp, so they are used as audio only.
- **Unclear audio.** When the normal readings hold, the engine can retry
  once if several windows reveal the same strong digital echo. Only the
  recognition signal changes. Subtitle tails still use the source audio.
  This filter handles a fixed delayed copy. Diffuse room reverb, clipping,
  music and overlapping speech can still hide words or repeats.
  When there is no fixed echo and just one unexplained skipped word,
  the other model must independently hear its consonants inside the gap
  before a retry with reduced lingering energy. A pass must restore that
  exact word in place and retain every other occurrence in order.
  When a second reading adds one word at either or both ends, the engine
  can check each word against a separate letter model in a ten-second
  window and a speed-adjusted phoneme reading. The whole word must be
  audible in its own interval and the interior must agree, repeats included.
- **A word dying away in an echo.** A gap of up to a second between two shown words is let through when no
  letter model hears a word there and the sound models hear nothing, or a single last consonant.
- **A second hearing.** Near a threshold the verdict hangs on the file's encoding: the same
  sound, encoded again, passed where it had held (4 of 6 posts on 23 December 2026). So a
  recitation that would be held is judged again from an Opus and then an AAC rendering of the
  same sound, on the same clock. A rendering must pass every check on its own. A word the
  first hearing found missing must then be heard clearly, not filled in from the verse: that
  keeps out most recitations with a word cut out of them.
  Speech the first hearing could not explain must be read the same way by the second phoneme
  model or the letter model on the original sound.
- **A return only one model hears.** When the main model shows a word said again where the
  second phoneme model and the letter model both read the verse going on, the clip holds.
- **Returning after a different surah.** If the reciter resumes by repeating
  a word, both phoneme models and timed letters must identify the intervening
  passage between pauses. Each side must still align separately, with
  distinct evidence for each repeated word. Only then can the engine
  leave the interruption untitled and show the return. Audio is unchanged.
- **Another voice beside the verse.** Cases that used to hold real recitations now pass
  (22 December 2026): a takbir answered before the first verse; a takbir laid over a verse's
  last one or two words, when the second model hears those words at three playback speeds
  and at least one of their letters is not in the takbir; a wordless effect of up to 3 s at
  the clip's start or end; and a return to an earlier verse that the clip ends during.
  A word said one letter wrong and corrected at once is shown as the verse has it.
  A word broken off and said again at once: the first try is left untitled. A slip into
  another verse is left untitled up to where the reciter comes back. Listeners calling
  "Allah" or a takbir after the last verse are left untitled.
  Up to four seconds at the clip's very start or end that no model can read (a cut word, a
  question in English) are left untitled, unless they read as any verse of the Quran.
  A clip that ends on one or two words from further back shows them only when the letter
  model wrote them too: another verse's first words can sound like such a return (102:5
  after 2:246).
  A clip cut into the end of one surah just before the next shows those words too (96:19
  before 97:1); its caption names the surah with the most recited words.
  A vowel drawn out for seconds inside one word is that word (70:23, 86:7), when both phoneme
  models read it whole. Words just recited, said again in place of the next one that ends
  like them, are left untitled («wa-lladhina idha tuliyat» for «wa-idha tuliyat», 8:2).
  Two passages stitched together mid-verse still hold: read as one they say something the
  Quran does not.
- **Review routing.** A hold without a passage or with phonetic similarity
  below 0.5 ordinarily leaves only the picture eligible for reuse. On a background
  source the limit is 0.75, because songs reached 0.70 (8 of 300 scenery posts were
  held for it on 22 December 2026); a clip that passes always counts. Heavy
  reverb can push genuine Quran below that threshold. If another reading
  finds at least four strongly supported consecutive canonical words and
  the letter model confirms a word outside the call to prayer in that run,
  intake saves the source for review. This evidence cannot approve subtitles.
  Treat passage guesses on held jobs as unverified.
- **What a picture shows** never rules it out: people, crowds, mosques, animals
  and scenery are all fine. Only burned-in text does. CLIP ViT-L/14 (pinned
  revision, GPU) reads each picture's look from 8 frames, used only to match
  and join pictures.
- **Reciter.** Verified account mapping > the caption's reciter field (only when
  its surah and ayahs agree with the audio) > a catalog name in the caption text >
  the caption of another post of the very same recording >
  a lone hashtag, kept if the voice agrees or the comments name no other reciter >
  the voice > comments (2+ different people naming one reciter, questions ignored).
  Any written name is dropped for good when the voice is clearly someone else's, or unlike even the
  closest of that reciter's other posts (below 0.50; "Reciter: X" outright only yields to the first).
  A caption that says "imitation of Sheikh X" names nobody. A hashtag that the voice or a
  repost contradicts gives no name either, unless those two agree with each other.
  The voice (`voice.py`) is compared, on this machine, with recitations named by
  their own post's text: it must be close to one reciter (0.70, three nearest posts)
  and 0.15 clear of every other, or it says nothing. It never overrides a caption
  and a name it gave is never used as a reference. Tested on 354 named recitations
  with their own post hidden: 257 named, 255 as captioned (the others: one name in
  two spellings, one caption the voice contradicts). Gemini named none of 13. On 22 December
  2026, with all of a reciter's own posts removed so that any name is wrong, 436 of 437
  clips got no name; the other is the one whose caption the voice contradicts. On 540
  damaged copies (echo, telephone sound, 8 seconds only, other speeds, low bitrate) it
  never gave a wrong name, only fewer.
  The model goes in `models/ecapa-voxceleb` (`embedding_model.ckpt` of
  speechbrain/spkrec-ecapa-voxceleb, revision 0f99f2d0). Comments come from
  the RapidAPI free plan: 300 a month there, capped at 250 here. A name shared by
  two reciters, or a word that also means something else (Idris, Ayyub, Jibreel),
  never counts alone. A missing name or a deferred lookup never blocks composition.
  Comments are read only when the caption names no reciter (or only a hashtag
  does), never to check a caption that already names one. When they are read,
  they are also checked for the surah at no extra lookup: agreement is noted, a
  conflict is only flagged. The audio always decides the surah and ayahs.
- **Pictures.** Each recitation keeps the look of the video its creator paired
  it with (text painted out, then CLIP); if it has none, the same reciter's
  other videos stand in, then the account's. Backgrounds are
  ranked by how close they look, so a recitation first posted over night waves
  gets night waves, not flowers. What is shown (CLIP) counts most; another brightness or
  warmth takes points off, so a dark post does not get a sunny road. A recitation with
  no good match waits while another has one. When none has, a looser match is accepted,
  then a background seen 4 days ago, then any (`STEPS`), so no posting time stays empty. Voice pitch was tried and dropped: it put
  Sudais among the highest voices. Then: the post's own clean picture (once),
  else one long-enough background, else a seamless self-loop (1 s dissolve at
  the point closest to the first frame), else backgrounds joined by dissolves
  only when they match in shape, CLIP similarity (≥ 0.88) and colour grade
  (brightness, contrast, saturation, warmth). An audio/background pairing is
  used once; audio rests 30 days and backgrounds 14 days between uses.
  The picture keeps its creator's colours and brightness. Only a soft patch right
  behind the titles has its highlights lowered, by `look.word_shade` (0 off, 0.25
  light, 0.5 strong).
  Sound quieter than -20 LUFS (1 in 3 recitations; the quietest are 20 dB down) is raised to
  -16, the library's usual level, by plain gain that stops short of clipping. Sound louder than
  -11 (1 in 14) is turned down to the same level. The rest is untouched.
- **Queue order.** Least-used audio first, then one whose post is not among the
  latest videos and whose reciter differs from the last two, then newest. Parts
  of one post keep their order.
- **Transitions.** Every change from one subtitle to the next is the same
  cross-fade (`cross_fade_ms`, 200). The old title stays whole until its last
  sound has ended and only then fades, while the next one fades in. Where the
  recitation leaves a gap, the next title is whole by its first sound; with no
  gap it is whole 0.2 s after it. (Before 21 December 2026 98% of changes cut,
  because a fade was drawn only when 0.45 s was free.) Both video shapes
  open and close like a film (`scripts/video_edges.py`): the picture rises from
  black over 1.8 s, already moving, and the recitation starts 0.8 s in. After
  the last sound the title leaves over 0.5 s, then the picture sinks to black
  over 1.9 s. Both curves ease in and out. This adds 3 s, the recitation itself
  is never faded, and job timestamps remain source-relative.
- **Reposts.** Creators repost the same recitations, trimmed and re-encoded. Every
  processed recitation leaves a sound fingerprint (`repost.py`, about 1.5 KB, kept
  for good, also after its audio is deleted). A new post that is at least 90% a known
  recitation is noted as "same recording as ..." and nothing else: no engine run, no
  copy. On the 631 stored clips it recognised 158 repeats, none with a different
  passage. A copy that runs more than a second past the known one at either end may recite
  more, so the engine does hear that one. A copy of a held clip still gets its try, but is not stored twice. An
  exact copy (same checksum) is recognised the same way. A retry of the same post
  still finishes its own work.
- **Audio.**
  In rare posts one stereo channel is the other upside down. In one channel, as the
  engine and a phone's speaker play it, the voice vanishes, so that channel is turned
  back before anything else (`media.cancels_in_mono`).
  Preserve aligned mono or stereo AAC, or the MP3 of a photo post, up to 192 kb/s where possible.
  Other formats use Opus. The engine can recheck a weak opening with a
  temporary Opus copy. It must match the source clock, pass all normal
  checks, recover one cut opening word, and preserve every later word and
  repeat at overlapping times. Direct runs and intake use the same check.
  The source hash and playback audio stay unchanged.
- **Repeats.** The same reciter in exactly the same verses is a repeat (`repeat_of`), and
  only one of them is used: the one that recites the most words. A shorter cut of the very
  same recording is a repeat too. The same verses by another reciter are not. When a name
  is missing, only a matching voice (0.70) makes a repeat; when the names agree but the
  voices clearly differ (below 0.55), a caption is wrong and it is not one. On 22 December
  2026 different reciters in the same verses reached 0.55 at most.
- **Finding a recitation.** `data/flow/library/index.csv` lists every stored recitation:
  surah and ayahs, reciter, length, file name, which file it repeats, account and source.
- **Long recitations** (only when `max_seconds` is raised). Plan 25–170 s parts near 75 s each. Keep a repeated
  passage together and prefer acoustic pauses of at least 120 ms. Where a
  trailing echo reaches the next onset, require a break between aligned words
  of at least 200 ms with confidence ≥0.85 on both sides. A last resort allows
  100 ms with full coverage and confidence ≥0.98 on both sides. The cut must
  preserve the previous acoustic tail and the next onset. Recheck every piece
  against the parent's ordered words and reject new partial words at cuts.
  When one piece fails, try removing an adjacent cut within the duration
  limit and check the combined audio again. Keep unresolved sources in review.
- **Rendering.** Recheck the job, quality result and audio and subtitle hashes.
  Joined scenes, grading and subtitles share one encode. Loops reuse one
  short segment. Validate both output streams and save the finished MP4's
  SHA-256 before moving the result to ready. When a video cannot be made, its files are
  checked: a background or recitation that no longer plays leaves the library and its post is
  fetched again. A recitation that fails for another reason rests for a day.
- **Stock clips** (`stock.py`, off by default) are queued as posts of the accounts `stock:pexels`
  and `stock:pixabay`, a few a day. Their sound is dropped, so they skip the engine, and then
  pass the same text check, look matching and clean-up as any background.
- **Storage.** The 10 GB budget is checked between download batches. A batch
  or render may cross it. New downloads pause at the limit. A finished
  video is deleted as soon as every platform is done with it (`posted_keep_days`).
  Only the recitation audio and background clips stay, for reuse. A background that
  was used and is over 60 days old is deleted while at least 80 remain
  (`library.background_keep_days`, `background_keep_at_least`). Screenshots
  expire after a week. Review has a 1.5 GB budget. Over the cap, used backgrounds and
  audio go first, then repeats, then the oldest unused ones while more than 160
  backgrounds or 200 recitations remain, so new posts always find room. Pieces of ready
  videos and drafts are protected. Nothing is downloaded with less than 5 GB free on the
  disk, and old scratch files are cleaned up even when the disk is full.
- **Sleep and shutdown.** Every step resumes from `data/flow/flow.sqlite3`. The
  timer runs once at wake/boot if a run was missed. Polls widen within the configured lookback. Of the
  posting slots that were missed, however many, only the last is made up for, and not when the next
  one is less than 2 hours away (`missed_slot_grace_minutes`): one video per platform, never a burst.
  The computer is asked not to sleep during a post.
- **Scheduling ahead.** Every run gives one video per platform to that site's own scheduler, for the first free
  slot at least 90 minutes away and at most `schedule_days` ahead (`_schedule_ahead`; at most `schedule_per_day` a
  day). The day and time are read back from the page before the click, and the site's own list of scheduled posts
  must then show the video. A quarter of an hour after its time the flow looks whether it is public
  (`_check_due`); one that is not after six hours is left out, and when the last three were all missing the platform is paused. After three
  failed tries scheduling rests for six hours and the slots are posted at their time. YouTube takes only so many
  uploads a day (seven or so on a new channel); when it says so, scheduling rests at once, and you are told only
  if it refused on each of the last three days and took nothing.
- **What counts as posted.** Only the account's own list of published videos: TikTok Studio's posts, the
  Instagram profile's post count, or the YouTube Studio row of that video saying Public. It is read before
  the upload and again after the final click; messages on the page only say when to look.
  After a cut-off post, and for scheduled ones, the video itself is looked for: its caption and day, or its address on YouTube.
- **Posting** is off until you turn it on (`publish.enabled`). Each publisher fills the
  platform's own upload page in the flow's signed-in Chrome on the invisible
  display, muted: `post_tiktok.py`, `post_instagram.py`, `post_youtube.py`. No paid or
  limited API is used. (YouTube's free API keeps uploads from unaudited projects
  private, and Instagram's needs a Meta developer app.) A durable `pending`
  record precedes a live attempt. The caption is read back from the page before the final
  click and typed again if the page dropped part of it. A failure before the final click posted nothing, so
  it is tried again; twelve in a row pause the platform. Verification prompts, and any
  failure after the final click, stop later submissions on that platform and show a
  desktop notification; the other platforms go on. A TikTok verification also stops the
  daily look at the following list, not the intake of known accounts. `status` lists what waits.
  Once you have dealt with it, `run.py resume tiktok` (or `instagram`, `youtube`) goes on. When it
  is unclear whether a video went up, look on the platform and say so: `resume tiktok posted`
  or `resume tiktok retry`. Nothing is ever resubmitted blindly. While a platform waits you are
  reminded once a day.
- **One account per platform.** TikTok's is `tiktok_self`; the first Instagram and YouTube accounts
  seen are remembered in `data/flow/accounts.json`. Signed in with another one, that platform stops
  and tells you, before any upload and before the following list is believed.
  Missing or changed files and legacy renders without a verified checksum are
  marked failed before upload.
- **Cover.** Videos open on black, so the brightest, clearest of nine moments is uploaded
  as the cover. YouTube picks its own frame for Shorts.
- **YouTube claims.** The upload stays private until YouTube's copyright check
  is complete (20 minutes at most). Whatever it says, the video is then published: a claim only gives
  its owner the earnings. (YouTube hides a claimed Short over one minute from viewers for as
  long as the claim stands.) With `publish.youtube.skip_claimed: true` a claimed video stays a
  private draft instead, still goes to the other platforms, copies of that recitation are not
  tried there again, and the next video takes the slot (at most three uploads per slot, over all
  runs, and none while YouTube is already more than `buffer_ready_posts` videos ahead of another
  platform).
- **Interrupted posts.** The final click is put on record before it is made. If the computer dies
  before it, the post is simply made again. If it dies after it, or the page never answers, the
  account's own list of videos is read on every tick: listed means posted. A video still not listed
  after a day is left out on that platform and never sent again there, so nothing goes up twice.
  The third of those in a row waits for you.
- **Dry run.** Only `publish` accepts `--dry-run`, optionally with platform
  names. It does everything but the last click. TikTok and Instagram uploads
  are discarded. YouTube keeps a private draft. Instagram has no drafts on the
  web, and Meta Business Suite saves drafts only for Facebook.
