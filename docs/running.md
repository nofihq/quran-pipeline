# Running it

One command does everything that is due, then stops:

```bash
.venv-flow/bin/python scripts/flow/run.py tick
```

It is safe to run as often as you like. Only one runs at a time, and a run that was cut off
is picked up by the next.

## Unattended

This runs it every 30 minutes, and once after the computer wakes if a run was missed. Run
these from the project folder:

```bash
mkdir -p ~/.config/systemd/user data/flow
```

```bash
sed "s|%h/Projects/QuranPipeline|$PWD|g" deploy/systemd/quran-flow.service > ~/.config/systemd/user/quran-flow.service
```

```bash
cp deploy/systemd/quran-flow.timer ~/.config/systemd/user/
```

```bash
systemctl --user daemon-reload && systemctl --user enable --now quran-flow.timer
```

The log is `data/flow/tick.log`. To stop it:

```bash
systemctl --user disable --now quran-flow.timer
```

It runs while you are logged in. `loginctl enable-linger` keeps it going after you log out.

## Tracked accounts and the backlog

- The list of people you follow is read once a day. Follow someone on TikTok to add them.
  Unfollow to drop them: their unposted pieces are removed. Videos already scheduled on a site still go out.
- An account listed by hand is added at the next daily look. To stop one, add it to
  `intake.ignore_accounts`; removing it from the list is not enough.
- A new account is tried with its 5 newest posts. If it has recitations or clean scenery, its
  most viewed posts are fetched: 30 for recitations, 12 for backgrounds, out of its last 150.
  After that, only new posts.
- Accounts are looked at every 12 hours. A failed download is tried again after 30 minutes,
  2 hours and 6 hours, then given up.

All of these numbers are [settings](settings.md#getting-posts-intake).

## Commands

Each starts with `.venv-flow/bin/python scripts/flow/run.py`.

| Command | What it does |
| --- | --- |
| `status` | What is where, storage, recent problems |
| `follow` | Read the accounts you follow, and your own list, now |
| `poll [NAME]` | Look for new posts now |
| `stock` | Look for stock clips now, if turned on |
| `work [N]` | Download and sort waiting posts |
| `compose [N]` | Make videos |
| `publish --dry-run [PLATFORM]` | Try posting without the last click |
| `gc` | Clean up now |
| `login [PLATFORM]` | Open Chrome to sign in |
| `resume PLATFORM [posted or retry]` | Go on after a sign-in, or say what became of an unclear post |
| `flag VIDEO.mp4 "what is wrong"` | Take back a wrong video; it is never made again |

## Posting

1. Sign in: `login tiktok`, `login instagram`, `login youtube`. Close the window each time.
2. Watch a few videos in `data/flow/ready/`.
3. Try it with `publish --dry-run`. TikTok and Instagram discard the upload. YouTube keeps a
   private draft.
4. Set `"publish": {"enabled": true}` in `config/flow.local.json`.

It fills in each site's own upload page in Chrome, as you would. If a site asks for a
sign-in or a check, posting there stops until you have done it: `status` shows it, and
`resume PLATFORM` goes on. The other platforms carry on. A desktop notification appears only for
this, or when a site keeps failing. Click it to open the site in the flow's own Chrome; posting
goes on when you close that window.

Videos are handed to each site's own scheduler up to a week ahead (`publish.schedule_days`), one
per platform per run. They go out on time even if the computer is off. `status` shows how far
each platform is filled (`scheduled_until`). TikTok asks once to keep scheduled videos on its
servers until then; the flow agrees. To change or stop a scheduled video, use the site itself:
TikTok Studio, `instagram.com/scheduled_content` or YouTube Studio. If a scheduler does not
work, the videos are posted at their time instead, while the computer is on.

If the computer goes off or to sleep in the middle of a post, nothing is posted twice. A post
cut off before the last click is made again. After the last click, the account's own list of
videos decides, on every later run. A video still not listed a day later is left out there.

Automated posting may be against a platform's rules. Check them before you turn it on.

## Storage

| Where | What | How long |
| --- | --- | --- |
| `data/flow/library/` | Recitations and backgrounds. `index.csv` lists every recitation. | Kept for reuse |
| `data/flow/ready/` | Finished videos | Until every platform has them |
| `review/` | Held recitations, sorted by reason | Up to 1.5 GB, oldest go first |
| `data/flow/downloads/`, `work/` | Temporary files | A day |
| `data/flow/flow.sqlite3` | The record of everything done | For good |
| `data/browser-profiles/` | Your sign-ins. Treat it like a password. | For good |
| `models/` | Models, outside the 10 GB limit | For good |

At 10 GB, downloading pauses. The most-used backgrounds and recitations are then removed.
Unused ones, and any in a waiting video, are never removed. One batch can go a little over.

A video that one platform never took counts as finished after 14 days (`publish.give_up_days`).

To start over, delete `data/flow/` and `review/`. To back up, copy `data/`, `config/*.local.json`
and `.env`, and keep that copy private.
