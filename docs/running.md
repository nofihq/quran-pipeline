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
  Unfollow to drop them: their unposted pieces are removed. Videos already handed over still go out.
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
| `publish` | Hand finished videos over now |
| `gc` | Clean up now |
| `connect buffer` | Connect TikTok and Instagram for posting |
| `connect youtube [FILE]` | Connect YouTube for posting |
| `login` | Open Chrome to sign in to TikTok, for your following list |
| `flag VIDEO.mp4 "what is wrong"` | Take back a wrong video; it is never made again |

## Posting

TikTok and Instagram are posted through [Buffer](https://buffer.com), YouTube through Google's own
API. Both are free, and you can use only one of them (`publish.platforms`).

**TikTok and Instagram**

1. Make a free Buffer account and connect TikTok and Instagram on its
   [channels page](https://publish.buffer.com/settings/channels). Instagram must be a Business or
   Creator account, or Buffer only sends you reminders.
2. Make a key on the [API page](https://publish.buffer.com/settings/api). It needs `account:read`,
   `posts:read`, `posts:write`, `assets:read` and `assets:write`. Choose the longest expiration.
3. Run `connect buffer` and paste the key.

**YouTube**

1. Open Google's [Personal mode page](https://console.cloud.google.com/auth/overview/personal) with the
   account that owns the channel. Create a new project with a client of the type **Desktop app**, and
   download its JSON file. Personal mode needs no website or review, and the access does not end every
   seven days.
2. [Turn on the YouTube Data API](https://console.cloud.google.com/apis/library/youtube.googleapis.com)
   in that project.
3. Run `connect youtube`. It finds that file in your Downloads or home folder. Tick every box.

YouTube also limits how many videos a channel may upload in a day, and does not say how many. When the
limit is reached, the upload is tried again by itself.

Then watch a few videos in `data/flow/ready/`, and set `"publish": {"enabled": true}` in
`config/flow.local.json`.

Videos are handed over up to a week ahead (`publish.schedule_days`) and go out on time even if the
computer is off. `status` shows how far each platform is filled (`scheduled_until`). To change or stop
one, use Buffer or YouTube Studio.

Nothing is posted twice, also when the computer goes off in the middle. After a failure it tries again
by itself, and the other platforms carry on. A desktop notification appears only when a key or
connection has ended, or when nothing has worked for two days. Click it to put it right.

Automated posting may be against a platform's rules. Check them before you turn it on.

## Storage

| Where | What | How long |
| --- | --- | --- |
| `data/flow/library/` | Recitations and backgrounds. `index.csv` lists every recitation. | Kept for reuse |
| `data/flow/ready/` | Finished videos | Until every platform has them |
| `review/` | Held recitations, sorted by reason | Up to 1.5 GB, oldest go first |
| `data/flow/downloads/`, `work/` | Temporary files | A day |
| `data/flow/flow.sqlite3` | The record of everything done | For good |
| `data/flow/keys.json` | Your posting keys. Treat it like a password. | For good |
| `data/browser-profiles/` | Your TikTok sign-in. Treat it like a password. | For good |
| `models/` | Models, outside the 10 GB limit | For good |

At 10 GB, downloading pauses. The most-used backgrounds and recitations are then removed.
Unused ones, and any in a waiting video, are never removed. One batch can go a little over.

A video that one platform never took counts as finished after 14 days (`publish.give_up_days`).

To start over, delete `data/flow/` and `review/`. To back up, copy `data/`, `config/*.local.json`
and `.env`, and keep that copy private.
