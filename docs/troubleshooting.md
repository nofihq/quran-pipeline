# Problems

Start with these two. The first checks the installation, the second lists recent problems.

```bash
python3 scripts/setup.py --check
```

```bash
.venv-flow/bin/python scripts/flow/run.py status
```

| What you see | What to do |
| --- | --- |
| `no accounts to follow` | Set `tiktok_self` or list accounts: [setup, step 3](setup.md#3-your-accounts). |
| `config/flow.local.json is not valid JSON` | Often a missing or extra comma, at the line it names. |
| `Xvfb is not installed` | `sudo apt install xvfb` |
| `Google Chrome is not installed` | Install Chrome itself; Chromium is not used. |
| `nothing is sorted: ... model files are missing` | Run setup again. It downloads what is missing. |
| `CUDA is unavailable` | The NVIDIA driver is missing, or your card is not supported by the pinned PyTorch 2.3.1. Very new cards may need a newer one, which is untested. It never switches to the processor by itself. |
| Out of GPU memory | Close other programs that use the graphics card. |
| `the flow browser profile is busy` | A sign-in window is still open. Close it. |
| `another flow run is in progress` | Nothing is wrong; the other run will finish. |
| `empty or inconsistent following list` | TikTok did not show the list. Run `login`, check you are signed in, and try `follow`. Your accounts are kept. |
| `yt-dlp could not list` or `could not download` | It retries by itself. If it goes on for days, TikTok has probably changed: update `yt-dlp` in `requirements-flow.txt` and run setup again. |
| `no usable picture ... waiting for backgrounds` | Every background is resting, already in a waiting video or too short, or there are none yet. Follow accounts with scenery, or turn on [stock backgrounds](settings.md#stock-backgrounds-stock). |
| `buffer` or `youtube` under `waiting_for_you` | What it says there. Usually the key or the connection has ended: run `connect buffer` or `connect youtube` again. |
| `this file is not for a 'Desktop app' client` | The Google client is of another type. Create one of the type Desktop app. |
| Pexels or Pixabay `refused the key` | Check the key in `.env`. |
| Many recitations in `review/` | Expected for echo, music or talking over the recitation. Each folder has a `reason.json`. |
| A video has wrong subtitles | `flag VIDEO.mp4 "what is wrong"` takes it back. |
| The timer runs but nothing happens | Read the end of `data/flow/tick.log`. |

## Tests

```bash
.venv-flow/bin/python -m unittest discover -s test -p 'test_flow_*.py'
```

```bash
.venv/bin/python -m unittest discover -s test -p 'test_v2_*.py'
```
