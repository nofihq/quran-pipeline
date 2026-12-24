"""How a video opens from black and closes to black, shared by both renderers.

Like a film: the picture is already moving, brightens slowly with a soft start and end,
and the recitation comes in while it is still brightening. At the end the last title
goes first, then the moving picture sinks to black. The first version (0.4 s, linear,
on a frozen frame) looked like a curtain. The recitation itself is never faded.
"""

import re
from math import ceil

FPS = 30
LEAD, RISE = 24, 54              # frames: picture before the recitation; the whole brightening
TAIL, FALL = 66, 57              # picture after the recitation; the darkening (starts 0.1 s after it)
TITLE_IN, TITLE_OUT = 0.35, 0.5  # seconds: the first title arrives by the first sound, the last leaves after it
START, END = LEAD / FPS, TAIL / FPS


def total_frames(duration: float) -> int:
    return LEAD + ceil(duration * FPS - 1e-8) + TAIL


def gain(duration: float) -> str:
    """Brightness 0-1 of frame N as an ffmpeg expression: smoothstep up, smoothstep down."""
    fall = LEAD + ceil(duration * FPS - 1e-8) + 3
    up, down = f"clip(N/{RISE},0,1)", f"clip((N-{fall})/{FALL},0,1)"
    return f"({up}*{up}*(3-2*{up}))*(1-{down}*{down}*(3-2*{down}))"


def picture(duration: float, size: tuple[int, int], inp: str, out: str, live: bool = True) -> str:
    """Graph from pad `inp` to pad `out`. `live`: the picture has footage for the lead and the
    tail; otherwise its first and last frames are held there. The dimming runs at 10 bits and
    is dithered back to 8, so dark skies fade without bands."""
    w, h = size
    n = total_frames(duration)
    hold = "" if live else f"trim=end_frame={n - LEAD - TAIL},tpad=start_mode=clone:start={LEAD}:stop_mode=clone:stop={TAIL},"
    level = f"1023*{gain(duration)}"
    return (f"{inp}{hold}trim=end_frame={n},setpts=round(N/{FPS}/TB),format=yuv420p10le[edge_p];"
            f"color=c=black:s={w}x{h}:r={FPS},format=yuv420p10le,trim=end_frame={n}[edge_k];"
            f"color=c=black:s=16x16:r={FPS},format=yuv420p10le,trim=end_frame={n},"
            f"geq=lum='{level}':cb='{level}':cr='{level}',scale={w}:{h}:flags=neighbor[edge_m];"
            f"[edge_k][edge_p][edge_m]maskedmerge,scale=sws_dither=ed,format=yuv420p{out}")


def sound() -> str:
    return f"adelay={LEAD * 1000 // FPS}:all=1,apad=pad_dur={TAIL / FPS}"


_TIME = re.compile(r"(\d+):(\d\d):(\d\d\.\d\d)")


def _seconds(t: str) -> float:
    h, m, s = _TIME.fullmatch(t.strip()).groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def _stamp(t: float) -> str:
    c = round(max(t, 0) * 100)
    return f"{c // 360000}:{c // 6000 % 60:02d}:{c // 100 % 60:02d}.{c % 100:02d}"


def shift_titles(ass: str, start: float = START) -> str:
    """The same titles on the video's clock. Those on screen from the first sound fade in just
    before it; the last ones stay whole to their end and then fade out slowly."""
    lines = ass.splitlines()
    rows = [(i, l.split(",", 9)) for i, l in enumerate(lines) if l.startswith("Dialogue:")]
    last = max((_seconds(f[2]) for _, f in rows), default=0)
    for i, f in rows:
        a, b = _seconds(f[1]), _seconds(f[2])
        m = re.search(r"\\fade\(255,0,255,(\d+),(\d+),(\d+),(\d+)\)", f[9])
        early = TITLE_IN if m and a < 0.005 else 0.0
        late = TITLE_OUT if m and b > last - 0.005 else 0.0
        if early or late:
            t1, t2, t3, t4 = map(int, m.groups())
            shift = round(early * 1000)
            t2, t3, t4 = (shift if early else t2), t3 + shift, t4 + shift
            if late:
                t3 = shift + round((b - a) * 1000)
                t4 = t3 + round(late * 1000)
            f[9] = f[9].replace(m[0], rf"\fade(255,0,255,{t1},{t2},{t3},{t4})")
        f[1], f[2] = _stamp(a + start - early), _stamp(b + start + late)
        lines[i] = ",".join(f)
    return "\n".join(lines) + "\n"
