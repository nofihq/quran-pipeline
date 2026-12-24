"""The three publishers' real code, final click included, in a real Chrome against stand-in pages.

Every request is answered here and nothing reaches the internet, so nothing can be posted.
The stand-ins copy the parts of the sites' pages that the publishers use (read on the real pages in
December 2026); what a site does after the click is what each case varies.
"""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "flow"))
import db  # noqa: E402
import post_instagram  # noqa: E402
import post_tiktok  # noqa: E402
import post_youtube  # noqa: E402
import posting  # noqa: E402

CAPTION = "Surah Al-Ma'idah 5:87-88 | Maher Al Muaiqly\n\n#quran #islam"
TITLE = CAPTION.split("\n")[0]
CHANNEL, VIDEO = "UCtestchannel00000000000", "AbCdEfGhIjK"
PUBLISH = "await fetch('/did-publish');"
WINDOW = """const d=document.createElement('div');d.setAttribute('role','dialog');d.innerHTML=`<p>%s</p><button>Cancel</button>
<button id=now>Post now</button>`;document.body.append(d);document.getElementById('now').onclick=async()=>{await fetch('/pressed');%s};"""

TIKTOK = """<script id="x" type="application/json">{"webapp.app-context":{"user":{"uniqueId":"%s"}}}</script>
<input type=file onchange="document.getElementById('up').textContent='Uploaded (1MB)'"><p id=up></p>
<div contenteditable=true style="height:90px;white-space:pre-wrap">v.mp4</div><div data-e2e=video_visibility_container><button>Everyone</button></div>
<button data-e2e=post_video_button id=go>Post</button><script>document.getElementById('go').onclick=async()=>{%s}</script>"""

INSTAGRAM = """<script>/* {"xdt_viewer":{"user":{"username":"me.test"}}} */</script><svg aria-label="New post" width=20 height=20 onclick="d.hidden=false"></svg>
<div id=d role=dialog hidden><h1 id=t>Create new post</h1><input type=file id=f>
<svg id=crop aria-label="Select crop" width=20 height=20 style="display:none" onclick="o.hidden=false"></svg><span id=o hidden>Original</span>
<div id=box contenteditable=true style="height:90px;white-space:pre-wrap" hidden></div>
<button id=n hidden>Next</button><button id=s hidden>Share</button></div><script>
f.onchange=()=>{crop.style.display='';n.hidden=false};let k=0;n.onclick=()=>{t.textContent=['Edit','New reel'][k++];if(k==2){n.hidden=true;s.hidden=false;box.hidden=false}};
s.onclick=async()=>{%s}</script>"""

YOUTUBE = """<ytcp-uploads-dialog style="display:block"><input type=file onchange="r.hidden=false"><div id=r hidden>
<div id=title-textarea><div id=textbox contenteditable=true style="height:30px">v</div></div>
<div id=description-textarea><div id=textbox contenteditable=true style="height:30px">.</div></div>
<tp-yt-paper-radio-button name=VIDEO_MADE_FOR_KIDS_NOT_MFK>No</tp-yt-paper-radio-button>
<a href="https://support.google.com/youtube/answer/72431?hl=en">help</a><a id=link>link</a><div class=progress-label>Checks complete. %s</div>
<button id=next-button onclick="p.hidden=false">Next</button><tp-yt-paper-radio-button id=p name=PUBLIC hidden>Public</tp-yt-paper-radio-button>
<button id=done-button>Publish</button><button aria-label="Save and close">x</button></div></ytcp-uploads-dialog><p>Last video published yesterday</p>
<script>setTimeout(()=>{%s},600);document.getElementById('done-button').onclick=async()=>{%s}</script>"""
LINKED = f"link.href='https://youtube.com/shorts/{VIDEO}'"          # filled in a moment after its place is there


class FinalClick(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from playwright.sync_api import sync_playwright
        cls.pw = sync_playwright().start()
        cls.addClassCleanup(cls.pw.stop)
        cls.chrome = cls.pw.chromium.launch(channel="chrome", headless=True)
        cls.addClassCleanup(cls.chrome.close)

    def run_case(self, platform: str, after_click: str, published: int = 7, link: str = LINKED, checks: str = "No issues found.", **options):
        """(state or error name, how often the site was told to publish, extra windows accepted)"""
        module = {"tiktok": post_tiktok, "instagram": post_instagram, "youtube": post_youtube}[platform]
        site = types.SimpleNamespace(n=published, public=False, publishes=0, pressed=0, clock=0.0)

        def answer(route):
            url = route.request.url
            if url.endswith("/did-publish"):
                site.publishes, site.n, site.public = site.publishes + 1, site.n + 1, True
                body = "ok"
            elif url.endswith("/pressed"):
                site.pressed += 1
                body = "ok"
            elif "tiktokstudio/upload" in url:
                body = TIKTOK % (db.config()["tiktok_self"] or "someone", after_click)
            elif "tiktokstudio/content" in url:
                body = f"<div>Posts {site.n}</div><div>Drafts 2</div>" + f"<p>{TITLE}</p>" * (site.n - published)
            elif url == "https://www.instagram.com/":
                body = INSTAGRAM % after_click
            elif url == "https://www.instagram.com/me.test/":
                body = f"<p>me.test</p><p>{site.n} posts</p><p>85 followers</p>"
            elif url == post_youtube.UPLOAD:
                body = f"<script>location.replace('https://studio.youtube.com/channel/{CHANNEL}/videos/upload?d=ud')</script>"
            elif "videos/upload?d=ud" in url:
                body = YOUTUBE % (checks, link, after_click)
            elif "/videos/" in url:
                body = f"<ytcp-video-row style='display:block'><a href='https://youtube.com/shorts/{VIDEO}'>{TITLE}</a><div>" \
                       f"{'Public' if site.public else 'Draft'}</div></ytcp-video-row>" if url.endswith("/short") else "<p>No content available</p>"
            else:
                return route.abort()
            route.fulfill(status=200, content_type="text/html; charset=utf-8", body=body)

        ctx = self.chrome.new_context()
        self.addCleanup(ctx.close)
        ctx.route("**/*", answer)

        @contextmanager
        def session(**_):
            yield ctx

        from playwright.sync_api import Page
        really = Page.wait_for_timeout

        def quick(page, ms):                              # the publishers' waits pass on a clock of their own
            site.clock += ms / 1000
            really(page, min(ms, 60))

        clock = types.SimpleNamespace(monotonic=lambda: site.clock, sleep=lambda s: None, time=lambda: 0.0)
        with tempfile.TemporaryDirectory() as d:
            video, accounts = Path(d) / "v.mp4", Path(d) / "accounts.json"
            video.write_bytes(b"x")
            accounts.write_text(json.dumps({"instagram": "me.test", "youtube": CHANNEL}))
            with mock.patch.object(module.browser, "session", session), mock.patch.object(module.browser, "shot", return_value="s"), \
                    mock.patch.object(posting, "ACCOUNTS", accounts), mock.patch.object(posting, "time", clock), \
                    mock.patch.object(module, "time", clock, create=True), \
                    mock.patch.object(Page, "wait_for_timeout", quick), mock.patch.object(posting, "sent", False):
                try:
                    state = module.post(video, CAPTION, dry_run=False, **options)["state"]
                except Exception as exc:  # noqa: BLE001 - the case says which it expects
                    state = type(exc).__name__
                self.sent = posting.sent
        return state, site.publishes, site.pressed

    def test_a_published_video_is_posted_with_or_without_a_message(self):
        for platform, message in (("tiktok", "location='/tiktokstudio/content';"),
                                  ("instagram", "document.body.append('Your reel has been shared.');"),
                                  ("youtube", "document.body.append('Short published');")):
            for after in (PUBLISH + message, PUBLISH):
                with self.subTest(platform, after=after):
                    self.assertEqual(self.run_case(platform, after), ("posted", 1, 0))

    def test_a_message_without_the_video_in_the_list_waits_for_the_user(self):
        for platform, after in (("tiktok", "document.body.append('Your video has been uploaded');"),
                                ("tiktok", "location='/tiktokstudio/content';"), ("tiktok", ""),
                                ("instagram", "document.body.append('Your reel has been shared.');"),
                                ("youtube", "document.body.append('Video published');")):
            with self.subTest(platform, after=after):
                self.assertEqual(self.run_case(platform, after)[:2], ("NeedsUser", 0))
                self.assertTrue(self.sent)

    def test_only_an_unfinished_check_is_waved_through(self):
        still = "Continue to post? The check of your video is still in progress."
        self.assertEqual(self.run_case("tiktok", WINDOW % (still, PUBLISH)), ("posted", 1, 1))
        for text in ("Content check: a violation was found. Post anyway?", "Still checking. Your sound may be removed.", "Post this video?",
                     "Still checking. We found a copyright issue."):
            with self.subTest(text):
                self.assertEqual(self.run_case("tiktok", WINDOW % (text, PUBLISH)), ("NeedsUser", 0, 0))

    def test_a_youtube_upload_without_its_address_is_never_published(self):
        self.assertEqual(self.run_case("youtube", PUBLISH, link=""), ("RuntimeError", 0, 0))
        self.assertFalse(self.sent)

    def test_a_claimed_video_is_published_unless_the_settings_say_otherwise(self):
        claim = "Copyright claim found."
        for checks in (claim, "Something new."):
            self.assertEqual(self.run_case("youtube", PUBLISH, checks=checks), ("posted", 1, 0))
        self.assertEqual(self.run_case("youtube", PUBLISH, checks=claim, skip_claimed=True), ("claimed", 0, 0))

    def test_the_daily_upload_limit_is_told_from_other_shades(self):
        shade = "<div id=s style='position:fixed;inset:0;z-index:9'>%s</div>"
        late = "<style>#s{display:none}#title-textarea:focus-within~#s{display:block}</style>"       # only after the first click
        for text, extra, want in (("Daily upload limit reached", "", "Limit"), ("Loading", "", "TimeoutError"),
                                  ("Daily upload limit reached", late, "Limit")):
            page = YOUTUBE.replace("<div id=description-textarea>", extra + shade % text + "<div id=description-textarea>")
            with self.subTest(text, late=bool(extra)), mock.patch.dict(globals(), YOUTUBE=page):
                self.assertEqual(self.run_case("youtube", PUBLISH), (want, 0, 0))
                self.assertFalse(self.sent)

    def test_an_unreadable_list_stops_before_the_click(self):
        with mock.patch.object(posting, "listed", return_value=None):
            self.assertEqual(self.run_case("tiktok", PUBLISH), ("RuntimeError", 0, 0))
        self.assertFalse(self.sent)


if __name__ == "__main__":
    unittest.main()
