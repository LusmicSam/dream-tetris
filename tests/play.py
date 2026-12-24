"""Play the page in a real browser (Chrome, own empty profile). Usage: play.py <shots dir>. Needs trained networks in web/data."""
import subprocess
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

from dream import sim

shots = Path(sys.argv[1]); shots.mkdir(parents=True, exist_ok=True)
srv = subprocess.Popen([sys.executable, "serve.py", "--no-open"], stdout=subprocess.PIPE, text=True, cwd=sim.ROOT)
url = srv.stdout.readline().split()[2]
problems = []


def check(what, ok):
    print(("ok    " if ok else "WRONG ") + what)
    if not ok:
        problems.append(what)


try:
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        page = br.new_page(viewport=dict(width=1180, height=820), device_scale_factor=2)
        page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: problems.append(str(e)))
        page.goto(url)
        page.wait_for_function("globalThis.game")
        st = lambda: page.evaluate("(({real, dream, ...s}) => ({...s, real: [...real], dream: [...dream]}))(game.state)")

        page.click("#pause")
        a = st(); page.wait_for_timeout(1500)
        check("pause stops the clock", st()["real"] == a["real"])
        page.keyboard.press("ArrowLeft")
        check("and the keys", st()["real"] == a["real"])
        page.click("#pause")
        a = st(); page.wait_for_timeout(1000)
        check("pieces fall by themselves", st()["real"] != a["real"])

        # every key press must do in the browser what the C++ rules say it does. The page is read just before and just
        # after its own key handler runs, so a clock tick cannot slip in between.
        page.evaluate("""() => { globalThis.seen = []; const read = () => ({ real: [...game.state.real], next: game.state.next });
            addEventListener("keydown", (e) => seen.push({ key: e.key, before: read() }), true);
            addEventListener("keydown", () => { seen.at(-1).after = read(); }); }""")
        keys = dict(ArrowLeft=1, ArrowRight=2, ArrowUp=3, ArrowDown=0) | {" ": 4}
        for key in list(keys) * 6:
            page.keyboard.press(key)
        seen = page.evaluate("seen")
        right = [sim.step(k["before"]["real"], keys[k["key"]], k["before"]["next"])[0].tolist() == k["after"]["real"] for k in seen]
        check(f"{len(seen)} key presses match the C++ rules", len(seen) == 30 and all(right))
        page.screenshot(path=shots / "1-keys.png")

        page.click("#new"); page.click("#auto")
        for _ in range(120):
            page.wait_for_timeout(500)
            if st()["lines"] >= 12:
                break
        s = st()
        check(f"the AI player clears lines ({s['lines']}) and the dream lasted {s['life']} frames, broke: {s['broke']}", s["lines"] >= 12)
        page.screenshot(path=shots / "2-ai.png")
        for m in page.eval_on_selector_all("#model option", "o => o.map(x => x.value)"):
            page.select_option("#model", m); page.wait_for_timeout(9000)
            s = st(); wrong = sum(x != y for x, y in zip(s["real"], s["dream"]))
            print(f"      {m}: perfect for {s['life']} frames, now {wrong} wrong cells, broke: {s['broke']}")
            page.screenshot(path=shots / f"3-{m}.png")
            page.click("#wake"); a = st()
            check(f"waking up copies the real board ({m})", a["real"] == a["dream"] or a["life"] > 0)
        page.keyboard.press("ArrowLeft")
        check("a key press takes over from the AI", not st()["auto"])

        page.locator("#chart").scroll_into_view_if_needed()
        box = page.locator("#chart svg").bounding_box()
        page.mouse.move(box["x"] + box["width"] * .6, box["y"] + box["height"] * .4)
        page.wait_for_timeout(200)
        page.locator("#results").screenshot(path=shots / "4-results.png")
        page.emulate_media(color_scheme="dark"); page.wait_for_timeout(200)
        page.screenshot(path=shots / "5-dark.png", full_page=True)
        page.emulate_media(color_scheme="light"); page.set_viewport_size(dict(width=390, height=844)); page.wait_for_timeout(200)
        check("no sideways scroll on a phone", page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
        page.screenshot(path=shots / "6-phone.png", full_page=True)
        br.close()
finally:
    srv.terminate()
print("PROBLEMS: " + "; ".join(problems) if problems else "all good")
sys.exit(bool(problems))
