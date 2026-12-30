"""
Isolated Real-Browser Renderer for P15 Design2Code Grading (bench-tc v2).

Replaces the legacy keyword-based rectangle estimator with real headless Chromium/Chrome
rendering under strict network blocking:
  - Discovers local Playwright Chromium / headless shell or system Chrome/Chromium
  - Blocks ALL network access (`--proxy-server=http://127.0.0.1:1`,
    `--host-resolver-rules=MAP * ~NOTFOUND`, strict CSP `default-src 'none'`)
  - Renders HTML locally at TWO viewports (desktop 640x400 + mobile 375x667)
  - Extracts real computed DOM bounding boxes, visible rendered text (`innerText`),
    style/color regions, interactive CTA click verification, and real rendered PNG SSIM
  - If NO safe headless browser is available (or disabled via `BENCH_TC_DISABLE_BROWSER=1`),
    returns explicit `unavailable` status — NEVER fabricates a pass or falls back to keyword guessing.
"""
from __future__ import annotations

import glob
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple

try:
    from PIL import Image  # type: ignore
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


DESKTOP_VIEWPORT = (640, 400)
MOBILE_VIEWPORT = (375, 667)

_STRICT_CSP_META = (
    "<meta http-equiv=\"Content-Security-Policy\" "
    "content=\"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; font-src data:;\">"
)

_DOM_AUDIT_SCRIPT = """
<script>
(function(){
  try {
    var vw = window.innerWidth, vh = window.innerHeight;
    function boxInfo(sel) {
      var el = document.querySelector(sel);
      if (!el) return null;
      var r = el.getBoundingClientRect();
      var cs = window.getComputedStyle(el);
      var visible = r.width >= 10 && r.height >= 10 && cs.display !== 'none' && cs.visibility !== 'hidden' && parseFloat(cs.opacity || '1') > 0.05;
      return {
        tag: el.tagName.toLowerCase(),
        x: Math.round(r.x), y: Math.round(r.y),
        w: Math.round(r.width), h: Math.round(r.height),
        bg: cs.backgroundColor, color: cs.color,
        text: (el.innerText || '').trim().slice(0, 200),
        visible: visible
      };
    }
    var btn = document.querySelector('button, [role="button"], a.btn, input[type="submit"]');
    var btnClicked = false;
    if (btn) {
      btn.addEventListener('click', function(){ btnClicked = true; });
      try { btn.click(); } catch(e) {}
    }
    var header = boxInfo('header, nav, .header');
    var mainCard = boxInfo('main, section, article, .card');
    var button = boxInfo('button, [role="button"], a.btn, input[type="submit"]');
    var report = {
      viewport: [vw, vh],
      scrollWidth: document.documentElement.scrollWidth,
      innerText: (document.body ? (document.body.innerText || '') : '').replace(/\\s+/g, ' ').trim(),
      header: header,
      main_card: mainCard,
      button: button,
      button_interactive: btnClicked,
      element_count: document.querySelectorAll('body *').length
    };
    var tag = document.createElement('script');
    tag.id = '__bench_tc_dom_audit__';
    tag.type = 'application/json';
    tag.textContent = JSON.stringify(report);
    document.body.appendChild(tag);
  } catch (err) {
    var tag = document.createElement('script');
    tag.id = '__bench_tc_dom_audit__';
    tag.type = 'application/json';
    tag.textContent = JSON.stringify({error: String(err)});
    (document.body || document.documentElement).appendChild(tag);
  }
})();
</script>
"""


def find_headless_browser() -> Optional[str]:
    """Find a local Chromium / Chrome headless binary, or None if unavailable/disabled."""
    if os.environ.get("BENCH_TC_DISABLE_BROWSER", "").strip() in ("1", "true", "yes"):
        return None
    env_bin = os.environ.get("BENCH_TC_BROWSER_BIN", "").strip()
    if env_bin and pathlib.Path(env_bin).is_file():
        return env_bin

    # Prefer Playwright bundled Chromium / headless shell (pinned, lightweight, offline)
    home = pathlib.Path.home()
    pw_globs = [
        str(home / "Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-*/chrome-headless-shell"),
        str(home / "Library/Caches/ms-playwright/chromium-*/chrome-mac*/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"),
        str(home / ".cache/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-*/chrome-headless-shell"),
        str(home / ".cache/ms-playwright/chromium-*/chrome-linux/chrome"),
    ]
    for pat in pw_globs:
        matches = sorted(glob.glob(pat), reverse=True)
        for m in matches:
            if os.access(m, os.X_OK):
                return m

    mac_paths = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    ]
    for mp in mac_paths:
        if pathlib.Path(mp).is_file() and os.access(mp, os.X_OK):
            return mp

    for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _inject_offline_sandbox_and_audit(html_src: str) -> str:
    """Wrap or inject strict offline CSP + local font stack + DOM audit probe."""
    src = str(html_src or "").strip()
    # Reject external http(s) resource fetches in HTML by stripping/blocking via CSP
    if "<head" in src.lower():
        src = re.sub(r"(<head[^>]*>)", lambda m: m.group(1) + _STRICT_CSP_META, src, count=1, flags=re.IGNORECASE)
    elif "<html" in src.lower():
        src = re.sub(r"(<html[^>]*>)", lambda m: m.group(1) + "<head>" + _STRICT_CSP_META + "</head>", src, count=1, flags=re.IGNORECASE)
    else:
        src = f"<!doctype html><html><head>{_STRICT_CSP_META}</head><body>{src}</body></html>"

    if "</body>" in src.lower():
        src = re.sub(r"</body>", lambda _m: _DOM_AUDIT_SCRIPT + "</body>", src, count=1, flags=re.IGNORECASE)
    else:
        src = src + _DOM_AUDIT_SCRIPT
    return src


def _browser_common_flags(browser_bin: str, width: int, height: int) -> List[str]:
    is_shell = "headless-shell" in pathlib.Path(browser_bin).name.lower()
    headless_flag = "--headless" if is_shell else "--headless=new"
    return [
        browser_bin,
        headless_flag,
        "--disable-gpu",
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--disable-extensions",
        "--disable-background-networking",
        "--disable-sync",
        "--disable-translate",
        "--no-first-run",
        "--mute-audio",
        "--hide-scrollbars",
        "--proxy-server=http://127.0.0.1:1",
        "--host-resolver-rules=MAP * ~NOTFOUND",
        f"--window-size={width},{height}",
        "--virtual-time-budget=1500",
    ]


def render_html_isolated(
    html_src: str,
    *,
    viewport: Tuple[int, int] = DESKTOP_VIEWPORT,
    browser_bin: Optional[str] = None,
    timeout_s: float = 30.0,
) -> Dict[str, Any]:
    """
    Render an HTML string in an isolated, offline headless Chromium process.
    Returns dict with `available`, `dom`, `gray_32`, `png_bytes`, `error`.
    """
    b = browser_bin or find_headless_browser()
    if not b:
        return {"available": False, "error": "No isolated headless Chromium/Chrome binary found."}

    w, h = viewport
    wrapped = _inject_offline_sandbox_and_audit(html_src)
    with tempfile.TemporaryDirectory(prefix="bench_tc_d2c_") as td:
        root = pathlib.Path(td)
        html_file = root / "index.html"
        shot_file = root / "shot.png"
        html_file.write_text(wrapped, encoding="utf-8")
        file_url = html_file.as_uri()

        # 1. Capture DOM telemetry via --dump-dom
        dom_cmd = [*_browser_common_flags(b, w, h), "--dump-dom", file_url]
        try:
            p_dom = subprocess.run(dom_cmd, capture_output=True, text=True, timeout=timeout_s)
        except Exception as exc:
            return {"available": False, "error": f"Browser DOM render failed: {exc}"}

        dom_data: Dict[str, Any] = {}
        m = re.search(r'<script[^>]*id="__bench_tc_dom_audit__"[^>]*>(.*?)</script>', p_dom.stdout or "", re.DOTALL | re.IGNORECASE)
        if m:
            try:
                dom_data = json.loads(m.group(1))
            except Exception:
                dom_data = {"error": "invalid_dom_json"}
        else:
            return {"available": False, "error": f"Browser did not emit DOM audit (rc={p_dom.returncode})"}

        # 2. Capture screenshot PNG for pixel SSIM
        shot_cmd = [*_browser_common_flags(b, w, h), f"--screenshot={shot_file}", file_url]
        try:
            subprocess.run(shot_cmd, capture_output=True, text=True, timeout=timeout_s)
        except Exception as exc:
            return {"available": False, "error": f"Browser screenshot failed: {exc}"}

        if not shot_file.exists():
            return {"available": False, "error": "Browser did not produce screenshot PNG"}

        png_bytes = shot_file.read_bytes()
        gray_32: Optional[List[List[float]]] = None
        if HAS_PIL:
            im = Image.open(io.BytesIO(png_bytes)).convert("L").resize((32, 32))
            raw_px = im.tobytes()
            gray_32 = [[float(raw_px[r * 32 + c]) for c in range(32)] for r in range(32)]

        return {
            "available": True,
            "dom": dom_data,
            "gray_32": gray_32,
            "png_bytes": png_bytes,
            "viewport": [w, h],
            "browser": pathlib.Path(b).name,
            "error": None,
        }


def _rgb_is_dark(bg_str: str) -> bool:
    m = re.match(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([\d.]+))?", str(bg_str or ""))
    if not m:
        return False
    r, g, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
    a = float(m.group(4)) if m.group(4) is not None else 1.0
    if a < 0.5:
        return False
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return lum < 100.0


def _rgb_is_blueish(bg_str: str) -> bool:
    m = re.match(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([\d.]+))?", str(bg_str or ""))
    if not m:
        return False
    r, g, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
    a = float(m.group(4)) if m.group(4) is not None else 1.0
    return a >= 0.5 and b > r + 40 and b >= 140


def evaluate_design2code_real(
    candidate_html: str,
    *,
    required_text: List[str],
    reference_html: Optional[str] = None,
    ssim_threshold: float = 0.60,
    text_threshold: float = 0.99,
) -> Dict[str, Any]:
    """
    Full real-browser Design2Code evaluation across 2 viewports (desktop + mobile).
    Verifies:
      - Safe offline headless browser available (else `unavailable`)
      - Visible text recall (`innerText`, not hidden HTML!)
      - Real structural DOM elements (`header`, `main`/card, `button`) with non-zero bounding boxes
      - Visual layout order (header above main card, button visible & clickable)
      - Computed visual styling (dark header, blue CTA button)
      - Responsive check on mobile viewport (no extreme horizontal overflow)
      - Real rendered pixel SSIM against reference HTML when provided
    """
    browser_bin = find_headless_browser()
    if not browser_bin:
        return {
            "status": "unavailable",
            "passed": False,
            "score": 0.0,
            "details": "design2code_renderer_unavailable: no isolated headless Chromium/Chrome binary found",
            "submetrics": {"renderer_available": False},
        }

    desk = render_html_isolated(candidate_html, viewport=DESKTOP_VIEWPORT, browser_bin=browser_bin)
    if not desk.get("available"):
        return {
            "status": "unavailable",
            "passed": False,
            "score": 0.0,
            "details": f"design2code_renderer_unavailable: {desk.get('error')}",
            "submetrics": {"renderer_available": False},
        }
    mob = render_html_isolated(candidate_html, viewport=MOBILE_VIEWPORT, browser_bin=browser_bin)
    if not mob.get("available"):
        return {
            "status": "unavailable",
            "passed": False,
            "score": 0.0,
            "details": f"design2code_renderer_unavailable: {mob.get('error')}",
            "submetrics": {"renderer_available": False},
        }

    dom_d = desk["dom"]
    dom_m = mob["dom"]
    vis_txt = str(dom_d.get("innerText") or "")
    hits = sum(1 for tok in required_text if tok.lower() in vis_txt.lower())
    text_recall = hits / max(len(required_text), 1)

    hdr = dom_d.get("header")
    card = dom_d.get("main_card")
    btn = dom_d.get("button")

    mob_vw_list = dom_m.get("viewport") or [MOBILE_VIEWPORT[0]]
    mob_eff_vw = max(int(mob_vw_list[0] or MOBILE_VIEWPORT[0]), MOBILE_VIEWPORT[0])
    checks = {
        "has_visible_header": bool(hdr and hdr.get("visible")),
        "header_dark_bg": bool(hdr and _rgb_is_dark(hdr.get("bg", ""))),
        "has_visible_card": bool(card and card.get("visible")),
        "has_visible_button": bool(btn and btn.get("visible")),
        "button_blue_bg": bool(btn and _rgb_is_blueish(btn.get("bg", ""))),
        "button_interactive": bool(dom_d.get("button_interactive")),
        "header_above_card": bool(hdr and card and hdr["y"] < card["y"] + 5),
        "mobile_no_overflow": bool(dom_m.get("scrollWidth", 9999) <= mob_eff_vw + 24),
        "mobile_elements_visible": bool((dom_m.get("header") or {}).get("visible") and (dom_m.get("button") or {}).get("visible")),
        "text_recall_ok": text_recall >= text_threshold,
    }

    ssim_desk: Optional[float] = None
    ssim_mob: Optional[float] = None
    if reference_html:
        from bench_tc.core.engine import compute_ssim_2d
        ref_d = render_html_isolated(reference_html, viewport=DESKTOP_VIEWPORT, browser_bin=browser_bin)
        ref_m = render_html_isolated(reference_html, viewport=MOBILE_VIEWPORT, browser_bin=browser_bin)
        if ref_d.get("gray_32") and desk.get("gray_32"):
            ssim_desk = compute_ssim_2d(desk["gray_32"], ref_d["gray_32"])
            checks["ssim_desktop_ok"] = ssim_desk >= ssim_threshold
        if ref_m.get("gray_32") and mob.get("gray_32"):
            ssim_mob = compute_ssim_2d(mob["gray_32"], ref_m["gray_32"])
            checks["ssim_mobile_ok"] = ssim_mob >= (ssim_threshold - 0.05)

    passed = all(checks.values())
    failed_checks = [k for k, v in checks.items() if not v]
    submetrics: Dict[str, Any] = {
        "renderer_available": True,
        "browser": desk.get("browser"),
        "text_recall": round(text_recall, 4),
        "ssim_desktop": ssim_desk,
        "ssim_mobile": ssim_mob,
        "checks": checks,
        "viewports": [list(DESKTOP_VIEWPORT), list(MOBILE_VIEWPORT)],
    }
    det = (
        f"PASS browser={desk.get('browser')} text_recall={text_recall:.2f} ssim_d={ssim_desk} ssim_m={ssim_mob}"
        if passed
        else f"FAIL checks={failed_checks} text_recall={text_recall:.2f} ssim_d={ssim_desk} ssim_m={ssim_mob}"
    )
    return {
        "status": "valid",
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "details": det,
        "submetrics": submetrics,
    }
