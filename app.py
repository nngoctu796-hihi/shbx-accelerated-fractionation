import os
import json
import sqlite3
import re
import math
from html import escape as _html_escape
from html.parser import HTMLParser
from datetime import timedelta
from flask import Flask, render_template_string, request, jsonify, session
from werkzeug.security import generate_password_hash, check_password_hash
from modules.bed_no_repop import calc_bed_no_repop
from modules.bed_repop import calc_bed_repop
from modules.regimen_convert import convert_regimen
from modules.schedule_repair import repair_schedule

# ============ INLINE / DISPLAY MATH DELIMITER NORMALIZATION ============
# Keep source $...$ / $$...$$ delimiters intact. Only explicit \( ... \)
# and \[ ... \] text delimiters are converted to the dollar form because
# the page's primary content and chatbot output use dollar delimiters.
_MATH_RAW_TAGS = {"script", "style", "textarea", "pre", "code", "noscript"}
_MATH_VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr"
}


def _is_escaped_delimiter(value: str, index: int) -> bool:
    slashes = 0
    j = index - 1
    while j >= 0 and value[j] == "\\":
        slashes += 1
        j -= 1
    return (slashes % 2) == 1


def _find_unescaped_delimiter(value: str, delimiter: str, start: int) -> int:
    pos = value.find(delimiter, start)
    while pos >= 0:
        if not _is_escaped_delimiter(value, pos):
            return pos
        pos = value.find(delimiter, pos + len(delimiter))
    return -1


def _normalize_math_delimiters_in_text(value: str) -> str:
    """Canonicalize TeX delimiters to $...$ and $$...$$.

    Existing dollar delimiters are kept byte-for-byte. Explicit \\( ... \\)
    and \\[ ... \\] are converted to dollar delimiters. This keeps all static
    page math on the same delimiters MathJax is configured to process and
    avoids the literal-slash regression seen after language changes.
    """
    if not value:
        return value
    out = []
    i = 0
    plain_start = 0
    while i < len(value):
        if _is_escaped_delimiter(value, i):
            i += 1
            continue
        if value.startswith(r"\(", i):
            opening, closing, replacement = r"\(", r"\)", "$"
        elif value.startswith(r"\[", i):
            opening, closing, replacement = r"\[", r"\]", "$$"
        elif value.startswith("$$", i):
            end = _find_unescaped_delimiter(value, "$$", i + 2)
            i = end + 2 if end >= 0 else i + 2
            continue
        elif value[i] == "$":
            end = _find_unescaped_delimiter(value, "$", i + 1)
            i = end + 1 if end >= 0 else i + 1
            continue
        else:
            i += 1
            continue

        end = _find_unescaped_delimiter(value, closing, i + len(opening))
        if end < 0:
            i += len(opening)
            continue
        out.append(value[plain_start:i])
        out.append(replacement)
        out.append(value[i + len(opening):end])
        out.append(replacement)
        i = end + len(closing)
        plain_start = i
    if not out:
        return value
    out.append(value[plain_start:])
    return "".join(out)


def _wrap_math_spans(value: str) -> str:
    """Wrap each TeX expression so the language switcher never edits its source.

    MathJax still sees the original delimiters inside the span. The wrapper is
    intentionally added server-side, before MathJax and before EN/VIE
    translation, so text replacements can never split or rewrite a formula.
    """
    if not value:
        return value
    out = []
    i = 0
    plain_start = 0
    while i < len(value):
        if _is_escaped_delimiter(value, i):
            i += 1
            continue

        display_math = False
        if value.startswith("$$", i):
            opening, closing = "$$", "$$"
            display_math = True
        elif value.startswith(r"\(", i):
            opening, closing = r"\(", r"\)"
        elif value.startswith(r"\[", i):
            opening, closing = r"\[", r"\]"
            display_math = True
        elif value[i] == "$":
            opening, closing = "$", "$"
        elif value.startswith(r"\begin{", i):
            match = re.match(r"\\begin\{([A-Za-z]+\*?)\}", value[i:])
            if not match:
                i += 1
                continue
            opening = match.group(0)
            closing = r"\end{" + match.group(1) + "}"
            display_math = True
        else:
            i += 1
            continue

        end = _find_unescaped_delimiter(value, closing, i + len(opening))
        if end < 0:
            i += len(opening)
            continue

        out.append(_html_escape(value[plain_start:i], quote=False))
        expression = value[i:end + len(closing)]
        wrapper_class = "math-preserve math-preserve-display" if display_math else "math-preserve"
        out.append(f'<span class="{wrapper_class}" data-math-preserve="true">')
        out.append(_html_escape(expression, quote=False))
        out.append('</span>')
        i = end + len(closing)
        plain_start = i

    if not out:
        return _html_escape(value, quote=False)
    out.append(_html_escape(value[plain_start:], quote=False))
    return "".join(out)


class _MathDelimiterHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.stack = []

    def handle_starttag(self, tag, attrs):
        self.parts.append(self.get_starttag_text())
        if tag.lower() not in _MATH_VOID_TAGS:
            self.stack.append(tag.lower())

    def handle_startendtag(self, tag, attrs):
        self.parts.append(self.get_starttag_text())

    def handle_endtag(self, tag):
        self.parts.append(f"</{tag}>")
        tag = tag.lower()
        if tag in self.stack:
            # HTMLParser is tolerant of optional/malformed closing tags.
            idx = len(self.stack) - 1 - self.stack[::-1].index(tag)
            self.stack = self.stack[:idx]

    def handle_data(self, data):
        if any(tag in _MATH_RAW_TAGS for tag in self.stack):
            self.parts.append(data)
        else:
            normalized = _normalize_math_delimiters_in_text(data)
            self.parts.append(_wrap_math_spans(normalized))

    def handle_entityref(self, name):
        self.parts.append(f"&{name};")

    def handle_charref(self, name):
        self.parts.append(f"&#{name};")

    def handle_comment(self, data):
        self.parts.append(f"<!--{data}-->")

    def handle_decl(self, decl):
        self.parts.append(f"<!{decl}>")

    def unknown_decl(self, data):
        self.parts.append(f"<![{data}]>")

    def handle_pi(self, data):
        self.parts.append(f"<?{data}>")


def _normalize_math_html(content: str) -> str:
    """Normalize explicit TeX delimiters while preserving existing dollar math."""
    parser = _MathDelimiterHTMLParser()
    parser.feed(str(content or ""))
    parser.close()
    return "".join(parser.parts)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "shbx-radiobio-nhom8-secret-key-2026")
app.permanent_session_lifetime = timedelta(days=30)

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
SQLITE_PATH = os.environ.get(
    "SQLITE_DB_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "radiobio_accounts.db"),
)

_PG_MOD = None
if DATABASE_URL:
    if DATABASE_URL.startswith("postgres://"):
        DATABASE_URL = "postgresql://" + DATABASE_URL[len("postgres://"):]
    try:
        import psycopg2 as _PG_MOD
    except ImportError:
        _PG_MOD = None


def _use_pg():
    return bool(DATABASE_URL and _PG_MOD is not None)


def _db_conn():
    if _use_pg():
        return _PG_MOD.connect(DATABASE_URL)
    conn = sqlite3.connect(SQLITE_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def _init_db():
    conn = _db_conn()
    try:
        cur = conn.cursor()
        if _use_pg():
            cur.execute(
                '''
                CREATE TABLE IF NOT EXISTS users (
                    username_key TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                '''
            )
            cur.execute(
                '''
                CREATE TABLE IF NOT EXISTS calc_history (
                    id SERIAL PRIMARY KEY,
                    username_key TEXT NOT NULL,
                    path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    calc_time TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                '''
            )
        else:
            cur.execute(
                '''
                CREATE TABLE IF NOT EXISTS users (
                    username_key TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                '''
            )
            cur.execute(
                '''
                CREATE TABLE IF NOT EXISTS calc_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username_key TEXT NOT NULL,
                    path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    calc_time TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                '''
            )
        conn.commit()
    finally:
        conn.close()


_init_db()


def _ph():
    return "%s" if _use_pg() else "?"


def _get_user_history(username_key, limit=30):
    conn = _db_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"SELECT path, title, calc_time, params_json FROM calc_history WHERE username_key = {_ph()} ORDER BY id DESC LIMIT {_ph()}",
            (username_key, limit),
        )
        rows = cur.fetchall()
        items = []
        for r in rows:
            try:
                params = json.loads(r[3] or "{}")
            except Exception:
                params = {}
            items.append({"path": r[0], "title": r[1], "time": r[2], "params": params})
        return items
    finally:
        conn.close()

BASE_HTML = """
<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <meta name="theme-color" content="#14308f">
  <title>Accelerated Fractionation — LQ & BED Calculator</title>
  <link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22><text y=%22.9em%22 font-size=%2290%22>☢️</text></svg>">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">

  <!-- THƯ VIỆN VẼ ĐỒ THỊ CHART.JS -->
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

  <script>
    (function () {
      try {
        var t = localStorage.getItem('theme');
        if (!t) { t = window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'; }
        document.documentElement.setAttribute('data-theme', t);
      } catch (e) {
        document.documentElement.setAttribute('data-theme', 'light');
      }
    })();
  </script>

  <script>
    window.MathJax = {
      tex: { inlineMath: [['$', '$'], ['\\\\(', '\\\\)']] }
    };
  </script>
  <script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
  <style>
    /* ============ DESIGN TOKENS ============ */
    :root {
      --bg: #f3f5fb;
      --bg-glow-1: rgba(47, 91, 255, 0.10);
      --bg-glow-2: rgba(14, 165, 233, 0.09);
      --surface: #ffffff;
      --surface-2: #f7f9ff;
      --surface-3: #eef2fd;
      --border: #e2e8f4;
      --border-strong: #c9d3e8;
      --text: #18233d;
      --ink: #0b1b3a;
      --muted: #5a6a86;
      --primary: #2f5bff;
      --primary-soft: #eaf0ff;
      --warn-bg: #fff8e6;
      --warn-border: #f5a524;
      --warn-text: #7a4a05;
      --err-bg: #fff0f0;
      --err-border: #e5484d;
      --err-text: #992a2e;
      --input-bg: #ffffff;
      --code-bg: #eef2fb;
      --grad: linear-gradient(135deg, #1d4ed8 0%, #0ea5e9 100%);
      --shadow-md: 0 12px 32px -14px rgba(30, 50, 110, 0.28);
      --shadow-lg: 0 34px 70px -38px rgba(30, 50, 110, 0.45);
      --radius: 22px;
      color-scheme: light;
    }
    [data-theme="dark"] {
      --bg: #070b19;
      --bg-glow-1: rgba(47, 91, 255, 0.18);
      --bg-glow-2: rgba(14, 165, 233, 0.14);
      --surface: #0e1530;
      --surface-2: #121b3a;
      --surface-3: #18234a;
      --border: #1e2a52;
      --border-strong: #2c3c6e;
      --text: #dfe6f7;
      --ink: #f3f6ff;
      --muted: #93a1c2;
      --primary: #7b97ff;
      --primary-soft: #16224d;
      --warn-bg: rgba(245, 165, 36, 0.10);
      --warn-text: #f3d49b;
      --err-bg: rgba(229, 72, 77, 0.10);
      --err-text: #ffb4b6;
      --input-bg: #0a1128;
      --code-bg: #172146;
      --shadow-md: 0 14px 34px -14px rgba(0, 0, 0, 0.7);
      --shadow-lg: 0 34px 70px -34px rgba(0, 0, 0, 0.8);
      color-scheme: dark;
    }

    /* ============ BASE ============ */
    * { box-sizing: border-box; }
    html { scroll-behavior: smooth; }
    body {
      margin: 0;
      position: relative;
      font-family: 'Be Vietnam Pro', system-ui, -apple-system, 'Segoe UI', sans-serif;
      font-size: 15px;
      line-height: 1.65;
      color: var(--text);
      background: var(--bg);
      -webkit-font-smoothing: antialiased;
      text-rendering: optimizeLegibility;
      transition: background-color 0.3s ease, color 0.3s ease;
    }
    body::before {
      content: "";
      position: fixed;
      inset: 0;
      z-index: -1;
      pointer-events: none;
      background:
        radial-gradient(900px 520px at 88% -4%, var(--bg-glow-1), transparent 60%),
        radial-gradient(760px 520px at -8% 42%, var(--bg-glow-2), transparent 60%);
    }
    ::selection { background: rgba(47, 91, 255, 0.28); }
    :focus-visible { outline: 3px solid rgba(47, 91, 255, 0.45); outline-offset: 2px; }
    strong { font-weight: 700; color: var(--ink); }
    mjx-container { color: inherit; }

    .progress {
      position: fixed;
      top: 0; left: 0;
      height: 3px;
      width: 0;
      z-index: 100;
      background: linear-gradient(90deg, #06b6d4, #2563eb, #1d4ed8);
    }

    /* ============ INSTITUTION HEADER ============ */
    .institution-header {
      position: relative;
      z-index: 60;
      width: 100%;
      background: #ffffff;
      border-bottom: 1px solid #d9e7f4;
      box-shadow: 0 5px 22px rgba(16, 62, 105, 0.07);
    }
    .institution-inner {
      width: min(100%, 1760px);
      min-height: 88px;
      margin: 0 auto;
      padding: 10px clamp(16px, 2.4vw, 34px);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 22px;
    }
    .brand-lockup {
      min-width: 0;
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .brand-logo {
      width: 58px;
      height: 58px;
      flex: 0 0 58px;
      display: grid;
      place-items: center;
      padding: 4px;
      overflow: hidden;
      border: 1px solid #e5edf6;
      border-radius: 12px;
      background: #fff;
      box-shadow: 0 3px 10px rgba(22, 70, 116, 0.08);
    }
    .brand-logo img {
      display: block;
      width: 100%;
      height: 100%;
      object-fit: contain;
    }
    /* Hai logo là liên kết tới website chính thức của trường và bộ môn. */
    .brand-logo-link {
      color: inherit;
      text-decoration: none;
      cursor: pointer;
      transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    }
    .brand-logo-link:hover {
      transform: translateY(-2px);
      border-color: #8bbce2;
      box-shadow: 0 7px 17px rgba(19, 91, 151, 0.18);
    }
    .brand-logo-link:focus-visible {
      outline: 3px solid rgba(38, 137, 211, 0.55);
      outline-offset: 3px;
    }
    @media (prefers-reduced-motion: reduce) {
      .brand-logo-link { transition: none; }
      .brand-logo-link:hover { transform: none; }
    }
    .brand-divider {
      width: 1px;
      height: 48px;
      margin: 0 2px;
      background: #d7e3ef;
    }
    .brand-copy {
      min-width: 0;
      display: flex;
      flex-direction: column;
      gap: 5px;
      color: #153b63;
    }
    .brand-copy strong {
      color: #153b63;
      font-size: clamp(11px, 1vw, 13px);
      line-height: 1.35;
      font-weight: 800;
      letter-spacing: 0.025em;
    }
    .brand-copy span {
      color: #45627f;
      font-size: clamp(9px, 0.88vw, 11px);
      line-height: 1.45;
      font-weight: 700;
      letter-spacing: 0.025em;
    }
    .header-actions {
      display: flex;
      align-items: center;
      gap: 12px;
      flex: 0 0 auto;
    }
    .theme-toggle {
      width: 48px;
      height: 48px;
      display: grid;
      place-items: center;
      border: 1px solid #d9e8f5;
      border-radius: 15px;
      background: #f2f8fd;
      color: #155f9d;
      cursor: pointer;
      transition: transform 0.22s ease, background 0.22s ease, box-shadow 0.22s ease;
    }
    .theme-toggle:hover {
      transform: translateY(-2px);
      background: #e4f2fd;
      box-shadow: 0 7px 18px rgba(23, 94, 151, 0.13);
    }
    .theme-toggle svg { width: 20px; height: 20px; }
    /* Biểu tượng trạng thái: sáng = mặt trời, tối = mặt trăng */
    .theme-toggle .sun { display: block; }
    .theme-toggle .moon { display: none; }
    [data-theme="dark"] .theme-toggle .sun { display: none; }
    [data-theme="dark"] .theme-toggle .moon { display: block; }

    /* ============ APP WORKSPACE ============ */
    .workspace {
      width: min(100%, 1840px);
      margin: 0 auto;
      padding: 20px 20px 0;
      display: grid;
      grid-template-columns: 252px minmax(0, 1fr);
      align-items: start;
      gap: 22px;
    }
    .sidebar-shell {
      min-width: 0;
      padding-bottom: 8px;
    }
    .sidebar-panel {
      position: sticky;
      top: 18px;
      height: auto;
      min-height: 0;
      max-height: calc(100vh - 36px);
      display: flex;
      flex-direction: column;
      overflow-x: hidden;
      overflow-y: auto;
      border: 1px solid #dce8f3;
      border-radius: 21px;
      background: #ffffff;
      box-shadow: 0 14px 34px rgba(20, 66, 108, 0.08);
    }
    .sidebar-caption {
      padding: 18px 18px 9px;
      color: #244e75;
      font-size: 11px;
      line-height: 1.3;
      font-weight: 800;
      letter-spacing: 0.11em;
    }
    .nav-wrap {
      position: static;
      z-index: 1;
      width: 100%;
      max-width: none;
      margin: 0;
      padding: 2px 12px 12px;
    }
    nav {
      display: flex;
      flex-direction: column;
      gap: 6px;
      padding: 0;
      overflow: visible;
      border: 0;
      border-radius: 0;
      background: transparent;
      box-shadow: none;
      cursor: default;
    }
    nav a {
      width: 100%;
      min-height: 44px;
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 8px 11px;
      border: 1px solid transparent;
      border-radius: 12px;
      white-space: normal;
      text-decoration: none;
      color: #526b85;
      font-size: 12.2px;
      line-height: 1.45;
      font-weight: 650;
      transition: background 0.2s ease, color 0.2s ease, transform 0.2s ease, border-color 0.2s ease;
    }
    nav a svg {
      width: 18px;
      height: 18px;
      flex: 0 0 18px;
      color: #47749b;
    }
    nav a:hover {
      color: #0e5d9e;
      background: #eef7ff;
      border-color: #d7eaf9;
      transform: translateX(2px);
    }
    nav a.active {
      color: #ffffff;
      background: linear-gradient(115deg, #1264a8 0%, #2388c8 100%);
      border-color: #1e7cba;
      box-shadow: 0 8px 18px rgba(20, 105, 168, 0.22);
    }
    nav a.active svg { color: #ffffff; }
    /* Hạt nhân trang trí nằm trực tiếp trên nền sidebar, không có ô/card phía sau */
    .sidebar-illustration {
      position: relative;
      flex: 0 0 auto;
      min-height: 0;
      margin: 12px 0 5px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: flex-end;
      gap: 5px;
      padding: 5px 4px 11px;
      overflow: visible;
      border: 0;
      border-radius: 0;
      color: #7ca9cd;
      background: transparent;
      box-shadow: none;
    }
    .sidebar-illustration::before,
    .sidebar-illustration::after { content: none !important; display: none !important; }
    .sidebar-atom {
      display: block;
      width: min(132px, 84%);
      height: 108px;
      color: #6e9fc8;
      opacity: 0.42;
      filter: drop-shadow(0 5px 9px rgba(73, 139, 187, 0.10));
    }
    .sidebar-illustration span {
      position: relative;
      z-index: 1;
      padding: 0;
      color: #527fa5;
      font-size: 8.5px;
      font-weight: 800;
      letter-spacing: 0.105em;
      text-align: center;
      background: transparent;
    }

    /* ============ HERO BANNER ============ */
    .main-area {
      min-width: 0;
      padding: 0 0 28px;
    }
    header.hero {
      position: relative;
      isolation: isolate;
      overflow: hidden;
      margin: 0 0 22px;
      padding: clamp(22px, 2.6vw, 34px);
      border: 1px solid rgba(81, 159, 213, 0.48);
      border-radius: 20px;
      color: #ffffff;
      background:
        radial-gradient(460px 230px at 88% 5%, rgba(95, 202, 255, 0.30), transparent 68%),
        radial-gradient(360px 220px at 2% 110%, rgba(57, 160, 226, 0.27), transparent 68%),
        linear-gradient(116deg, #0d3d70 0%, #075d9c 56%, #087cba 100%);
      box-shadow: 0 15px 34px rgba(10, 66, 111, 0.18);
    }
    header.hero::before {
      content: "";
      position: absolute;
      z-index: -1;
      inset: 0;
      opacity: 0.22;
      background-image:
        linear-gradient(rgba(255, 255, 255, 0.12) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255, 255, 255, 0.12) 1px, transparent 1px);
      background-size: 38px 38px;
      -webkit-mask-image: linear-gradient(105deg, transparent 10%, #000 100%);
      mask-image: linear-gradient(105deg, transparent 10%, #000 100%);
      pointer-events: none;
    }
    .header-inner {
      position: relative;
      display: grid;
      grid-template-columns: minmax(0, 1.08fr) minmax(270px, 0.92fr);
      gap: clamp(22px, 3vw, 38px);
      align-items: center;
    }
    .hero-copy { min-width: 0; }
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 9px;
      max-width: 100%;
      padding: 7px 13px;
      border: 1px solid rgba(196, 232, 255, 0.28);
      border-radius: 999px;
      background: rgba(4, 28, 56, 0.24);
      color: #e4f5ff;
      font-size: 10.5px;
      font-weight: 800;
      letter-spacing: 0.075em;
      -webkit-backdrop-filter: blur(8px);
      backdrop-filter: blur(8px);
    }
    .badge::before {
      content: "";
      width: 8px;
      height: 8px;
      flex: 0 0 8px;
      border-radius: 50%;
      background: #5de3df;
      box-shadow: 0 0 0 4px rgba(93, 227, 223, 0.13);
    }
    header.hero h1 {
      margin: 18px 0 12px;
      color: #ffffff;
      font-size: clamp(24px, 2.8vw, 36px);
      line-height: 1.18;
      font-weight: 800;
      letter-spacing: -0.025em;
    }
    header.hero h1 .hl {
      color: #aee6ff;
      background: none;
      -webkit-text-fill-color: currentColor;
    }
    header.hero p {
      max-width: 62ch;
      margin: 0;
      color: rgba(233, 246, 255, 0.91);
      font-size: 14px;
      line-height: 1.65;
    }
    header.hero p.hero-disclaimer {
      margin-top: 9px;
      color: rgba(205, 229, 247, 0.78);
      font-size: 11.5px;
      font-style: italic;
      line-height: 1.5;
    }
    /* ============ DARK THEME: BLUE / DEEP BLUE ============ */
    [data-theme="dark"] .institution-header {
      background: #071a30;
      border-bottom-color: #183b5c;
      box-shadow: 0 5px 24px rgba(0, 0, 0, 0.24);
    }
    [data-theme="dark"] .brand-logo {
      border-color: rgba(183, 218, 244, 0.22);
      background: #f8fbff;
      box-shadow: 0 3px 12px rgba(0, 0, 0, 0.24);
    }
    [data-theme="dark"] .brand-divider { background: #31516f; }
    [data-theme="dark"] .brand-copy,
    [data-theme="dark"] .brand-copy strong { color: #e5f3ff; }
    [data-theme="dark"] .brand-copy span { color: #a9c7df; }
    [data-theme="dark"] .theme-toggle {
      border-color: #285378;
      background: #102f4e;
      color: #d7edff;
    }
    [data-theme="dark"] .theme-toggle:hover { background: #17436b; }
    [data-theme="dark"] .sidebar-panel {
      border-color: #1b4264;
      background: #0a213b;
      box-shadow: 0 15px 36px rgba(0, 0, 0, 0.25);
    }
    [data-theme="dark"] .sidebar-caption { color: #c5e1f6; }
    [data-theme="dark"] nav a { color: #a9c5dc; }
    [data-theme="dark"] nav a svg { color: #8db7d7; }
    [data-theme="dark"] nav a:hover {
      color: #e9f6ff;
      background: #123758;
      border-color: #21547d;
    }
    [data-theme="dark"] nav a.active {
      color: #ffffff;
      background: linear-gradient(115deg, #07568f 0%, #087bb4 100%);
      border-color: #1682bd;
      box-shadow: 0 8px 20px rgba(0, 86, 145, 0.26);
    }
    [data-theme="dark"] .sidebar-illustration {
      color: #82b9df;
      background: transparent;
      box-shadow: none;
    }
    [data-theme="dark"] .sidebar-illustration span { color: #9ac7e8; background: transparent; }
    [data-theme="dark"] header.hero {
      border-color: #1d5c88;
      background:
        radial-gradient(460px 230px at 88% 5%, rgba(17, 112, 173, 0.30), transparent 68%),
        radial-gradient(360px 220px at 2% 110%, rgba(13, 82, 137, 0.25), transparent 68%),
        linear-gradient(116deg, #061a31 0%, #082b4c 58%, #08436b 100%);
      box-shadow: 0 15px 36px rgba(0, 0, 0, 0.28);
    }

    /* ============ LAYOUT / CARD ============ */
    .container { width: 100%; max-width: none; margin: 0; padding: 0 0 26px; }
    .card {
      position: relative;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 36px 38px 40px;
      box-shadow: var(--shadow-lg);
      overflow-wrap: break-word;
      animation: rise 0.6s cubic-bezier(0.2, 0.7, 0.2, 1) both;
    }
    .card::before {
      content: "";
      position: absolute;
      top: -1px; left: 38px; right: 38px;
      height: 3px;
      border-radius: 0 0 6px 6px;
      background: var(--grad);
    }
    .card-header { margin-bottom: 28px; }
    .card-header h2 {
      margin: 0;
      font-size: clamp(21px, 2.5vw, 28px);
      line-height: 1.25;
      font-weight: 800;
      letter-spacing: -0.015em;
      color: var(--ink);
    }
    .subtitle {
      margin: 14px 0 0;
      padding: 13px 18px;
      font-size: 14.5px;
      color: var(--muted);
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-left: 3px solid var(--primary);
      border-radius: 6px 14px 14px 6px;
    }
    .card p { margin: 0 0 12px; }
    .card-header + p { font-size: 15.5px; }
    .card > h4 {
      margin: 30px 0 12px !important;
      font-size: 16px;
      font-weight: 700;
      color: var(--ink) !important;
    }

    /* Bố cục 2 cột chuẩn (2 trên 2 dưới cho 4 modules) */
    .grid-2, .grid-3 { display: grid; gap: 18px; }
    .grid-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .grid-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }

    /* ============ PANELS ============ */
    .sub-panel {
      position: relative;
      padding: 22px 22px 20px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 18px;
      transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
    }
    .sub-panel::before {
      content: "";
      position: absolute;
      top: -1px; left: 22px;
      width: 44px; height: 3px;
      border-radius: 0 0 4px 4px;
      background: rgb(var(--pc, 47, 91, 255));
    }
    .sub-panel:hover { transform: translateY(-3px); box-shadow: var(--shadow-md); border-color: var(--border-strong); }
    .sub-panel:has(input):hover { transform: none; }
    .sub-panel h4 {
      display: flex;
      align-items: center;
      gap: 10px;
      margin: 0 0 16px;
      padding-bottom: 12px;
      font-size: 15px;
      font-weight: 700;
      color: var(--ink);
      border-bottom: 1px dashed var(--border-strong);
    }
    .sub-panel h4::before {
      content: "";
      flex: none;
      width: 9px; height: 9px;
      border-radius: 50%;
      background: rgb(var(--pc, 47, 91, 255));
      box-shadow: 0 0 0 4px rgba(var(--pc, 47, 91, 255), 0.18);
    }
    .sub-panel p { color: var(--muted); }
    .grid-2 > .sub-panel:nth-child(1), .grid-3 > .sub-panel:nth-child(1) { --pc: 47, 91, 255; }
    .grid-2 > .sub-panel:nth-child(2), .grid-3 > .sub-panel:nth-child(2) { --pc: 6, 182, 212; }
    .grid-2 > .sub-panel:nth-child(3), .grid-3 > .sub-panel:nth-child(3) { --pc: 14, 165, 233; }
    .grid-2 > .sub-panel:nth-child(4), .grid-3 > .sub-panel:nth-child(4) { --pc: 16, 185, 129; }

    /* ============ FORM ============ */
    .field { margin-bottom: 15px; }
    .field:last-child { margin-bottom: 0; }
    label {
      display: block;
      margin-bottom: 7px;
      font-size: 12.8px;
      font-weight: 600;
      letter-spacing: 0.01em;
      color: var(--muted);
    }
    input {
      width: 100%;
      height: 46px;
      padding: 10px 14px;
      border: 1.5px solid var(--border-strong);
      border-radius: 12px;
      background: var(--input-bg);
      color: var(--text);
      font-family: 'JetBrains Mono', ui-monospace, 'SF Mono', Menlo, monospace;
      font-size: 14.5px;
      font-weight: 500;
      font-variant-numeric: tabular-nums;
      transition: border-color 0.2s ease, box-shadow 0.2s ease, background 0.2s ease;
    }
    input:hover { border-color: var(--primary); }
    input:focus {
      outline: none;
      border-color: var(--primary);
      box-shadow: 0 0 0 4px rgba(47, 91, 255, 0.16);
    }

    .btn-row { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin-top: 26px; }
    button.btn-primary {
      position: relative;
      display: inline-flex;
      align-items: center;
      gap: 10px;
      padding: 14px 26px;
      border: none;
      border-radius: 14px;
      background: var(--grad);
      color: #fff;
      font-family: inherit;
      font-size: 14.5px;
      font-weight: 700;
      cursor: pointer;
      box-shadow: 0 14px 28px -12px rgba(47, 91, 255, 0.8), inset 0 1px 0 rgba(255, 255, 255, 0.28);
      transition: transform 0.2s ease, box-shadow 0.2s ease, filter 0.2s ease;
    }
    button.btn-primary::after { content: "→"; font-size: 16px; transition: transform 0.2s ease; }
    button.btn-primary:hover {
      transform: translateY(-2px);
      filter: brightness(1.07);
      box-shadow: 0 20px 34px -12px rgba(47, 91, 255, 0.85), inset 0 1px 0 rgba(255, 255, 255, 0.28);
    }
    button.btn-primary:hover::after { transform: translateX(4px); }
    button.btn-primary:active { transform: translateY(0); }
    button.btn-primary.loading { pointer-events: none; opacity: 0.88; }
    button.btn-primary.loading::after {
      content: "";
      width: 16px; height: 16px;
      border: 2px solid rgba(255, 255, 255, 0.4);
      border-top-color: #fff;
      border-radius: 50%;
      animation: spin 0.7s linear infinite;
    }
    a.btn-secondary {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 12.5px 18px;
      border: 1.5px solid var(--border-strong);
      border-radius: 14px;
      color: var(--muted);
      font-size: 13.5px;
      font-weight: 600;
      text-decoration: none;
      transition: all 0.2s ease;
    }
    a.btn-secondary::before { content: "↺"; font-size: 16px; transition: transform 0.4s ease; }
    a.btn-secondary:hover { color: var(--primary); border-color: var(--primary); background: var(--primary-soft); }
    a.btn-secondary:hover::before { transform: rotate(-180deg); }

    /* ============ RESULTS ============ */
    .result-section { position: relative; margin-top: 36px; padding-top: 32px; scroll-margin-top: 96px; }
    .result-section::before {
      content: "";
      position: absolute;
      top: 0; left: 0; right: 0;
      height: 1px;
      background: linear-gradient(90deg, transparent, var(--border-strong), transparent);
    }
    .result-section > :not(.kpi-grid) { animation: rise 0.6s cubic-bezier(0.2, 0.7, 0.2, 1) both; }
    .result-section > :nth-child(3) { animation-delay: 0.10s; }
    .result-section > :nth-child(4) { animation-delay: 0.18s; }
    .result-section > :nth-child(5) { animation-delay: 0.26s; }

    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin-bottom: 24px;
    }
    .kpi {
      --k: 47, 91, 255;
      position: relative;
      overflow: hidden;
      padding: 20px 20px 18px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 18px;
      transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
      animation: rise 0.6s cubic-bezier(0.2, 0.7, 0.2, 1) both;
    }
    .kpi:nth-child(2) { --k: 37, 99, 235; animation-delay: 0.08s; }
    .kpi:nth-child(3) { --k: 37, 99, 235; animation-delay: 0.16s; }
    .kpi:nth-child(4) { --k: 37, 99, 235; animation-delay: 0.24s; }
    .kpi::before {
      content: "";
      position: absolute;
      top: 0; left: 0; right: 0;
      height: 3px;
      background: rgb(var(--k));
    }
    .kpi::after {
      content: "";
      position: absolute;
      top: -34px; right: -34px;
      width: 120px; height: 120px;
      border-radius: 50%;
      display: none;
      pointer-events: none;
    }
    .kpi:hover { transform: translateY(-3px); box-shadow: var(--shadow-md); border-color: rgba(var(--k), 0.45); }
    .kpi .kpi-label {
      position: relative;
      font-size: 11.5px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--muted);
    }
    .kpi .kpi-label mjx-container { font-size: 115% !important; }
    .kpi .kpi-value {
      position: relative;
      margin-top: 10px;
      line-height: 1.1;
      font-weight: 800;
      color: var(--ink);
      font-size: 28px;
      letter-spacing: -0.02em;
    }
    .kpi .kpi-value .num { font-variant-numeric: tabular-nums; }
    .kpi .kpi-value .unit {
      margin-left: 6px;
      font-size: 14px;
      font-weight: 600;
      letter-spacing: 0;
      color: rgb(var(--k));
    }

    /* ============ TABLES ============ */
    .table-wrap {
      margin-top: 16px;
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 16px;
      background: var(--surface);
    }
    table { width: 100%; min-width: 560px; margin-top: 12px; border-collapse: separate; border-spacing: 0; font-size: 14px; }
    .table-wrap table { margin-top: 0; }
    th, td { padding: 14px 18px; text-align: left; vertical-align: middle; border-bottom: 1px solid var(--border); }
    th {
      background: var(--surface-3);
      color: var(--ink);
      font-size: 13px;
      font-weight: 700;
    }
    td:first-child { font-weight: 600; color: var(--ink); }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: var(--surface-2); }
    td strong { color: var(--primary); }

    /* ============ CHART BOX ============ */
    .chart-box {
      margin-top: 28px;
      padding: 22px 24px 20px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 18px;
    }
    .chart-box h4 {
      margin: 0 0 6px;
      font-size: 15.5px;
      font-weight: 700;
      color: var(--ink);
    }
    .chart-box .chart-sub {
      margin: 0 0 14px;
      font-size: 13px;
      color: var(--muted);
    }
    .chart-canvas-wrap {
      position: relative;
      height: 330px;
      width: 100%;
    }

    /* ============ FORMULA / NOTE / ERROR ============ */
    .formula-box {
      margin-top: 20px;
      padding: 20px 24px;
      font-size: 14.5px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 18px;
    }
    .formula-box h4 {
      display: flex;
      align-items: center;
      gap: 10px;
      margin: 0 0 16px;
      font-size: 14.5px;
      font-weight: 700;
      color: var(--ink);
    }
    .formula-box h4::before {
      content: "ƒ";
      flex: none;
      width: 26px; height: 26px;
      display: grid;
      place-items: center;
      border-radius: 8px;
      background: var(--grad);
      color: #fff;
      font: italic 700 15px/1 Georgia, 'Times New Roman', serif;
    }
    .formula-box ul { display: grid; gap: 16px; margin: 0; padding: 0; list-style: none; }
    .formula-box li { position: relative; padding-left: 24px; overflow: visible; }
    .formula-box li::before {
      content: "";
      position: absolute;
      left: 4px; top: 0.75em;
      width: 8px; height: 8px;
      border-radius: 50%;
      background: var(--grad);
    }
    .math-pill {
      display: inline-block;
      max-width: 100%;
      margin-top: 6px;
      padding: 12px 18px;
      line-height: 1.85;
      border: 1px solid var(--border);
      border-radius: 12px;
      background: var(--surface);
      color: var(--ink);
      overflow-x: auto;
      overflow-y: hidden;
      vertical-align: middle;
    }
    .math-pill mjx-container {
      margin: 2px 0 !important;
      overflow: visible !important;
    }
    .nobr { white-space: nowrap; }
    .mini-eq {
      margin-top: 12px;
      padding: 14px 16px;
      min-height: 76px;
      display: flex;
      align-items: center;
      justify-content: center;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--ink);
      font-size: 13px;
      overflow: visible;
    }
    .mini-eq mjx-container {
      margin: 0 !important;
      max-width: 100%;
      overflow: visible !important;
    }
    @media (max-width: 640px) {
      .mini-eq { font-size: 11.5px; overflow-x: auto; overflow-y: hidden; justify-content: flex-start; }
    }

    /* ============ VALIDATION, SHARED DATASET & REPORT EXPORT ============ */
    .field input.input-invalid {
      border-color: var(--err-border) !important;
      background: var(--err-bg) !important;
      box-shadow: 0 0 0 3px rgba(229, 72, 77, 0.14);
    }
    .field-error {
      display: flex;
      align-items: center;
      gap: 6px;
      margin-top: 6px;
      color: var(--err-text);
      font-size: 12.5px;
      font-weight: 650;
      line-height: 1.4;
    }
    .form-error-banner {
      display: none;
      align-items: center;
      gap: 10px;
      margin-top: 14px;
      padding: 12px 16px;
      border-radius: 12px;
      border: 1px solid var(--err-border);
      background: var(--err-bg);
      color: var(--err-text);
      font-size: 13.5px;
      font-weight: 700;
    }
    .form-error-banner.show { display: flex; }
    .form-error-dot {
      width: 20px;
      height: 20px;
      border-radius: 999px;
      background: var(--err-border);
      color: #fff;
      font-size: 12px;
      font-weight: 800;
      display: inline-grid;
      place-items: center;
      flex: none;
    }
    .btn-primary.btn-disabled {
      opacity: 0.55;
      cursor: not-allowed;
      filter: grayscale(0.15);
    }

    .shared-regimen-card {
      margin-top: 22px;
      padding: 18px 20px;
      border-radius: 18px;
      border: 1px solid var(--border);
      background: var(--surface-2);
    }
    .shared-regimen-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 12px;
      border-radius: 999px;
      background: rgba(16, 185, 129, 0.13);
      color: #0f8a5f;
      font-size: 12px;
      font-weight: 800;
      margin-bottom: 12px;
    }
    [data-theme="dark"] .shared-regimen-pill { color: #6ee7b7; }
    .shared-regimen-summary {
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 12px 14px;
      border-radius: 13px;
      border: 1px solid rgba(16, 185, 129, 0.30);
      background: rgba(16, 185, 129, 0.08);
      margin-bottom: 14px;
    }
    .shared-check-ico {
      width: 28px;
      height: 28px;
      border-radius: 999px;
      background: #10b981;
      color: #fff;
      display: grid;
      place-items: center;
      flex: none;
    }
    .shared-check-ico svg { width: 16px; height: 16px; }
    .shared-regimen-title { font-size: 13.5px; font-weight: 800; color: var(--ink); }
    .shared-regimen-vals {
      font-family: 'Be Vietnam Pro', system-ui, -apple-system, 'Segoe UI', sans-serif;
      font-size: 13.5px;
      color: var(--ink);
      margin-top: 4px;
      line-height: 1.5;
    }
    .shared-regimen-vals .math-sym {
      font-family: 'Times New Roman', Georgia, serif;
      font-style: italic;
      font-size: 1.08em;
      font-weight: 500;
    }
    .shared-regimen-vals .math-sep {
      margin: 0 7px;
      color: var(--muted);
      font-weight: 700;
    }
    .shared-module-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
    }
    @media (max-width: 780px) {
      .shared-module-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .shared-mod-btn {
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 7px;
      padding: 13px 10px;
      border-radius: 13px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--ink);
      font-family: inherit;
      font-size: 12.5px;
      font-weight: 700;
      text-align: center;
      cursor: pointer;
      transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease, background 0.18s ease;
    }
    .shared-mod-btn:hover {
      transform: translateY(-2px);
      border-color: var(--primary);
      box-shadow: 0 8px 20px -12px rgba(47, 91, 255, 0.45);
    }
    .shared-mod-btn.is-current {
      border-color: var(--primary);
      background: var(--primary-soft);
      color: var(--primary);
    }
    .shared-mod-btn svg { width: 20px; height: 20px; color: var(--primary); }

    .report-export-box {
      margin-top: 22px;
      padding: 16px 20px;
      border-radius: 16px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .report-export-label {
      font-size: 14px;
      font-weight: 800;
      color: var(--ink);
    }
    .report-export-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
    }
    .btn-export {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 10px 16px;
      border-radius: 11px;
      border: 0;
      color: #fff;
      font-family: inherit;
      font-size: 13px;
      font-weight: 700;
      cursor: pointer;
      transition: transform 0.18s ease, filter 0.18s ease;
    }
    .btn-export:hover { transform: translateY(-1px); filter: brightness(1.06); }
    .btn-export svg { width: 16px; height: 16px; }
    .btn-export-pdf { background: #dc2626; }
    .btn-export-csv { background: #16a34a; }
    .btn-export-print { background: #1e293b; }
    .kpi-label .var-paren {
      text-transform: none;
      letter-spacing: 0;
      font-weight: 700;
      margin-left: 3px;
      white-space: nowrap;
    }
    .kpi-label .var-paren em { font-style: italic; }
    .kpi-label .var-paren sub { font-size: 0.72em; margin-right: 1px; }

    .tissue-selector-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 16px;
      padding: 12px 16px;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: var(--surface-2);
    }
    .tissue-selector-label {
      font-size: 13.5px;
      font-weight: 800;
      color: var(--ink);
    }
    .tissue-pills {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .tissue-pill {
      padding: 8px 14px;
      border-radius: 10px;
      border: 1px solid var(--border-strong);
      background: var(--surface);
      color: var(--muted);
      font-family: inherit;
      font-size: 13px;
      font-weight: 700;
      cursor: pointer;
      transition: all 0.18s ease;
    }
    .tissue-pill:hover { border-color: var(--primary); color: var(--primary); }
    .tissue-pill.active {
      background: var(--grad);
      border-color: transparent;
      color: #ffffff;
      box-shadow: 0 6px 16px -8px rgba(47, 91, 255, 0.55);
    }
    .tissue-grid-single {
      display: grid;
      grid-template-columns: minmax(0, 560px);
      gap: 16px;
    }
    .tissue-panel.is-hidden { display: none !important; }


    @media print {
      .institution-header, .sidebar-shell, .hero, .progress, .auth-backdrop,
      form, .shared-regimen-card, .report-export-box, footer { display: none !important; }
      .workspace { display: block !important; padding: 0 !important; margin: 0 !important; }
      .container, .card { box-shadow: none !important; border: 0 !important; padding: 0 !important; margin: 0 !important; }
      body { background: #fff !important; color: #111 !important; }
      .chart-canvas-wrap { height: 280px !important; }
    }
    .note, .error-box {
      position: relative;
      margin-top: 20px;
      padding: 16px 20px 16px 56px;
      font-size: 14px;
      border-radius: 16px;
    }
    .note::before, .error-box::before {
      position: absolute;
      left: 18px; top: 16px;
      width: 25px; height: 25px;
      border-radius: 50%;
      color: #fff;
      text-align: center;
      font: 700 14px/25px Georgia, 'Times New Roman', serif;
    }
    .note {
      background: var(--warn-bg);
      border: 1px solid rgba(245, 165, 36, 0.35);
      border-left: 4px solid var(--warn-border);
      color: var(--warn-text);
    }
    .note::before { content: "i"; font-style: italic; background: var(--warn-border); }
    .note strong { color: inherit; }
    .error-box {
      background: var(--err-bg);
      border: 1px solid rgba(229, 72, 77, 0.35);
      border-left: 4px solid var(--err-border);
      color: var(--err-text);
      scroll-margin-top: 96px;
      animation: rise 0.5s cubic-bezier(0.2, 0.7, 0.2, 1) both;
    }
    .error-box::before { content: "!"; background: var(--err-border); }
    .error-box strong { color: inherit; }

    /* ============ FOOTER ============ */
    footer {
      max-width: 1120px;
      margin: 0 auto;
      padding: 0 20px 40px;
      text-align: center;
      font-size: 12.8px;
      color: var(--muted);
    }
    footer .foot {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 12px;
      padding-top: 26px;
      border-top: 1px solid var(--border);
    }
    footer .mark { width: 30px; height: 30px; opacity: 0.9; }

    /* ============ KEYFRAMES ============ */
    @keyframes rise { from { opacity: 0; transform: translateY(16px); } to { opacity: 1; transform: none; } }
    @keyframes fadein { to { opacity: 1; } }
    @keyframes draw { to { stroke-dashoffset: 0; } }
    @keyframes spin { to { transform: rotate(360deg); } }
    @keyframes pulse {
      0% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.65); }
      100% { box-shadow: 0 0 0 10px rgba(52, 211, 153, 0); }
    }

    /* ============ RESPONSIVE ============ */
    @media (max-width: 1120px) {
      .workspace { grid-template-columns: 226px minmax(0, 1fr); gap: 16px; padding: 16px 16px 0; }
      .sidebar-caption { padding-left: 16px; }
      .nav-wrap { padding-left: 9px; padding-right: 9px; }
      nav a { padding: 9px 10px; font-size: 11.8px; }
      .header-inner { grid-template-columns: minmax(0, 1fr) minmax(230px, 0.82fr); gap: 22px; }
    }
    @media (max-width: 820px) {
      .institution-inner { min-height: 78px; gap: 12px; }
      .brand-logo { width: 49px; height: 49px; flex-basis: 49px; }
      .brand-copy strong { font-size: 10.5px; }
      .brand-copy span { font-size: 9px; }
      .workspace { grid-template-columns: 1fr; gap: 14px; padding: 14px 14px 0; }
      .sidebar-shell { padding: 0; }
      .sidebar-panel {
        position: static;
        height: auto;
        min-height: 0;
        max-height: none;
      }
      .sidebar-caption { padding: 13px 16px 8px; }
      .nav-wrap { padding: 0 10px 10px; }
      nav { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }
      nav a { min-height: 42px; font-size: 11.5px; }
      .sidebar-illustration { display: none; }
      .main-area { padding-bottom: 20px; }
      header.hero { margin-bottom: 16px; }
      .header-inner { grid-template-columns: 1fr; gap: 18px; }
    }
    @media (max-width: 520px) {
      .institution-inner { padding: 9px 10px; }
      .brand-lockup { gap: 6px; }
      .brand-logo { width: 39px; height: 39px; flex-basis: 39px; padding: 2px; border-radius: 9px; }
      .brand-divider { height: 36px; margin: 0; }
      .brand-copy { gap: 3px; }
      .brand-copy strong { font-size: 8.4px; line-height: 1.3; }
      .brand-copy span { font-size: 7.5px; line-height: 1.35; }
      .theme-toggle { width: 39px; height: 39px; border-radius: 12px; }
      .theme-toggle svg { width: 17px; height: 17px; }
      .workspace { padding: 10px 10px 0; }
      nav { grid-template-columns: 1fr; }
      nav a { min-height: 38px; padding: 8px 10px; }
      header.hero { padding: 20px 17px; border-radius: 16px; }
      header.hero h1 { font-size: 24px; }
      header.hero p { font-size: 13px; }
      .container { padding-bottom: 18px; }
      .card { padding: 26px 18px 30px; border-radius: 18px; }
      .card::before { left: 18px; right: 18px; }
      .kpi .kpi-value { font-size: 25px; }
      button.btn-primary, a.btn-secondary { width: 100%; justify-content: center; }
    }
    @media (max-width: 640px) {
      .card { padding: 26px 18px 30px; border-radius: 18px; }
      .card::before { left: 18px; right: 18px; }
      .kpi .kpi-value { font-size: 25px; }
      button.btn-primary, a.btn-secondary { width: 100%; justify-content: center; }
    }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after { animation: none !important; transition: none !important; scroll-behavior: auto !important; }
    }
    @media print {
      .progress, .sidebar-shell, .theme-toggle, .btn-row { display: none !important; }
      .workspace { display: block; padding: 0; }
      .main-area { padding: 0; }
      header.hero { padding: 16px 20px; background: #14308f !important; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
      body::before { display: none; }
      .card { box-shadow: none; animation: none; }
    }
  
    /* ============ HERO: BỐ CỤC GIỐNG MẪU, ẢNH GIỮ ĐÚNG TỶ LỆ ============ */
    :root {
      --hero-scene: url("data:image/webp;base64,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");
    }

    header.hero {
      position: relative;
      isolation: isolate;
      display: flex;
      align-items: center;
      min-height: clamp(280px, 22vw, 330px);
      padding: clamp(28px, 3.1vw, 44px);
      margin-bottom: 22px;
      overflow: hidden;
      border: 1px solid rgba(124, 202, 246, 0.42);
      border-radius: 20px;
      color: #fff;
      background-color: #073d78;
      background-image: linear-gradient(112deg, #062653 0%, #07548d 55%, #0876ae 100%);
      box-shadow: 0 16px 38px rgba(5, 42, 89, 0.22);
    }

    /* Lớp phủ xanh liền mạch, tối hơn phía sau chữ. */
    header.hero::before {
      content: "";
      position: absolute;
      z-index: 0;
      inset: 0;
      background:
        linear-gradient(90deg,
          rgba(2, 16, 48, 0.24) 0%,
          rgba(3, 31, 70, 0.16) 48%,
          rgba(3, 41, 78, 0.02) 100%),
        linear-gradient(0deg, rgba(2, 17, 49, 0.10), transparent 58%);
      pointer-events: none;
    }

    /* Ảnh máy nằm ở nửa phải, giữ nguyên tỷ lệ 3:1; không dùng 100% 100%. */
    header.hero::after {
      content: "";
      position: absolute;
      z-index: 0;
      top: 0;
      right: 0;
      bottom: 0;
      width: 70%;
      background-image: var(--hero-scene);
      background-repeat: no-repeat;
      background-size: auto 100%;
      background-position: right center;
      -webkit-mask-image: linear-gradient(90deg,
        transparent 0%,
        rgba(0, 0, 0, 0.32) 12%,
        rgba(0, 0, 0, 0.82) 28%,
        #000 43%);
      mask-image: linear-gradient(90deg,
        transparent 0%,
        rgba(0, 0, 0, 0.32) 12%,
        rgba(0, 0, 0, 0.82) 28%,
        #000 43%);
      pointer-events: none;
    }

    .header-inner {
      position: relative;
      z-index: 1;
      display: flex;
      align-items: center;
      width: 100%;
      min-height: 205px;
    }

    .hero-copy {
      position: relative;
      z-index: 1;
      width: 62%;
      max-width: 760px;
      min-width: 0;
    }

    .badge {
      background: rgba(3, 29, 70, 0.52);
      border-color: rgba(171, 226, 255, 0.30);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }

    header.hero h1 {
      max-width: 760px;
      margin: 17px 0 12px;
      font-size: clamp(27px, 2.9vw, 40px);
      line-height: 1.14;
      letter-spacing: -0.028em;
      text-shadow: 0 2px 18px rgba(0, 15, 45, 0.24);
    }

    header.hero h1 .hl {
      color: #a8eaff;
      -webkit-text-fill-color: currentColor;
    }

    header.hero p {
      max-width: 61ch;
      color: rgba(239, 249, 255, 0.94);
      text-shadow: 0 1px 10px rgba(0, 15, 45, 0.26);
    }

    header.hero p.hero-disclaimer {
      color: rgba(211, 234, 250, 0.84);
    }

    [data-theme="dark"] header.hero {
      background-image: linear-gradient(112deg, #03152f 0%, #052a4d 55%, #06446c 100%);
    }

    [data-theme="dark"] header.hero::before {
      background:
        linear-gradient(90deg,
          rgba(1, 10, 31, 0.38) 0%,
          rgba(2, 18, 44, 0.24) 48%,
          rgba(2, 26, 51, 0.08) 100%),
        linear-gradient(0deg, rgba(1, 10, 31, 0.12), transparent 58%);
    }

    [data-theme="dark"] header.hero::after {
      opacity: 0.90;
      filter: brightness(0.88) saturate(0.92);
    }

    @media (max-width: 1120px) {
      header.hero { min-height: 280px; }
      .hero-copy { width: 66%; }
      header.hero::after { width: 72%; }
    }

    @media (max-width: 820px) {
      header.hero { min-height: 305px; }
      .header-inner { min-height: 0; }
      .hero-copy { width: 76%; max-width: 76%; }
      header.hero::after { width: 82%; }
    }

    @media (max-width: 520px) {
      header.hero {
        min-height: 365px;
        padding: 24px 18px;
        border-radius: 16px;
        align-items: flex-start;
      }
      .header-inner { min-height: 0; align-items: flex-start; }
      .hero-copy { width: 100%; max-width: 100%; }
      header.hero::before {
        background: linear-gradient(180deg,
          rgba(2, 16, 48, 0.46) 0%,
          rgba(2, 19, 51, 0.30) 48%,
          rgba(2, 17, 49, 0.08) 100%);
      }
      header.hero::after {
        top: auto;
        left: 0;
        right: 0;
        bottom: 0;
        width: 100%;
        height: 54%;
        background-position: right bottom;
        -webkit-mask-image: linear-gradient(180deg, transparent 0%, rgba(0, 0, 0, 0.62) 27%, #000 58%);
        mask-image: linear-gradient(180deg, transparent 0%, rgba(0, 0, 0, 0.62) 27%, #000 58%);
      }
      .badge { font-size: 9px; letter-spacing: 0.045em; }
      header.hero h1 {
        max-width: 100%;
        margin-top: 15px;
        font-size: clamp(24px, 7vw, 30px);
      }
      header.hero p { max-width: 42ch; font-size: 12.5px; }
      header.hero p.hero-disclaimer { font-size: 10.5px; }
    }

    @media print {
      header.hero {
        background: linear-gradient(112deg, #062653, #0876ae) !important;
        -webkit-print-color-adjust: exact;
        print-color-adjust: exact;
      }
      header.hero::after { display: none !important; }
    }


    /* ============ ĐĂNG NHẬP & LỊCH SỬ TÍNH TOÁN ============ */
    .history-wrap { position: relative; }
    .auth-avatar {
      width: 22px;
      height: 22px;
      border-radius: 999px;
      overflow: hidden;
      display: inline-grid;
      place-items: center;
      background: rgba(255, 255, 255, 0.24);
      color: #ffffff;
      font-size: 11px;
      font-weight: 800;
      flex: none;
    }
    .auth-avatar img { width: 100%; height: 100%; object-fit: cover; display: block; }
    .google-signin-wrap {
      display: flex;
      justify-content: center;
      margin-bottom: 12px;
      min-height: 40px;
    }
    .auth-divider {
      display: flex;
      align-items: center;
      gap: 10px;
      margin: 10px 0 14px;
      color: var(--muted);
      font-size: 11.5px;
      font-weight: 600;
    }
    .auth-divider::before, .auth-divider::after {
      content: "";
      flex: 1;
      height: 1px;
      background: var(--border);
    }
    .auth-account-card {
      display: flex;
      flex-direction: column;
      align-items: center;
      text-align: center;
      gap: 8px;
      padding: 16px 12px 6px;
    }
    .auth-account-avatar {
      width: 58px;
      height: 58px;
      border-radius: 999px;
      overflow: hidden;
      display: grid;
      place-items: center;
      background: var(--grad);
      color: #fff;
      font-size: 22px;
      font-weight: 800;
      box-shadow: 0 8px 20px rgba(47, 91, 255, 0.25);
    }
    .auth-account-avatar img { width: 100%; height: 100%; object-fit: cover; display: block; }
    .auth-account-name { font-size: 16px; font-weight: 800; color: var(--ink); }
    .auth-account-email { font-size: 13px; color: var(--muted); word-break: break-all; }
    .auth-account-meta {
      margin-top: 4px;
      padding: 6px 12px;
      border-radius: 999px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      font-size: 12px;
      color: var(--muted);
      font-weight: 600;
    }
    .btn-logout {
      width: 100%;
      margin-top: 12px;
      padding: 11px 16px;
      border-radius: 12px;
      border: 1px solid var(--err-border);
      background: var(--err-bg);
      color: var(--err-text);
      font-family: inherit;
      font-size: 13.5px;
      font-weight: 700;
      cursor: pointer;
      transition: filter 0.18s ease, transform 0.18s ease;
    }
    
    .auth-backup-row {
      width: 100%;
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
      margin-top: 10px;
    }
    .btn-backup {
      padding: 9px 10px;
      border-radius: 11px;
      border: 1px solid var(--border-strong);
      background: var(--surface-2);
      color: var(--ink);
      font-family: inherit;
      font-size: 12.5px;
      font-weight: 700;
      cursor: pointer;
      transition: background 0.18s ease, border-color 0.18s ease;
    }
    .btn-backup:hover { background: var(--surface-3); border-color: var(--primary); }
    .auth-restore-link {
      margin-top: 12px;
      text-align: center;
    }
    .auth-restore-link button {
      background: none;
      border: 0;
      color: var(--primary);
      font-family: inherit;
      font-size: 12.5px;
      font-weight: 700;
      cursor: pointer;
      text-decoration: underline;
    }

    .btn-logout:hover { filter: brightness(0.97); transform: translateY(-1px); }
    .history-login-cta {
      margin-top: 10px;
      padding: 8px 14px;
      border-radius: 10px;
      border: 0;
      background: linear-gradient(115deg, #1264a8 0%, #2388c8 100%);
      color: #fff;
      font-family: inherit;
      font-size: 12.5px;
      font-weight: 700;
      cursor: pointer;
    }
    .history-login-cta:hover { filter: brightness(1.06); }

    .hdr-btn {
      height: 44px;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 0 14px;
      border: 1px solid #d9e8f5;
      border-radius: 13px;
      background: #f2f8fd;
      color: #155f9d;
      font-family: inherit;
      font-size: 13px;
      font-weight: 700;
      cursor: pointer;
      transition: transform 0.2s ease, background 0.2s ease, box-shadow 0.2s ease;
    }
    .hdr-btn:hover {
      transform: translateY(-1px);
      background: #e4f2fd;
      box-shadow: 0 6px 16px rgba(23, 94, 151, 0.13);
    }
    .hdr-btn svg { width: 17px; height: 17px; flex: none; }
    .hdr-btn.btn-auth-primary {
      background: linear-gradient(115deg, #1264a8 0%, #2388c8 100%);
      border-color: #1e7cba;
      color: #ffffff;
    }
    .hdr-btn.btn-auth-primary:hover { filter: brightness(1.06); }
    .hist-badge {
      min-width: 20px;
      height: 20px;
      padding: 0 6px;
      border-radius: 999px;
      background: #2f5bff;
      color: #fff;
      font-size: 11px;
      font-weight: 700;
      display: inline-grid;
      place-items: center;
    }
    .history-dropdown {
      position: absolute;
      top: calc(100% + 10px);
      right: 0;
      width: min(350px, 88vw);
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      box-shadow: var(--shadow-lg);
      padding: 14px;
      z-index: 120;
      display: none;
    }
    .history-dropdown.open { display: block; animation: rise 0.22s ease both; }
    .history-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding-bottom: 10px;
      margin-bottom: 8px;
      border-bottom: 1px solid var(--border);
    }
    .history-head-title {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 14px;
      font-weight: 700;
      color: var(--ink);
    }
    .history-head-title svg { width: 18px; height: 18px; color: var(--primary); }
    .history-clear {
      border: none;
      background: transparent;
      color: var(--primary);
      font-family: inherit;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
    }
    .history-clear:hover { text-decoration: underline; }
    .history-list {
      display: flex;
      flex-direction: column;
      gap: 4px;
      max-height: 280px;
      overflow-y: auto;
    }
    .history-item {
      width: 100%;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 9px 10px;
      border: none;
      border-radius: 10px;
      background: transparent;
      color: var(--text);
      font-family: inherit;
      font-size: 13px;
      text-align: left;
      cursor: pointer;
      transition: background 0.18s ease;
    }
    .history-item:hover { background: var(--surface-2); }
    .history-item-left { display: flex; align-items: center; gap: 9px; min-width: 0; }
    .history-dot { width: 8px; height: 8px; border-radius: 50%; background: #2f5bff; flex: none; }
    .history-item-text { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .history-item-text strong { color: var(--ink); font-weight: 700; }
    .history-item-time { color: var(--muted); font-size: 12px; }
    .history-chevron { color: var(--muted); font-weight: 700; flex: none; }
    .history-empty {
      padding: 14px 8px;
      text-align: center;
      font-size: 13px;
      color: var(--muted);
    }

    /* Modal Đăng nhập / Đăng ký */
    .auth-backdrop {
      position: fixed;
      inset: 0;
      z-index: 200;
      background: rgba(7, 16, 36, 0.55);
      backdrop-filter: blur(4px);
      display: none;
      place-items: center;
      padding: 16px;
    }
    .auth-backdrop.open { display: grid; }
    .auth-modal {
      width: min(410px, 100%);
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 24px 24px 22px;
      box-shadow: var(--shadow-lg);
      animation: rise 0.25s ease both;
    }
    .auth-modal-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 14px;
    }
    .auth-modal-head h3 { margin: 0; font-size: 18px; font-weight: 800; color: var(--ink); }
    .auth-close {
      width: 32px; height: 32px;
      border: 1px solid var(--border);
      border-radius: 10px;
      background: var(--surface-2);
      color: var(--muted);
      font-size: 18px;
      cursor: pointer;
    }
    .auth-tabs {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
      padding: 4px;
      margin-bottom: 16px;
      border-radius: 12px;
      background: var(--surface-2);
      border: 1px solid var(--border);
    }
    .auth-tab {
      padding: 8px;
      border: none;
      border-radius: 9px;
      background: transparent;
      color: var(--muted);
      font-family: inherit;
      font-size: 13px;
      font-weight: 700;
      cursor: pointer;
    }
    .auth-tab.active { background: var(--surface); color: var(--primary); box-shadow: 0 2px 8px rgba(0,0,0,0.08); }
    .auth-msg { font-size: 12.5px; margin: 8px 0 0; min-height: 18px; color: var(--err-text); }

    /* Biểu đồ mini D(1) trong Hero Banner */
    .hero-mini-chart {
      margin-top: 16px;
      width: min(275px, 100%);
      padding: 10px 12px 8px;
      border-radius: 14px;
      border: 1px solid rgba(196, 232, 255, 0.30);
      background: rgba(6, 26, 56, 0.52);
      backdrop-filter: blur(8px);
      -webkit-backdrop-filter: blur(8px);
      box-shadow: 0 8px 20px rgba(2, 16, 44, 0.25);
    }
    .hero-mini-chart svg { display: block; width: 100%; height: auto; }

    /* Danh sách 5 chữ R dạng gạch đầu dòng */
    .r5-list {
      margin: 8px 0 2px;
      padding-left: 18px;
      list-style: disc !important;
      display: grid !important;
      gap: 5px !important;
    }
    .r5-list li { padding-left: 2px !important; }
    .r5-list li::before { display: none !important; }
    /* In English mode, keep the canonical English names only.
       Vietnamese glosses remain visible exactly as before in VIE mode. */
    html[lang="en"] .r5-list .r5-vi-gloss { display: none !important; }

    [data-theme="dark"] .hdr-btn {
      border-color: #285378;
      background: #102f4e;
      color: #d7edff;
    }
    [data-theme="dark"] .hdr-btn:hover { background: #17436b; }
    [data-theme="dark"] .hdr-btn.btn-auth-primary {
      background: linear-gradient(115deg, #07568f 0%, #087bb4 100%);
      border-color: #1682bd;
      color: #ffffff;
    }
    @media (max-width: 640px) {
      .hdr-btn span.hdr-label { display: none; }
      .hdr-btn { padding: 0 11px; height: 40px; }
    }
    /* ============ LANGUAGE SWITCH ============ */
    .language-switch {
      display:inline-flex; align-items:center; gap:2px; padding:4px;
      border:1px solid var(--border-strong); border-radius:12px;
      background:var(--surface-2); box-shadow:0 3px 10px rgba(20,60,100,.06);
    }
    .language-option {
      min-width:38px; height:30px; padding:0 8px; border:0; border-radius:8px;
      background:transparent; color:var(--muted); font:800 10px/1 'Be Vietnam Pro',sans-serif;
      letter-spacing:.04em; cursor:pointer; transition:background .18s ease,color .18s ease,transform .18s ease;
    }
    .language-option:hover { color:var(--primary); background:var(--primary-soft); }
    .language-option.active { color:#fff; background:linear-gradient(115deg,#1264a8 0%,#2388c8 100%); border:1px solid #1e7cba; box-shadow:0 3px 9px rgba(18,100,168,.24); }
    [data-theme="dark"] .language-switch { border-color:var(--border); background:var(--surface-2); }
    @media(max-width:520px) {
      .language-switch { padding:3px; gap:1px; border-radius:10px; }
      .language-option { min-width:31px; height:28px; padding:0 5px; font-size:9px; }
    }


    /* ============ DESKTOP LAYOUT NORMALIZATION ============
       Giữ tỷ lệ sidebar/banner đồng nhất giữa các laptop.
       Desktop: sidebar hiển thị toàn bộ menu + hình nguyên tử, không cuộn nội bộ. */
    @media (min-width: 821px) {
      .workspace {
        grid-template-columns: clamp(250px, 18.8vw, 340px) minmax(0, 1fr) !important;
        gap: clamp(14px, 1.25vw, 22px) !important;
      }

      .sidebar-shell {
        position: sticky !important;
        top: clamp(10px, 1vw, 18px) !important;
        height: auto !important;
        min-height: 0 !important;
        max-height: none !important;
        overflow: visible !important;
        align-self: start !important;
        gap: 0 !important;
      }

      .sidebar-panel {
        position: relative !important;
        top: auto !important;
        height: auto !important;
        min-height: 0 !important;
        max-height: none !important;
        flex: 0 0 auto !important;
        overflow: visible !important;
        border-radius: clamp(14px, 1.15vw, 21px) !important;
      }

      .sidebar-caption {
        padding: clamp(12px, .95vw, 18px) clamp(14px, .95vw, 18px) clamp(6px, .45vw, 9px) !important;
        font-size: clamp(10px, .62vw, 11px) !important;
      }

      .nav-wrap {
        padding: clamp(2px, .12vw, 3px) clamp(10px, .68vw, 12px) clamp(8px, .55vw, 10px) !important;
      }

      nav { gap: clamp(4px, .32vw, 6px) !important; }

      nav a {
        min-height: clamp(39px, 2.35vw, 44px) !important;
        padding: clamp(7px, .42vw, 8px) clamp(9px, .62vw, 12px) !important;
        gap: clamp(8px, .55vw, 10px) !important;
        font-size: clamp(11.5px, .68vw, 12.5px) !important;
        line-height: 1.4 !important;
        border-radius: clamp(9px, .68vw, 12px) !important;
      }

      nav a svg {
        width: clamp(17px, 1vw, 18px) !important;
        height: clamp(17px, 1vw, 18px) !important;
        flex-basis: clamp(17px, 1vw, 18px) !important;
      }

      .sidebar-illustration {
        display: flex !important;
        min-height: 0 !important;
        margin: clamp(8px, .55vw, 10px) 0 clamp(4px, .25vw, 5px) !important;
        gap: clamp(4px, .25vw, 5px) !important;
        padding: clamp(4px, .25vw, 5px) clamp(3px, .2vw, 4px) clamp(8px, .55vw, 11px) !important;
      }

      .sidebar-atom {
        width: clamp(90px, 7.4vw, 132px) !important;
        height: clamp(74px, 6vw, 108px) !important;
      }

      .sidebar-illustration span {
        font-size: clamp(8px, .48vw, 9px) !important;
      }

      header.hero {
        padding: clamp(22px, 1.9vw, 34px) !important;
        border-radius: clamp(14px, 1.15vw, 20px) !important;
      }

      .header-inner { gap: clamp(18px, 2.1vw, 38px) !important; }

      header.hero h1 {
        font-size: clamp(24px, 2.2vw, 40px) !important;
        line-height: 1.18 !important;
      }

      header.hero p {
        font-size: clamp(12.5px, .78vw, 14px) !important;
        line-height: 1.65 !important;
      }

      header.hero p.hero-disclaimer {
        font-size: clamp(10.5px, .64vw, 11.5px) !important;
      }

      .badge {
        font-size: clamp(9.5px, .59vw, 10.5px) !important;
        padding: clamp(6px, .4vw, 8px) clamp(10px, .72vw, 13px) !important;
      }

      .hero-mini-chart {
        width: min(15.4vw, 275px) !important;
        margin-top: clamp(8px, .9vw, 16px) !important;
        padding: clamp(7px, .55vw, 10px) clamp(9px, .68vw, 12px) clamp(6px, .45vw, 9px) !important;
      }
    }

    @media (min-width: 821px) and (max-width: 1120px) {
      .workspace {
        grid-template-columns: clamp(240px, 25vw, 280px) minmax(0, 1fr) !important;
        gap: 16px !important;
      }
    }


    /* ============ MODULE 1: PRESET REGIMENS, THERAPEUTIC RATIO & CLINICAL NOTE ============ */
    .preset-regimen-bar {
      margin-bottom: 16px;
      padding: 14px 16px;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: var(--surface-alt);
    }
    .preset-regimen-head {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }
    .preset-regimen-label {
      font-size: 13px;
      font-weight: 700;
      color: var(--text);
    }
    .preset-pills {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .preset-pill {
      padding: 7px 12px;
      border-radius: 10px;
      border: 1px solid var(--border-strong);
      background: var(--surface);
      color: var(--text);
      font-family: inherit;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.16s ease;
    }
    .preset-pill:hover {
      border-color: var(--primary);
      color: var(--primary);
      background: rgba(47, 91, 255, 0.06);
    }
    .preset-pill.active {
      background: var(--primary);
      border-color: var(--primary);
      color: #ffffff;
      box-shadow: 0 4px 12px rgba(47, 91, 255, 0.25);
    }
    .preset-meaning {
      margin-top: 10px;
      padding: 9px 12px;
      border-radius: 10px;
      background: var(--surface);
      border: 1px dashed var(--border-strong);
      font-size: 12.8px;
      line-height: 1.5;
      color: var(--muted);
      display: none;
    }
    .preset-meaning.is-visible { display: block; }
    .preset-meaning strong { color: var(--text); }

    .ratio-card {
      margin-top: 18px;
      padding: 18px 20px;
      border-radius: 16px;
      border: 1px solid var(--border);
      background: var(--surface-alt);
    }
    .ratio-card h4 {
      margin: 0 0 12px 0;
      font-size: 14.5px;
      font-weight: 700;
      color: var(--text);
    }
    .ratio-metrics {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 12px;
      margin-bottom: 12px;
    }
    .ratio-metric-item {
      padding: 12px 14px;
      border-radius: 12px;
      background: var(--surface);
      border: 1px solid var(--border);
    }
    .ratio-metric-label {
      font-size: 12.5px;
      color: var(--muted);
      margin-bottom: 4px;
    }
    .ratio-metric-val {
      font-size: 18px;
      font-weight: 800;
      color: var(--text);
    }
    .ratio-badge {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 9px 14px;
      border-radius: 10px;
      font-size: 13.5px;
      font-weight: 700;
    }
    .ratio-badge-good {
      background: rgba(16, 185, 129, 0.14);
      border: 1px solid rgba(16, 185, 129, 0.35);
      color: #059669;
    }
    .ratio-badge-neutral {
      background: rgba(100, 116, 139, 0.14);
      border: 1px solid rgba(100, 116, 139, 0.32);
      color: var(--text);
    }
    .ratio-badge-warn {
      background: rgba(249, 115, 22, 0.14);
      border: 1px solid rgba(249, 115, 22, 0.38);
      color: #ea580c;
    }
    [data-theme="dark"] .ratio-badge-good { color: #34d399; }
    [data-theme="dark"] .ratio-badge-warn { color: #fb923c; }

    .clinical-note {
      position: relative;
      margin-top: 16px;
      padding: 15px 18px;
      border-radius: 14px;
      font-size: 13.8px;
      line-height: 1.55;
      font-weight: 500;
    }
    .clinical-note-warn {
      background: rgba(245, 158, 11, 0.13);
      border: 1px solid rgba(245, 158, 11, 0.38);
      border-left: 4px solid #f59e0b;
      color: var(--warn-text);
    }
    .clinical-note-info {
      background: rgba(245, 165, 36, 0.11);
      border: 1px solid rgba(59, 130, 246, 0.30);
      border-left: 4px solid #3b82f6;
      color: var(--text);
    }
    .clinical-note-good {
      background: rgba(16, 185, 129, 0.13);
      border: 1px solid rgba(16, 185, 129, 0.36);
      border-left: 4px solid #10b981;
      color: #065f46;
    }
    [data-theme="dark"] .clinical-note-good { color: #6ee7b7; }


    .boost-toggle-row {
      margin-top: 14px;
      padding-top: 12px;
      border-top: 1px dashed var(--border-strong);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }
    .boost-toggle-label {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 13.5px;
      font-weight: 700;
      color: var(--text);
      cursor: pointer;
    }
    .boost-toggle-label input[type="checkbox"] {
      width: 17px;
      height: 17px;
      accent-color: var(--primary);
      cursor: pointer;
    }
    .boost-panel {
      margin-top: 12px;
      padding: 12px 14px;
      border-radius: 12px;
      background: var(--surface);
      border: 1px solid var(--border);
      display: none;
    }
    .boost-panel.is-visible { display: block; }

  </style>
</head>
<body>
  <div class="progress" id="progress"></div>

  <header class="institution-header">
    <div class="institution-inner">
      <div class="brand-lockup" aria-label="Thông tin trường và bộ môn">
        <a class="brand-logo brand-logo-school brand-logo-link"
           href="https://hcmus.edu.vn/" target="_blank" rel="noopener noreferrer"
           aria-label="Mở trang chủ Trường Đại học Khoa học Tự nhiên – ĐHQG-HCM"
           title="Trang chủ Trường Đại học Khoa học Tự nhiên – ĐHQG-HCM">
          <img src="data:image/webp;base64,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" alt="Logo Trường Đại học Khoa học Tự nhiên - ĐHQG-HCM">
        </a>
        <span class="brand-divider" aria-hidden="true"></span>
        <a class="brand-logo brand-logo-department brand-logo-link"
           href="https://vlhn-hcmus.com/" target="_blank" rel="noopener noreferrer"
           aria-label="Mở trang chủ Bộ môn Vật lý Hạt nhân – Kỹ thuật Hạt nhân – Vật lý Y khoa"
           title="Trang chủ Bộ môn Vật lý Hạt nhân – Kỹ thuật Hạt nhân – Vật lý Y khoa">
          <img src="data:image/webp;base64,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" alt="Logo Bộ môn Vật lý Hạt nhân - Kỹ thuật Hạt nhân - Vật lý Y khoa">
        </a>
        <div class="brand-copy">
          <strong>TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN – ĐHQG-HCM</strong>
          <span>BỘ MÔN VẬT LÝ HẠT NHÂN – KỸ THUẬT HẠT NHÂN – VẬT LÝ Y KHOA</span>
        </div>
      </div>
      <div class="header-actions">
        <div class="history-wrap">
          <button class="hdr-btn" id="historyBtn" type="button" aria-expanded="false" title="Lịch sử tính toán">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15 14"/></svg>
            <span class="hdr-label">Lịch sử</span>
            <span class="hist-badge" id="historyCount" style="display:none;">0</span>
          </button>
          <div class="history-dropdown" id="historyDropdown" role="region" aria-label="Lịch sử tính toán">
            <div class="history-head">
              <span class="history-head-title">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15 14"/></svg>
                Lịch sử tính toán
              </span>
              <button type="button" class="history-clear" id="clearHistoryBtn">Xóa tất cả</button>
            </div>
            <div class="history-list" id="historyList"></div>
          </div>
        </div>

        <button class="hdr-btn btn-auth-primary" id="authBtn" type="button" title="Đăng nhập tài khoản để lưu lịch sử">
          <svg id="authUserIcon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>
          <span class="auth-avatar" id="authAvatar" style="display:none;"></span>
          <span class="hdr-label" id="authBtnLabel">Đăng nhập</span>
        </button>

        <button class="theme-toggle" id="themeToggle" type="button" aria-label="Chuyển giao diện sáng / tối" title="Sáng / Tối">
          <svg class="moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>
          <svg class="sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>
        </button>
        <div class="language-switch" role="group" aria-label="Language" title="Language">
          <button type="button" class="language-option active" data-site-language="vi" aria-pressed="true">VIE</button>
          <button type="button" class="language-option" data-site-language="en" aria-pressed="false">EN</button>
        </div>
      </div>
    </div>
  </header>

  <!-- Modal Đăng nhập / Tạo tài khoản -->
  <div class="auth-backdrop" id="authBackdrop" aria-hidden="true">
    <div class="auth-modal" role="dialog" aria-modal="true" aria-labelledby="authModalTitle">
      <div class="auth-modal-head">
        <h3 id="authModalTitle">Tài khoản lưu lịch sử</h3>
        <button type="button" class="auth-close" id="authClose" aria-label="Đóng">×</button>
      </div>

      <div id="authGuestView">
        <div class="auth-tabs">
          <button type="button" class="auth-tab active" data-auth-mode="login">Đăng nhập</button>
          <button type="button" class="auth-tab" data-auth-mode="register">Tạo tài khoản</button>
        </div>
        <form id="authForm">
          <div class="field">
            <label for="authUser">Tên đăng nhập (tối thiểu 4 ký tự)</label>
            <input type="text" id="authUser" placeholder="Ví dụ: nhom8" required minlength="4" autocomplete="username">
          </div>
          <div class="field" id="authNameWrap" style="display:none;">
            <label for="authName">Tên hiển thị</label>
            <input type="text" id="authName" placeholder="Ví dụ: abc" autocomplete="name">
          </div>
          <div class="field">
            <label for="authPass">Mật khẩu (tối thiểu 4 ký tự)</label>
            <input type="password" id="authPass" placeholder="Nhập mật khẩu (tối thiểu 4 ký tự)" required minlength="4" autocomplete="current-password">
          </div>
          <div class="auth-msg" id="authMsg"></div>
          <div class="btn-row" style="margin-top:14px;">
            <button type="submit" class="btn-primary" id="authSubmitBtn" style="width:100%;justify-content:center;">Đăng nhập</button>
          </div>
        </form>
        <div class="auth-restore-link">
          <button type="button" id="authImportGuestBtn">Khôi phục tài khoản &amp; lịch sử từ tệp sao lưu (.json)</button>
        </div>
      </div>

      <div id="authUserView" style="display:none;">
        <div class="auth-account-card">
          <div class="auth-account-avatar" id="accountAvatar"></div>
          <div class="auth-account-name" id="accountName"></div>
          <div class="auth-account-email" id="accountUser"></div>
          <div class="auth-account-meta" id="accountMeta"></div>
          <div class="auth-backup-row">
            <button type="button" class="btn-backup" id="authExportBtn">Sao lưu (.json)</button>
            <button type="button" class="btn-backup" id="authImportBtn">Khôi phục (.json)</button>
          </div>
          <div class="auth-msg" id="accountMsg"></div>
          <button type="button" class="btn-logout" id="authLogoutBtn">Đăng xuất</button>
        </div>
      </div>
      <input type="file" id="authBackupFile" accept=".json,application/json" style="display:none;">
    </div>
  </div>
  <div class="workspace">
    <aside class="sidebar-shell" aria-label="Thanh điều hướng">
      <div class="sidebar-panel">
        <div class="sidebar-caption">ĐIỀU HƯỚNG</div>
        <div class="nav-wrap">
          <nav id="mainNav" aria-label="Điều hướng chính">
            <a href="/" class="{{ 'active' if active_page == 'home' else '' }}">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect width="7" height="9" x="3" y="3" rx="1"/><rect width="7" height="5" x="14" y="3" rx="1"/><rect width="7" height="9" x="14" y="12" rx="1"/><rect width="7" height="5" x="3" y="16" rx="1"/></svg>
              Tổng quan & Lý thuyết
            </a>
            <a href="/module1" class="{{ 'active' if active_page == 'm1' else '' }}">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect width="16" height="20" x="4" y="2" rx="2"/><line x1="8" x2="16" y1="6" y2="6"/><path d="M16 10h.01M12 10h.01M8 10h.01M12 14h.01M8 14h.01M12 18h.01M8 18h.01M16 14v4"/></svg>
              BED (Không tái sinh)
            </a>
            <a href="/module2" class="{{ 'active' if active_page == 'm2' else '' }}">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2"/></svg>
              BED (Có tái sinh)
            </a>
            <a href="/module3" class="{{ 'active' if active_page == 'm3' else '' }}">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 3 4 7l4 4"/><path d="M4 7h16"/><path d="m16 21 4-4-4-4"/><path d="M20 17H4"/></svg>
              Chuyển đổi phác đồ
            </a>
            <a href="/module4" class="{{ 'active' if active_page == 'm4' else '' }}">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="21" x2="14" y1="4" y2="4"/><line x1="10" x2="3" y1="4" y2="4"/><line x1="21" x2="12" y1="12" y2="12"/><line x1="8" x2="3" y1="12" y2="12"/><line x1="21" x2="16" y1="20" y2="20"/><line x1="12" x2="3" y1="20" y2="20"/><line x1="14" x2="14" y1="2" y2="6"/><line x1="8" x2="8" y1="10" y2="14"/><line x1="16" x2="16" y1="18" y2="22"/></svg>
              Sửa sai phân liều
            </a>
            <a href="/references" class="{{ 'active' if active_page == 'ref' else '' }}">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 7v14"/><path d="M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z"/></svg>
              Công thức & Tham số
            </a>
          </nav>
        </div>
        <div class="sidebar-illustration" aria-hidden="true">
          <svg class="sidebar-atom" viewBox="0 0 160 130" fill="none">
            <g stroke="currentColor" stroke-width="2.1">
              <ellipse cx="80" cy="62" rx="59" ry="22"/>
              <ellipse cx="80" cy="62" rx="59" ry="22" transform="rotate(60 80 62)"/>
              <ellipse cx="80" cy="62" rx="59" ry="22" transform="rotate(120 80 62)"/>
            </g>
            <circle cx="80" cy="62" r="7" fill="currentColor"/>
            <circle cx="133" cy="37" r="3.2" fill="currentColor"/>
            <circle cx="31" cy="84" r="3.2" fill="currentColor"/>
          </svg>
          <span>RADIOBIOLOGY · LQ MODEL & BED</span>
        </div>
      </div>
    </aside>

    <main class="main-area">
      <header class="hero">
        <div class="header-inner">
          <div class="hero-copy">
            <div class="badge">RADIOBIOLOGY · LINEAR-QUADRATIC MODEL & BED</div>
            <h1><span class="hl">Accelerated Fractionation</span><br>&amp; BED Modeling</h1>
            <p>Hệ thống tính toán Liều hiệu dụng sinh học, Chuyển đổi phác đồ và Sửa sai phân liều trong xạ trị</p>
            <p class="hero-disclaimer">* Công cụ phục vụ cho mục đích học tập, không được dùng để kê đơn hay quyết định điều trị lâm sàng.</p>

            <!-- Biểu đồ minh họa Biological Effect vs Dose (Conventional vs Accelerated) -->
            <div class="hero-mini-chart" aria-label="Biểu đồ minh họa Biological Effect theo liều xạ">
              <svg viewBox="0 0 260 125" fill="none" xmlns="http://www.w3.org/2000/svg">
                <g stroke="rgba(220,240,255,0.16)" stroke-width="0.8" stroke-dasharray="2 2">
                  <line x1="42" y1="16" x2="246" y2="16"/>
                  <line x1="42" y1="36" x2="246" y2="36"/>
                  <line x1="42" y1="56" x2="246" y2="56"/>
                  <line x1="42" y1="76" x2="246" y2="76"/>
                  <line x1="110" y1="12" x2="110" y2="96"/>
                  <line x1="178" y1="12" x2="178" y2="96"/>
                </g>
                <line x1="42" y1="12" x2="42" y2="96" stroke="rgba(220,242,255,0.65)" stroke-width="1.2"/>
                <line x1="42" y1="96" x2="246" y2="96" stroke="rgba(220,242,255,0.65)" stroke-width="1.2"/>
                <path d="M42 96 C78 60, 122 32, 178 21 C206 16, 226 15, 244 14" stroke="#60a5fa" stroke-width="2.2" fill="none"/>
                <g fill="#60a5fa">
                  <circle cx="42" cy="96" r="2.6"/><circle cx="76" cy="68" r="2.6"/><circle cx="110" cy="48" r="2.6"/>
                  <circle cx="144" cy="33" r="2.6"/><circle cx="178" cy="23" r="2.6"/><circle cx="212" cy="17" r="2.6"/><circle cx="244" cy="14" r="2.6"/>
                </g>
                <path d="M42 96 C82 82, 128 60, 178 39 C206 28, 226 22, 244 19" stroke="#5de3df" stroke-width="2.2" stroke-dasharray="4 3" fill="none"/>
                <g fill="#5de3df">
                  <circle cx="42" cy="96" r="2.6"/><circle cx="76" cy="84" r="2.6"/><circle cx="110" cy="70" r="2.6"/>
                  <circle cx="144" cy="54" r="2.6"/><circle cx="178" cy="39" r="2.6"/><circle cx="212" cy="27" r="2.6"/><circle cx="244" cy="19" r="2.6"/>
                </g>
                <rect x="50" y="13" width="90" height="28" rx="5" fill="rgba(4,22,48,0.68)" stroke="rgba(196,232,255,0.22)" stroke-width="0.8"/>
                <line x1="56" y1="22" x2="70" y2="22" stroke="#60a5fa" stroke-width="2"/>
                <text x="74" y="25" fill="#e6f4ff" font-size="8.2" font-family="Be Vietnam Pro, sans-serif">Conventional</text>
                <line x1="56" y1="33" x2="70" y2="33" stroke="#5de3df" stroke-width="2" stroke-dasharray="3 2"/>
                <text x="74" y="36" fill="#e6f4ff" font-size="8.2" font-family="Be Vietnam Pro, sans-serif">Accelerated</text>
                <g fill="rgba(220,242,255,0.82)" font-size="7.8" font-family="JetBrains Mono, monospace">
                  <text x="36" y="19" text-anchor="end">1.0</text>
                  <text x="36" y="59" text-anchor="end">0.5</text>
                  <text x="36" y="99" text-anchor="end">0.0</text>
                  <text x="42" y="108" text-anchor="middle">0</text>
                  <text x="110" y="108" text-anchor="middle">20</text>
                  <text x="178" y="108" text-anchor="middle">40</text>
                  <text x="244" y="108" text-anchor="middle">60</text>
                </g>
                <text x="144" y="121" text-anchor="middle" fill="#e6f4ff" font-size="8.5" font-weight="600" font-family="Be Vietnam Pro, sans-serif">Dose (Gy)</text>
                <text x="11" y="56" text-anchor="middle" fill="#e6f4ff" font-size="8.5" font-weight="600" font-family="Be Vietnam Pro, sans-serif" transform="rotate(-90 11 56)">Biological Effect</text>
              </svg>
            </div>
          </div>
        </div>
      </header>

      <div class="container">
        <div class="card">
          {{ content | safe }}
        </div>
      </div>

      <footer>
        <div class="foot">
          <svg class="mark" viewBox="0 0 32 32" fill="none" aria-hidden="true">
            <rect width="32" height="32" rx="9" fill="#2f5bff"/>
            <path d="M6 9C13 10 17 16 20 23S26 25 27 25" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/>
            <circle cx="6" cy="9" r="2.4" fill="#fff"/>
          </svg>
          <span>Công cụ mô phỏng học thuật môn Sinh học Bức xạ — Khoa Vật lý – Vật lý Kỹ thuật (Chuyên ngành Vật lý Y khoa)</span>
          <span style="font-weight:700;color:var(--ink);">Nhóm thực hiện: Nhóm 8</span>
        </div>
      </footer>
    </main>
  </div>

  <script>
    (function () {
      var d = document;
      var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

      /* Chuyển giao diện sáng / tối */
      var tg = d.getElementById('themeToggle');
      function syncThemeToggleLabel(mode) {
        if (!tg) return;
        var label = mode === 'dark' ? 'Chuyển sang giao diện sáng' : 'Chuyển sang giao diện tối';
        tg.setAttribute('aria-label', label);
        tg.setAttribute('title', label);
      }
      if (tg) {
        syncThemeToggleLabel(d.documentElement.getAttribute('data-theme') || 'light');
        tg.addEventListener('click', function () {
          var root = d.documentElement;
          var next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
          root.setAttribute('data-theme', next);
          syncThemeToggleLabel(next);
          try { localStorage.setItem('theme', next); } catch (e) {}

          /* Đồng bộ màu chữ, tiêu đề trục và lưới của Chart.js */
          if (window.Chart && Chart.instances) {
            var isDark = next === 'dark';
            var textColor = isDark ? '#dfe6f7' : '#18233d';
            var gridColor = isDark ? '#1e2a52' : '#e2e8f4';
            Object.values(Chart.instances).forEach(function (ch) {
              if (ch.options.scales && ch.options.scales.x) {
                if (ch.options.scales.x.ticks) { ch.options.scales.x.ticks.color = textColor; }
                if (ch.options.scales.x.title) { ch.options.scales.x.title.color = textColor; }
                if (ch.options.scales.x.grid && ch.options.scales.x.grid.display !== false) { ch.options.scales.x.grid.color = gridColor; }
              }
              if (ch.options.scales && ch.options.scales.y) {
                if (ch.options.scales.y.ticks) { ch.options.scales.y.ticks.color = textColor; }
                if (ch.options.scales.y.title) { ch.options.scales.y.title.color = textColor; }
                if (ch.options.scales.y.grid) { ch.options.scales.y.grid.color = gridColor; }
              }
              if (ch.options.plugins && ch.options.plugins.legend && ch.options.plugins.legend.labels) {
                ch.options.plugins.legend.labels.color = textColor;
              }
              ch.update();
            });
          }
        });
      }

      /* Thanh tiến trình cuộn */
      var bar = d.getElementById('progress');
      function onScroll() {
        var h = d.documentElement;
        var max = h.scrollHeight - h.clientHeight;
        bar.style.width = (max > 0 ? (h.scrollTop / max) * 100 : 0) + '%';
      }
      window.addEventListener('scroll', onScroll, { passive: true });
      onScroll();

      /* Điều hướng không tự gọi scrollIntoView; tránh kéo cả trang về đầu trên mobile. */
      var navEl = d.getElementById('mainNav');

      /* Giữ nguyên vị trí cuộn khi chuyển module bằng sidebar. */
      var navScrollKey = 'radiobio.sidebarScroll.v1';
      var restoredFromSidebar = false;
      var savedSidebarY = null;
      function cleanPath(path) {
        var normalized = (path || '/').replace(new RegExp('/+$'), '') || '/';
        return normalized === '/home' ? '/' : normalized;
      }
      function restoreSidebarScroll() {
        if (savedSidebarY === null) return;
        var y = savedSidebarY;
        requestAnimationFrame(function () {
          requestAnimationFrame(function () {
            window.scrollTo(0, y);
            window.setTimeout(function () { window.scrollTo(0, y); }, 180);
          });
        });
      }
      try {
        var savedNavScroll = sessionStorage.getItem(navScrollKey);
        if (savedNavScroll) {
          var scrollState = JSON.parse(savedNavScroll);
          if (scrollState && cleanPath(scrollState.path) === cleanPath(window.location.pathname)) {
            restoredFromSidebar = true;
            savedSidebarY = Math.max(0, Number(scrollState.y) || 0);
            sessionStorage.removeItem(navScrollKey);
            /* Chờ trang hoàn tất tải, sau đó khôi phục tọa độ cuộn đã lưu. */
            if (document.readyState === 'complete') {
              restoreSidebarScroll();
            } else {
              window.addEventListener('load', restoreSidebarScroll, { once: true });
            }
          } else {
            sessionStorage.removeItem(navScrollKey);
          }
        }
      } catch (e) {
        /* Không chặn điều hướng nếu trình duyệt khóa sessionStorage. */
      }

      if (navEl) {
        navEl.addEventListener('click', function (event) {
          var link = event.target.closest('a[href]');
          if (!link || event.defaultPrevented || event.button !== 0 ||
              event.metaKey || event.ctrlKey || event.shiftKey || event.altKey ||
              (link.target && link.target !== '_self')) return;
          try {
            var destination = new URL(link.href, window.location.href);
            if (destination.origin !== window.location.origin) return;
            if (cleanPath(destination.pathname) === cleanPath(window.location.pathname) &&
                destination.search === window.location.search) {
              event.preventDefault();
              return;
            }
            sessionStorage.setItem(navScrollKey, JSON.stringify({
              path: destination.pathname,
              y: window.scrollY || window.pageYOffset || 0
            }));
          } catch (e) {
            /* Điều hướng chuẩn vẫn hoạt động nếu bộ nhớ phiên không khả dụng. */
          }
        });
      }

      /* Bọc bảng để cuộn ngang trên màn hình nhỏ */
      d.querySelectorAll('.card table').forEach(function (t) {
        var w = d.createElement('div');
        w.className = 'table-wrap';
        t.parentNode.insertBefore(w, t);
        w.appendChild(t);
      });

      /* Hiệu ứng đếm số cho các ô KPI */
      d.querySelectorAll('.kpi-value').forEach(function (el, idx) {
        if (el.hasAttribute('data-no-count')) { return; }
        var txt = el.textContent.trim();
        var m = txt.match(/^(-?[0-9]+(?:[.][0-9]+)?)([^]*)$/);
        if (!m) { return; }
        var numStr = m[1];
        var target = parseFloat(numStr);
        var dec = (numStr.split('.')[1] || '').length;
        el.textContent = '';
        var n = d.createElement('span');
        n.className = 'num';
        n.textContent = numStr;
        var u = d.createElement('span');
        u.className = 'unit';
        u.textContent = m[2].trim();
        el.appendChild(n);
        el.appendChild(u);
        if (reduce || !isFinite(target)) { return; }
        var start = null;
        var dur = 900;
        function step(ts) {
          if (start === null) { start = ts; }
          var p = Math.min((ts - start) / dur, 1);
          var e = 1 - Math.pow(1 - p, 3);
          n.textContent = (target * e).toFixed(dec);
          if (p < 1) { requestAnimationFrame(step); } else { n.textContent = numStr; }
        }
        n.textContent = (0).toFixed(dec);
        setTimeout(function () { requestAnimationFrame(step); }, 150 + idx * 90);
      });

      /* Trạng thái đang tính khi gửi form */
      d.querySelectorAll('form:not(#authForm)').forEach(function (f) {
        f.addEventListener('submit', function () {
          var b = f.querySelector('button[type=submit]');
          if (b) { b.classList.add('loading'); }
        });
      });
      window.addEventListener('pageshow', function () {
        d.querySelectorAll('button.loading').forEach(function (b) { b.classList.remove('loading'); });
      });

      /* Tự cuộn tới kết quả sau khi tính */
      var target = d.querySelector('.result-section') || d.querySelector('.error-box');
      var navEntry = window.performance && performance.getEntriesByType ? performance.getEntriesByType('navigation')[0] : null;
      var navType = navEntry ? navEntry.type : 'navigate';
      if (target && !reduce && navType === 'navigate' && !restoredFromSidebar) {
        setTimeout(function () { target.scrollIntoView({ behavior: 'smooth', block: 'start' }); }, 400);
      }

      /* ============ ĐĂNG NHẬP, LỊCH SỬ & SAO LƯU ĐỒNG BỘ SERVER ============ */
      var USERS_KEY = 'radiobio.users.v3';
      var CUR_USER_KEY = 'radiobio.current.v3';
      var REPLAY_KEY = 'radiobio.replay.v3';
      var MODULE_NAMES = {
        '/module1': 'BED (Không tái sinh)',
        '/module2': 'BED (Có tái sinh)',
        '/module3': 'Chuyển đổi phác đồ',
        '/module4': 'Sửa sai phân liều'
      };

      var authBtn = d.getElementById('authBtn');
      var authBtnLabel = d.getElementById('authBtnLabel');
      var authAvatar = d.getElementById('authAvatar');
      var authUserIcon = d.getElementById('authUserIcon');
      var authBackdrop = d.getElementById('authBackdrop');
      var authModalTitle = d.getElementById('authModalTitle');
      var authClose = d.getElementById('authClose');
      var authGuestView = d.getElementById('authGuestView');
      var authUserView = d.getElementById('authUserView');
      var authForm = d.getElementById('authForm');
      var authUserIn = d.getElementById('authUser');
      var authNameWrap = d.getElementById('authNameWrap');
      var authNameIn = d.getElementById('authName');
      var authPassIn = d.getElementById('authPass');
      var authMsg = d.getElementById('authMsg');
      var accountMsg = d.getElementById('accountMsg');
      var authSubmitBtn = d.getElementById('authSubmitBtn');
      var authTabs = d.querySelectorAll('.auth-tab');
      var authLogoutBtn = d.getElementById('authLogoutBtn');
      var authExportBtn = d.getElementById('authExportBtn');
      var authImportBtn = d.getElementById('authImportBtn');
      var authImportGuestBtn = d.getElementById('authImportGuestBtn');
      var authBackupFile = d.getElementById('authBackupFile');
      var accountAvatar = d.getElementById('accountAvatar');
      var accountName = d.getElementById('accountName');
      var accountUser = d.getElementById('accountUser');
      var accountMeta = d.getElementById('accountMeta');
      var authMode = 'login';

      var historyBtn = d.getElementById('historyBtn');
      var historyDropdown = d.getElementById('historyDropdown');
      var historyList = d.getElementById('historyList');
      var historyCount = d.getElementById('historyCount');
      var clearHistoryBtn = d.getElementById('clearHistoryBtn');

      function normalizePath(p) {
        return (p || '/').replace(/\/+$/, '') || '/';
      }
      function getCurrentUser() {
        try {
          var raw = localStorage.getItem(CUR_USER_KEY);
          if (!raw) return null;
          var parsed = JSON.parse(raw);
          return parsed && parsed.username ? parsed : null;
        } catch (e) { return null; }
      }
      function setCurrentUser(userObj) {
        try {
          if (userObj) { localStorage.setItem(CUR_USER_KEY, JSON.stringify(userObj)); }
          else { localStorage.removeItem(CUR_USER_KEY); }
        } catch (e) {}
      }
      function getUsers() {
        try { return JSON.parse(localStorage.getItem(USERS_KEY) || '{}'); } catch (e) { return {}; }
      }
      function saveUsers(users) {
        try { localStorage.setItem(USERS_KEY, JSON.stringify(users)); } catch (e) {}
      }
      function getHistory(username) {
        if (!username) return [];
        try { return JSON.parse(localStorage.getItem('radiobio.history.v3.' + username.toLowerCase()) || '[]'); } catch (e) { return []; }
      }
      function saveHistory(username, list) {
        if (!username) return;
        try { localStorage.setItem('radiobio.history.v3.' + username.toLowerCase(), JSON.stringify(list.slice(0, 30))); } catch (e) {}
      }
      function formatNow() {
        var now = new Date();
        var pad = function (x) { return String(x).padStart(2, '0'); };
        return pad(now.getDate()) + '/' + pad(now.getMonth() + 1) + '/' + now.getFullYear() + ', ' + pad(now.getHours()) + ':' + pad(now.getMinutes());
      }
      function escapeHtml(s) {
        return String(s).replace(/[&<>"']/g, function (c) {
          return ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c];
        });
      }
      function setAvatarEl(el, user) {
        if (!el) return;
        var ch = ((user && (user.name || user.username)) || 'U').trim().charAt(0).toUpperCase();
        el.textContent = ch;
      }
      function fillAndSubmitForm(formEl, params) {
        if (!formEl || !params) return;
        Object.keys(params).forEach(function (k) {
          var inp = formEl.querySelector('[name="' + k + '"]');
          if (inp) inp.value = params[k];
        });
        formEl.submit();
      }
      function apiPost(url, payload) {
        return fetch(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          credentials: 'same-origin',
          body: JSON.stringify(payload || {})
        }).then(function (r) {
          return r.json().then(function (data) { return { ok: r.ok, status: r.status, data: data }; });
        });
      }

      function renderAuthAndHistory() {
        var user = getCurrentUser();
        if (user) {
          var displayName = user.name || user.username;
          var shortName = displayName.length > 16 ? displayName.slice(0, 15) + '…' : displayName;
          if (authBtnLabel) authBtnLabel.textContent = shortName;
          if (authBtn) authBtn.title = displayName + ' (@' + user.username + ')';
          if (authUserIcon) authUserIcon.style.display = 'none';
          if (authAvatar) {
            setAvatarEl(authAvatar, user);
            authAvatar.style.display = 'inline-grid';
          }
        } else {
          if (authBtnLabel) authBtnLabel.textContent = 'Đăng nhập';
          if (authBtn) authBtn.title = 'Đăng nhập tài khoản để lưu lịch sử';
          if (authUserIcon) authUserIcon.style.display = '';
          if (authAvatar) authAvatar.style.display = 'none';
        }

        if (!historyList) return;
        if (!user) {
          if (historyCount) historyCount.style.display = 'none';
          if (clearHistoryBtn) clearHistoryBtn.style.display = 'none';
          historyList.innerHTML =
            '<div class="history-empty">' +
              'Đăng nhập tài khoản để tự động lưu và xem lại các phép tính trước đó.<br>' +
              '<button type="button" class="history-login-cta" id="historyLoginCta">Đăng nhập ngay</button>' +
            '</div>';
          var cta = d.getElementById('historyLoginCta');
          if (cta) {
            cta.addEventListener('click', function () {
              closeHistory();
              openAuthModal('login');
            });
          }
          return;
        }

        var items = getHistory(user.username);
        if (historyCount) {
          historyCount.textContent = String(items.length);
          historyCount.style.display = items.length ? 'inline-grid' : 'none';
        }
        if (clearHistoryBtn) clearHistoryBtn.style.display = items.length ? 'inline-block' : 'none';

        if (!items.length) {
          historyList.innerHTML = '<div class="history-empty">Chưa có phép tính nào được lưu cho <strong>' + escapeHtml(user.name || user.username) + '</strong>.<br>Hãy thực hiện tính toán ở một trong 4 mục bên trái.</div>';
          return;
        }

        historyList.innerHTML = '';
        items.forEach(function (it) {
          var row = d.createElement('button');
          row.type = 'button';
          row.className = 'history-item';
          row.innerHTML =
            '<span class="hist-dot"></span>' +
            '<span class="hist-text"><strong>' + escapeHtml(it.title) + '</strong> – ' + escapeHtml(it.time) + '</span>' +
            '<span class="hist-arrow">›</span>';
          row.addEventListener('click', function () {
            closeHistory();
            if (normalizePath(it.path) === normalizePath(window.location.pathname)) {
              var curForm = d.querySelector('form[action="' + it.path + '"]');
              if (curForm) { fillAndSubmitForm(curForm, it.params); return; }
            }
            try { sessionStorage.setItem(REPLAY_KEY, JSON.stringify(it)); } catch (e) {}
            window.location.href = it.path;
          });
          historyList.appendChild(row);
        });
      }

      function closeHistory() {
        if (historyDropdown) historyDropdown.classList.remove('open');
        if (historyBtn) historyBtn.setAttribute('aria-expanded', 'false');
      }
      function openAuthModal(mode) {
        if (!authBackdrop) return;
        var user = getCurrentUser();
        if (user) {
          if (authModalTitle) authModalTitle.textContent = 'Tài khoản của bạn';
          if (authGuestView) authGuestView.style.display = 'none';
          if (authUserView) authUserView.style.display = 'block';
          setAvatarEl(accountAvatar, user);
          if (accountName) accountName.textContent = user.name || user.username;
          if (accountUser) accountUser.textContent = 'Tên đăng nhập: ' + user.username;
          var cnt = getHistory(user.username).length;
          if (accountMeta) accountMeta.textContent = cnt + ' phép tính đã lưu trong lịch sử';
          if (accountMsg) { accountMsg.textContent = ''; accountMsg.style.color = ''; }
        } else {
          if (authModalTitle) authModalTitle.textContent = 'Tài khoản lưu lịch sử';
          if (authGuestView) authGuestView.style.display = 'block';
          if (authUserView) authUserView.style.display = 'none';
          setAuthMode(mode || 'login');
          if (authMsg) { authMsg.textContent = ''; authMsg.style.color = ''; }
          setTimeout(function () { if (authUserIn) authUserIn.focus(); }, 60);
        }
        authBackdrop.classList.add('open');
        authBackdrop.setAttribute('aria-hidden', 'false');
      }
      function closeAuthModal() {
        if (!authBackdrop) return;
        authBackdrop.classList.remove('open');
        authBackdrop.setAttribute('aria-hidden', 'true');
      }
      function setAuthMode(mode) {
        authMode = mode;
        authTabs.forEach(function (tb) { tb.classList.toggle('active', tb.getAttribute('data-auth-mode') === mode); });
        if (authNameWrap) authNameWrap.style.display = mode === 'register' ? 'block' : 'none';
        if (authNameIn) {
          if (mode === 'register') authNameIn.setAttribute('required', 'required');
          else authNameIn.removeAttribute('required');
        }
        if (authPassIn) authPassIn.setAttribute('autocomplete', mode === 'register' ? 'new-password' : 'current-password');
        if (authSubmitBtn) {
          authSubmitBtn.classList.remove('loading');
          authSubmitBtn.textContent = mode === 'register' ? 'Tạo tài khoản' : 'Đăng nhập';
        }
        if (authMsg) { authMsg.textContent = ''; authMsg.style.color = ''; }
      }

      /* Đồng bộ trạng thái đăng nhập từ Server + tự khôi phục nếu server vừa khởi động lại */
      function syncSessionWithServer() {
        fetch('/api/auth/me', { credentials: 'same-origin' })
          .then(function (r) { return r.json(); })
          .then(function (data) {
            if (data && data.authenticated && data.user) {
              setCurrentUser(data.user);
              if (Array.isArray(data.history)) {
                var localHist = getHistory(data.user.username);
                if (data.history.length >= localHist.length) {
                  saveHistory(data.user.username, data.history);
                } else if (localHist.length > 0) {
                  apiPost('/api/history/sync', { items: localHist }).catch(function () {});
                }
              }
              renderAuthAndHistory();
            } else {
              var localCur = getCurrentUser();
              var localUsers = getUsers();
              if (localCur && localCur.username) {
                var rec = localUsers[localCur.username.toLowerCase()];
                if (rec && rec.pass) {
                  apiPost('/api/auth/restore', {
                    username: rec.username || localCur.username,
                    name: rec.name || localCur.name || localCur.username,
                    password: rec.pass,
                    history: getHistory(localCur.username)
                  }).catch(function () {});
                }
              }
            }
          })
          .catch(function () {});
      }

      authTabs.forEach(function (tb) {
        tb.addEventListener('click', function () { setAuthMode(tb.getAttribute('data-auth-mode')); });
      });
      if (authBtn) {
        authBtn.addEventListener('click', function (e) {
          e.stopPropagation();
          closeHistory();
          openAuthModal('login');
        });
      }
      if (authClose) authClose.addEventListener('click', closeAuthModal);
      if (authBackdrop) {
        authBackdrop.addEventListener('click', function (e) { if (e.target === authBackdrop) closeAuthModal(); });
      }
      if (authLogoutBtn) {
        authLogoutBtn.addEventListener('click', function () {
          setCurrentUser(null);
          apiPost('/api/auth/logout', {}).catch(function () {});
          closeAuthModal();
          renderAuthAndHistory();
        });
      }

      /* Sao lưu & Khôi phục tệp JSON */
      if (authExportBtn) {
        authExportBtn.addEventListener('click', function () {
          var user = getCurrentUser();
          if (!user) return;
          var users = getUsers();
          var rec = users[user.username.toLowerCase()] || {};
          var payload = {
            version: 1,
            exported_at: formatNow(),
            account: {
              username: user.username,
              name: user.name || user.username,
              pass: rec.pass || ''
            },
            history: getHistory(user.username)
          };
          var blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
          var a = d.createElement('a');
          a.href = URL.createObjectURL(blob);
          a.download = 'radiobio-backup-' + user.username.toLowerCase() + '.json';
          d.body.appendChild(a);
          a.click();
          setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 300);
          if (accountMsg) {
            accountMsg.style.color = '#0f8a5f';
            accountMsg.textContent = 'Đã tải tệp sao lưu tài khoản & lịch sử.';
          }
        });
      }
      function triggerBackupImport() {
        if (authBackupFile) { authBackupFile.value = ''; authBackupFile.click(); }
      }
      if (authImportBtn) authImportBtn.addEventListener('click', triggerBackupImport);
      if (authImportGuestBtn) authImportGuestBtn.addEventListener('click', triggerBackupImport);
      if (authBackupFile) {
        authBackupFile.addEventListener('change', function () {
          var file = authBackupFile.files && authBackupFile.files[0];
          if (!file) return;
          var reader = new FileReader();
          reader.onload = function () {
            try {
              var obj = JSON.parse(String(reader.result || '{}'));
              var acc = obj && obj.account;
              if (!acc || !acc.username || String(acc.username).trim().length < 4) {
                throw new Error('Tệp sao lưu không hợp lệ.');
              }
              var u = String(acc.username).trim();
              var key = u.toLowerCase();
              var disp = String(acc.name || u).trim();
              var pass = String(acc.pass || '');
              var hist = Array.isArray(obj.history) ? obj.history : [];
              var users = getUsers();
              if (pass) {
                users[key] = { username: u, name: disp, pass: pass };
                saveUsers(users);
              }
              saveHistory(u, hist);
              setCurrentUser({ username: u, name: disp });
              if (pass) {
                apiPost('/api/auth/restore', { username: u, name: disp, password: pass, history: hist }).catch(function () {});
              }
              renderAuthAndHistory();
              openAuthModal('login');
              if (accountMsg) {
                accountMsg.style.color = '#0f8a5f';
                accountMsg.textContent = 'Đã khôi phục tài khoản và ' + hist.length + ' mục lịch sử!';
              }
            } catch (err) {
              var targetMsg = getCurrentUser() ? accountMsg : authMsg;
              if (targetMsg) {
                targetMsg.style.color = 'var(--err-text)';
                targetMsg.textContent = 'Không đọc được tệp sao lưu (.json).';
              }
            }
          };
          reader.readAsText(file, 'utf-8');
        });
      }

      if (authForm) {
        authForm.addEventListener('submit', function (e) {
          e.preventDefault();
          if (authSubmitBtn) authSubmitBtn.classList.remove('loading');
          var rawUser = (authUserIn.value || '').trim();
          var key = rawUser.toLowerCase();
          var displayName = authNameIn ? (authNameIn.value || '').trim() : '';
          var p = (authPassIn.value || '').trim();

          if (rawUser.length < 4) {
            authMsg.style.color = 'var(--err-text)';
            authMsg.textContent = 'Tên đăng nhập cần tối thiểu 4 ký tự.';
            return;
          }
          if (p.length < 4) {
            authMsg.style.color = 'var(--err-text)';
            authMsg.textContent = 'Mật khẩu cần tối thiểu 4 ký tự.';
            return;
          }
          var users = getUsers();

          if (authMode === 'register') {
            if (!displayName) {
              authMsg.style.color = 'var(--err-text)';
              authMsg.textContent = 'Vui lòng nhập Tên hiển thị.';
              return;
            }
            apiPost('/api/auth/register', { username: rawUser, name: displayName, password: p })
              .then(function (res) {
                if (!res.ok) {
                  authMsg.style.color = 'var(--err-text)';
                  authMsg.textContent = (res.data && res.data.error) || 'Không thể tạo tài khoản.';
                  return;
                }
                users[key] = { username: res.data.user.username, name: res.data.user.name, pass: p };
                saveUsers(users);
                setCurrentUser(res.data.user);
                authForm.reset();
                closeAuthModal();
                renderAuthAndHistory();
              })
              .catch(function () {
                if (users[key]) {
                  authMsg.style.color = 'var(--err-text)';
                  authMsg.textContent = 'Tên đăng nhập này đã tồn tại.';
                  return;
                }
                users[key] = { username: rawUser, name: displayName, pass: p };
                saveUsers(users);
                setCurrentUser({ username: rawUser, name: displayName });
                authForm.reset();
                closeAuthModal();
                renderAuthAndHistory();
              });
          } else {
            apiPost('/api/auth/login', { username: rawUser, password: p })
              .then(function (res) {
                if (res.ok && res.data && res.data.user) {
                  users[key] = { username: res.data.user.username, name: res.data.user.name, pass: p };
                  saveUsers(users);
                  setCurrentUser(res.data.user);
                  if (Array.isArray(res.data.history) && res.data.history.length) {
                    saveHistory(res.data.user.username, res.data.history);
                  }
                  authForm.reset();
                  closeAuthModal();
                  renderAuthAndHistory();
                  return;
                }
                /* Nếu server vừa khởi động lại nhưng trình duyệt có bản sao lưu cục bộ khớp mật khẩu -> tự khôi phục */
                if (res.status === 404 && users[key] && users[key].pass === p) {
                  var localRec = users[key];
                  var localHist = getHistory(localRec.username || rawUser);
                  apiPost('/api/auth/restore', {
                    username: localRec.username || rawUser,
                    name: localRec.name || rawUser,
                    password: p,
                    history: localHist
                  }).catch(function () {});
                  setCurrentUser({ username: localRec.username || rawUser, name: localRec.name || rawUser });
                  authForm.reset();
                  closeAuthModal();
                  renderAuthAndHistory();
                  return;
                }
                authMsg.style.color = 'var(--err-text)';
                authMsg.textContent = (res.data && res.data.error) || 'Sai tên đăng nhập hoặc mật khẩu.';
              })
              .catch(function () {
                if (!users[key]) {
                  authMsg.style.color = 'var(--err-text)';
                  authMsg.textContent = 'Tài khoản chưa tồn tại. Hãy chuyển sang tab "Tạo tài khoản".';
                  return;
                }
                if (users[key].pass !== p) {
                  authMsg.style.color = 'var(--err-text)';
                  authMsg.textContent = 'Mật khẩu không đúng. Vui lòng thử lại.';
                  return;
                }
                setCurrentUser({ username: users[key].username || rawUser, name: users[key].name || rawUser });
                authForm.reset();
                closeAuthModal();
                renderAuthAndHistory();
              });
          }
        });
      }

      if (historyBtn && historyDropdown) {
        historyBtn.addEventListener('click', function (e) {
          e.stopPropagation();
          var isOpen = historyDropdown.classList.toggle('open');
          historyBtn.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
          if (isOpen) renderAuthAndHistory();
        });
        d.addEventListener('click', function (e) {
          if (historyDropdown.classList.contains('open') && !historyDropdown.contains(e.target) && !historyBtn.contains(e.target)) {
            closeHistory();
          }
        });
      }
      d.addEventListener('keydown', function (e) {
        if (e.key === 'Escape') {
          closeAuthModal();
          closeHistory();
        }
      });
      if (clearHistoryBtn) {
        clearHistoryBtn.addEventListener('click', function () {
          var user = getCurrentUser();
          if (!user) return;
          saveHistory(user.username, []);
          apiPost('/api/history/clear', {}).catch(function () {});
          renderAuthAndHistory();
        });
      }

      /* Tự động lưu lịch sử khi bấm Tính toán trên các trang module */
      d.querySelectorAll('form[action^="/module"]').forEach(function (f) {
        f.addEventListener('submit', function () {
          var user = getCurrentUser();
          if (!user) return;
          var actionPath = f.getAttribute('action');
          var title = MODULE_NAMES[actionPath] || 'Phép tính BED';
          var params = {};
          f.querySelectorAll('input[name], select[name], textarea[name]').forEach(function (inp) {
            params[inp.name] = inp.value;
          });
          var entry = { path: actionPath, title: title, time: formatNow(), params: params };
          var list = getHistory(user.username);
          list.unshift(entry);
          saveHistory(user.username, list);
          try {
            if (navigator.sendBeacon) {
              navigator.sendBeacon('/api/history', new Blob([JSON.stringify(entry)], { type: 'application/json' }));
            } else {
              fetch('/api/history', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(entry), keepalive: true });
            }
          } catch (e) {}
        });
      });

      /* Tự điền & tính lại khi bấm chọn một mục từ Lịch sử tính toán */
      try {
        var replayRaw = sessionStorage.getItem(REPLAY_KEY);
        if (replayRaw) {
          var replay = JSON.parse(replayRaw);
          if (replay && normalizePath(replay.path) === normalizePath(window.location.pathname)) {
            sessionStorage.removeItem(REPLAY_KEY);
            var targetForm = d.querySelector('form[action="' + replay.path + '"]');
            if (targetForm && replay.params) {
              fillAndSubmitForm(targetForm, replay.params);
            }
          }
        }
      } catch (e) {}

      /* ============ KIỂM TRA SỐ DƯƠNG / NGUYÊN DƯƠNG TRỰC TIẾP ============ */
      var INT_FIELDS = { n: 'Số phân liều', n1: 'Số phân liều gốc', n_p: 'Số phân liều kế hoạch', n_e: 'Số phân liều đã xạ sai' };
      var POS_FIELDS = {
        d: 'Liều mỗi phân liều', d1: 'Liều mỗi phân liều gốc', d2: 'Liều mỗi phân liều mới',
        d_p: 'Liều kế hoạch', d_e: 'Liều đã xạ sai',
        ab: 'Tỷ số α/β', ab_tumor: 'Tỷ số α/β Mô bướu', ab_early: 'Tỷ số α/β Mô lành đáp ứng sớm', ab_late: 'Tỷ số α/β Mô lành đáp ứng muộn',
        t_ab: 'Tỷ số α/β Mô bướu', e_ab: 'Tỷ số α/β Mô lành sớm', l_ab: 'Tỷ số α/β Mô lành muộn',
        total_time: 'Tổng thời gian điều trị T'
      };
      var OPT_POS_FIELDS = { d_total: 'Tổng liều đối chiếu' };

      d.querySelectorAll('form[action^="/module"]').forEach(function (modForm) {
        var submitBtn = modForm.querySelector('button[type="submit"]');
        var banner = modForm.querySelector('.form-error-banner');
        if (!banner) {
          banner = d.createElement('div');
          banner.className = 'form-error-banner';
          banner.setAttribute('role', 'alert');
          banner.innerHTML = '<span class="form-error-dot">!</span><span>Vui lòng kiểm tra lại các thông số đầu vào.</span>';
          modForm.appendChild(banner);
        }

        function validateInput(inp) {
          if (inp.offsetParent === null) {
            inp.classList.remove('input-invalid');
            var hw = inp.closest('.field') || inp.parentElement;
            var he = hw ? hw.querySelector('.field-error') : null;
            if (he) he.remove();
            return true;
          }
          var name = inp.name;
          var rule = inp.getAttribute('data-validate');
          if (!rule) {
            if (INT_FIELDS[name]) rule = 'pos-int';
            else if (POS_FIELDS[name]) rule = 'pos-num';
            else if (OPT_POS_FIELDS[name]) rule = 'pos-num-opt';
            else if (/_(tk|k|dp)$/.test(name)) rule = 'non-neg';
            else return true;
          }
          var label = inp.getAttribute('data-label') || INT_FIELDS[name] || POS_FIELDS[name] || OPT_POS_FIELDS[name] || 'Giá trị';
          var raw = String(inp.value || '').trim();
          var err = '';
          if (rule === 'pos-num-opt' && raw === '') {
            err = '';
          } else {
            var num = Number(raw);
            if (raw === '' || isNaN(num)) {
              err = label + ' không được để trống và phải là số hợp lệ.';
            } else if (rule === 'pos-int') {
              if (num <= 0 || !Number.isInteger(num)) {
                err = label + ' phải là số nguyên dương.';
              }
            } else if (rule === 'non-neg') {
              if (num < 0) {
                err = label + ' không được là số âm (≥ 0).';
              }
            } else if (num <= 0) {
              err = label + ' phải là số dương (> 0).';
            }
          }

          var wrap = inp.closest('.field') || inp.parentElement;
          var errEl = wrap ? wrap.querySelector('.field-error') : null;
          if (err) {
            inp.classList.add('input-invalid');
            if (!errEl && wrap) {
              errEl = d.createElement('div');
              errEl.className = 'field-error';
              wrap.appendChild(errEl);
            }
            if (errEl) errEl.textContent = '⚠ ' + err;
            return false;
          } else {
            inp.classList.remove('input-invalid');
            if (errEl) errEl.remove();
            return true;
          }
        }

        function validateAll() {
          var ok = true;
          modForm.querySelectorAll('input[type="number"]').forEach(function (inp) {
            if (!validateInput(inp)) ok = false;
          });
          if (banner) banner.classList.toggle('show', !ok);
          if (submitBtn) submitBtn.classList.toggle('btn-disabled', !ok);
          return ok;
        }

        modForm.querySelectorAll('input[type="number"]').forEach(function (inp) {
          inp.addEventListener('input', validateAll);
          inp.addEventListener('blur', validateAll);
        });
        modForm.addEventListener('submit', function (e) {
          if (!validateAll()) {
            e.preventDefault();
            e.stopImmediatePropagation();
            if (submitBtn) submitBtn.classList.remove('loading');
            var firstBad = modForm.querySelector('.input-invalid');
            if (firstBad) firstBad.focus();
          }
        }, true);
      });

      /* ============ DÙNG CHUNG BỘ DỮ LIỆU LIÊN KẾT 4 MODULE ============ */
      var SHARED_KEY = 'radiobio.sharedRegimen.v1';
      var curPath = normalizePath(window.location.pathname);
      var modFormEl = d.querySelector('form[action^="/module"]');

      if (window.location.search.indexOf('reset=1') !== -1) {
        try { localStorage.removeItem(SHARED_KEY); } catch (e) {}
      }

      function readSharedRegimen() {
        try { return JSON.parse(localStorage.getItem(SHARED_KEY) || 'null'); } catch (e) { return null; }
      }
      function writeSharedRegimen(obj) {
        try { localStorage.setItem(SHARED_KEY, JSON.stringify(obj)); } catch (e) {}
      }
      function extractRegimenFromForm(formEl) {
        var existing = readSharedRegimen() || { n: 30, d: 2, ab_tumor: 10, ab_early: 10, ab_late: 3 };
        if (!formEl) return existing;
        var val = function (name) {
          var el = formEl.querySelector('[name="' + name + '"]');
          if (!el || el.value === '') return null;
          var num = Number(el.value);
          return (!isNaN(num) && num > 0) ? num : null;
        };
        var nVal = val('n') || val('n1') || val('n_p') || existing.n;
        var dVal = val('d') || val('d1') || val('d_p') || existing.d;
        var abT = val('ab_tumor') || val('t_ab') || val('ab') || existing.ab_tumor;
        var abE = val('ab_early') || val('e_ab') || existing.ab_early;
        var abL = val('ab_late') || val('l_ab') || existing.ab_late;
        return { n: nVal, d: dVal, ab_tumor: abT, ab_early: abE, ab_late: abL };
      }

      if (modFormEl) {
        /* Khi mở từ liên kết dùng chung dữ liệu, tự điền thông số vào form */
        try {
          var applyFlag = sessionStorage.getItem('radiobio.applyShared.v1');
          if (applyFlag === '1') {
            sessionStorage.removeItem('radiobio.applyShared.v1');
            var sh = readSharedRegimen();
            if (sh) {
              var setIf = function (name, v) {
                var el = modFormEl.querySelector('[name="' + name + '"]');
                if (el && v !== null && v !== undefined) el.value = v;
              };
              if (curPath === '/module1') {
                setIf('n', sh.n); setIf('d', sh.d); setIf('d_total', +(sh.n * sh.d).toFixed(2));
                setIf('ab_tumor', sh.ab_tumor); setIf('ab_early', sh.ab_early); setIf('ab_late', sh.ab_late);
              } else if (curPath === '/module2') {
                setIf('n', sh.n); setIf('d', sh.d);
                setIf('t_ab', sh.ab_tumor); setIf('e_ab', sh.ab_early); setIf('l_ab', sh.ab_late);
              } else if (curPath === '/module3') {
                setIf('n1', sh.n); setIf('d1', sh.d); setIf('ab', sh.ab_tumor);
              } else if (curPath === '/module4') {
                setIf('n_p', sh.n); setIf('d_p', sh.d); setIf('ab', sh.ab_tumor);
              }
            }
          }
        } catch (e) {}

        var sharedCard = d.createElement('div');
        sharedCard.className = 'shared-regimen-card';
        sharedCard.innerHTML =
          '<div class="shared-regimen-pill">Dùng chung bộ dữ liệu</div>' +
          '<div class="shared-regimen-summary">' +
            '<span class="shared-check-ico"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg></span>' +
            '<div>' +
              '<div class="shared-regimen-title">Bộ dữ liệu phác đồ hiện tại</div>' +
              '<div class="shared-regimen-vals" id="sharedRegimenVals"></div>' +
            '</div>' +
          '</div>' +
          '<div class="shared-module-grid">' +
            '<button type="button" class="shared-mod-btn' + (curPath === '/module1' ? ' is-current' : '') + '" data-target="/module1">' +
              '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="16" height="20" x="4" y="2" rx="2"/><line x1="8" x2="16" y1="6" y2="6"/><path d="M16 10h.01M12 10h.01M8 10h.01M12 14h.01M8 14h.01M12 18h.01M8 18h.01M16 14v4"/></svg>' +
              '<span>BED (Không tái sinh)</span>' +
            '</button>' +
            '<button type="button" class="shared-mod-btn' + (curPath === '/module2' ? ' is-current' : '') + '" data-target="/module2">' +
              '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2"/></svg>' +
              '<span>BED (Có tái sinh)</span>' +
            '</button>' +
            '<button type="button" class="shared-mod-btn' + (curPath === '/module3' ? ' is-current' : '') + '" data-target="/module3">' +
              '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 3 4 7l4 4"/><path d="M4 7h16"/><path d="m16 21 4-4-4-4"/><path d="M20 17H4"/></svg>' +
              '<span>Chuyển đổi phác đồ</span>' +
            '</button>' +
            '<button type="button" class="shared-mod-btn' + (curPath === '/module4' ? ' is-current' : '') + '" data-target="/module4">' +
              '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="21" x2="14" y1="4" y2="4"/><line x1="10" x2="3" y1="4" y2="4"/><line x1="21" x2="12" y1="12" y2="12"/><line x1="8" x2="3" y1="12" y2="12"/><line x1="21" x2="16" y1="20" y2="20"/><line x1="12" x2="3" y1="20" y2="20"/><line x1="14" x2="14" y1="2" y2="6"/><line x1="8" x2="8" y1="10" y2="14"/><line x1="16" x2="16" y1="18" y2="22"/></svg>' +
              '<span>Sửa sai phân liều</span>' +
            '</button>' +
          '</div>';

        var resultSec = d.querySelector('.result-section');
        if (resultSec) {
          resultSec.appendChild(sharedCard);
        } else {
          modFormEl.insertAdjacentElement('afterend', sharedCard);
        }

        function refreshSharedSummary() {
          var reg = extractRegimenFromForm(modFormEl);
          writeSharedRegimen(reg);
          var totD = +(reg.n * reg.d).toFixed(2);
          var valsEl = d.getElementById('sharedRegimenVals');
          if (valsEl) {
            valsEl.innerHTML =
              '<span class="math-sym">D</span> = ' + totD + ' Gy' +
              '<span class="math-sep">·</span>' +
              '<span class="math-sym">n</span> = ' + reg.n +
              '<span class="math-sep">·</span>' +
              '<span class="math-sym">d</span> = ' + reg.d + ' Gy' +
              '<span class="math-sep">·</span>' +
              '<span class="math-sym">α/β</span> = ' + reg.ab_tumor + ' Gy';
          }
        }
        refreshSharedSummary();
        modFormEl.querySelectorAll('input[type="number"]').forEach(function (inp) {
          inp.addEventListener('input', refreshSharedSummary);
        });
        sharedCard.querySelectorAll('.shared-mod-btn').forEach(function (btn) {
          btn.addEventListener('click', function () {
            refreshSharedSummary();
            var tgt = btn.getAttribute('data-target');
            if (tgt && tgt !== curPath) {
              try { sessionStorage.setItem('radiobio.applyShared.v1', '1'); } catch (e) {}
              window.location.href = tgt;
            }
          });
        });
      }

      /* ============ XUẤT BẢNG BÁO CÁO (PDF / CSV / IN BÁO CÁO) ============ */
      var resSection = d.querySelector('.result-section');
      if (resSection) {
        var exportBox = d.createElement('div');
        exportBox.className = 'report-export-box';
        exportBox.innerHTML =
          '<span class="report-export-label">Xuất bảng báo cáo</span>' +
          '<div class="report-export-actions">' +
            '<button type="button" class="btn-export btn-export-pdf" id="exportPdfBtn">' +
              '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>' +
              'Tải PDF' +
            '</button>' +
            '<button type="button" class="btn-export btn-export-csv" id="exportCsvBtn">' +
              '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><rect x="7" y="10" width="3" height="7"/><rect x="12" y="7" width="3" height="10"/><rect x="17" y="13" width="3" height="4"/></svg>' +
              'Xuất CSV' +
            '</button>' +
            '<button type="button" class="btn-export btn-export-print" id="exportPrintBtn">' +
              '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 6 2 18 2 18 9"/><path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect x="6" y="14" width="12" height="8"/></svg>' +
              'In báo cáo' +
            '</button>' +
          '</div>';
        resSection.appendChild(exportBox);

        var pdfBtn = d.getElementById('exportPdfBtn');
        var printBtn = d.getElementById('exportPrintBtn');
        var csvBtn = d.getElementById('exportCsvBtn');
        if (pdfBtn) pdfBtn.addEventListener('click', function () { window.print(); });
        if (printBtn) printBtn.addEventListener('click', function () { window.print(); });
        if (csvBtn) {
          csvBtn.addEventListener('click', function () {
            var rows = [];
            var h2 = d.querySelector('.card-header h2');
            rows.push(['Báo cáo tính toán', h2 ? h2.textContent.trim() : 'BED Calculator']);
            rows.push(['Thời gian xuất', formatNow()]);
            rows.push([]);
            if (modFormEl) {
              rows.push(['Thông số đầu vào', 'Giá trị']);
              modFormEl.querySelectorAll('.field').forEach(function (fld) {
                var lb = fld.querySelector('label');
                var ip = fld.querySelector('input');
                if (lb && ip) rows.push([lb.textContent.replace(/\\s+/g, ' ').trim(), ip.value]);
              });
              rows.push([]);
            }
            var tbl = resSection.querySelector('table');
            if (tbl) {
              tbl.querySelectorAll('tr').forEach(function (tr) {
                var cells = [];
                tr.querySelectorAll('th, td').forEach(function (cell) {
                  cells.push(cell.textContent.replace(/\\s+/g, ' ').trim());
                });
                if (cells.length) rows.push(cells);
              });
            }
            var csv = '\\uFEFF' + rows.map(function (r) {
              return r.map(function (v) {
                var s = String(v === undefined || v === null ? '' : v).replace(/"/g, '""');
                return '"' + s + '"';
              }).join(',');
            }).join('\\r\\n');
            var blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
            var a = d.createElement('a');
            a.href = URL.createObjectURL(blob);
            var slug = curPath.replace(/[^a-z0-9]/gi, '') || 'baocao';
            a.download = 'bao-cao-' + slug + '.csv';
            d.body.appendChild(a);
            a.click();
            setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 300);
          });
        }
      }

      /* ============ CHỌN MÔ TÍNH TOÁN (BED CÓ TÁI SINH) ============ */
      var tissueInput = d.getElementById('tissueModeInput');
      var tissueGrid = d.getElementById('tissuePanelsGrid');
      var tissuePills = d.querySelectorAll('.tissue-pill');
      if (tissueInput && tissueGrid && tissuePills.length) {
        function applyTissueMode(mode) {
          tissueInput.value = mode;
          tissuePills.forEach(function (p) { p.classList.toggle('active', p.getAttribute('data-tissue') === mode); });
          var panels = tissueGrid.querySelectorAll('.tissue-panel');
          if (mode === 'all') {
            tissueGrid.className = 'grid-3';
            panels.forEach(function (pn) { pn.classList.remove('is-hidden'); });
          } else {
            tissueGrid.className = 'tissue-grid-single';
            panels.forEach(function (pn) {
              pn.classList.toggle('is-hidden', pn.getAttribute('data-tissue-panel') !== mode);
            });
          }
        }
        tissuePills.forEach(function (p) {
          p.addEventListener('click', function () {
            applyTissueMode(p.getAttribute('data-tissue') || 'tumor');
          });
        });
        applyTissueMode(tissueInput.value || 'tumor');
      }

      renderAuthAndHistory();
      syncSessionWithServer();
    })();
  </script>

  <script>
(function(){
  'use strict';
  const pairs = [["Kiểm tra kết nối Gemini thực tế", "Test actual Gemini connection"], ["Đã tìm thấy API key được lưu. Trạng thái Gemini chưa được xác minh; hãy nhấn “Kiểm tra kết nối Gemini thực tế”.", "A saved API key was found. Gemini connectivity has not been verified; click “Test actual Gemini connection”."], ["Chưa có Gemini API key. Giáo trình và các phép tính Python nội bộ vẫn dùng được.", "No Gemini API key is configured. The textbooks and built-in Python calculations remain available."], ["Đang gửi một yêu cầu kiểm tra thực tế đến Google Gemini API...", "Sending a live test request to the Google Gemini API..."], ["Đã lưu API key trên máy chủ. Đang kiểm tra khả năng gọi Gemini thực tế...", "The API key has been saved on the server. Testing live Gemini generation..."], ["Đang kiểm tra Gemini...", "Testing Gemini..."], ["Lưu khóa trên máy này", "Save API key on this device"], ["TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN, ĐHQG-HCM", "UNIVERSITY OF SCIENCE, VNU-HCM"], ["BỘ MÔN VẬT LÝ HẠT NHÂN – KỸ THUẬT HẠT NHÂN – VẬT LÝ Y KHOA", "DEPARTMENT OF NUCLEAR PHYSICS – NUCLEAR ENGINEERING – MEDICAL PHYSICS"], ["Mở trang chủ Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM", "Open the University of Science homepage"], ["Trang chủ Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM", "University of Science homepage"], ["Thông tin trường và bộ môn", "University and department information"], ["Accelerated Fractionation — LQ & BED Calculator", "Accelerated Fractionation — LQ & BED Calculator"], ["ĐIỀU HƯỚNG", "NAVIGATION"], ["Tổng quan & Lý thuyết", "Overview & Theory"], ["BED (Không tái sinh)", "BED (Without Repopulation)"], ["BED (Có tái sinh)", "BED (With Repopulation)"], ["Chọn nhanh phác đồ mẫu:", "Load Sample Regimen:"], ["Ví dụ lớp (Vú)", "Classroom Example (Breast)"], ["Chuẩn → CHART", "Standard → CHART"], ["Chuẩn → RTOG HFX", "Standard → RTOG HFX"], ["Chênh lệch BED khi làm tròn", "BED Difference on Rounding"], ["Độc tính mô lành muộn", "Late Normal-Tissue Toxicity"], ["Cảnh báo độc tính mô lành muộn", "Late Normal-Tissue Toxicity Warning"], ["Bảo vệ mô lành đáp ứng muộn", "Late Normal-Tissue Sparing"], ["Hiệu chỉnh theo thời gian điều trị", "Adjust for Overall Treatment Time"], ["(tùy chọn mở rộng)", "(optional extension)"], ["Chuyển đổi phác đồ", "Regimen Conversion"], ["Sửa sai phân liều", "Fractionation Error Correction"], ["Công thức & Tham số", "Formulas & Parameters"], ["Lịch sử tính toán", "Calculation History"], ["Lịch sử", "History"], ["Xóa tất cả", "Clear All"], ["Đăng nhập", "Sign In"], ["Tài khoản lưu lịch sử", "Account for Saving History"], ["Tạo tài khoản", "Create Account"], ["Tên đăng nhập (tối thiểu 4 ký tự)", "Username (at least 4 characters)"], ["Tên hiển thị", "Display Name"], ["Mật khẩu (tối thiểu 4 ký tự)", "Password (at least 4 characters)"], ["Nhập mật khẩu (tối thiểu 4 ký tự)", "Enter password (at least 4 characters)"], ["Khôi phục tài khoản & lịch sử từ tệp sao lưu (.json)", "Restore account & history from a backup file (.json)"], ["Khôi phục (.json)", "Restore (.json)"], ["Sao lưu (.json)", "Back up (.json)"], ["Đăng xuất", "Sign Out"], ["Chuyển giao diện sáng / tối", "Toggle light / dark theme"], ["Sáng / Tối", "Light / Dark"], ["Hệ thống tính toán Liều hiệu dụng sinh học, Chuyển đổi phác đồ và Sửa sai phân liều trong xạ trị", "A calculation system for biologically effective dose, regimen conversion, and fractionation error correction in radiotherapy"], ["* Công cụ phục vụ cho mục đích học tập, không được dùng để kê đơn hay quyết định điều trị lâm sàng.", "* This tool is for educational purposes only. It must not be used to prescribe or make clinical treatment decisions."], ["Công cụ mô phỏng học thuật môn Sinh học Bức xạ — Khoa Vật lý – Vật lý Kỹ thuật (Chuyên ngành Vật lý Y khoa)", "Academic simulation tool for Radiobiology — Faculty of Physics and Engineering Physics (Medical Physics major)"], ["Nhóm thực hiện: Nhóm 8", "Project team: Group 8"], ["Tổng quan đề tài", "Project Overview"], ["Mô hình hóa tác dụng sinh học của phân liều xạ trị dựa trên phương trình Tuyến tính – Bậc hai (LQ)", "Modeling the biological effects of radiotherapy fractionation using the Linear–Quadratic (LQ) model"], ["Trong xạ trị, cùng một tổng liều vật lý", "In radiotherapy, the same total physical dose"], ["nhưng thay đổi số phân liều", "but changing the number of fractions"], ["liều mỗi phân liều", "dose per fraction"], ["và tổng thời gian điều trị", "and overall treatment time"], ["sẽ tạo ra đáp ứng sinh học khác nhau trên", "can produce different biological responses in"], ["mô bướu", "tumour tissue"], ["mô lành", "normal tissue"], ["Website triển khai 4 phần tính toán thống nhất, phát triển từ giáo trình do", "The website provides four integrated calculation functions developed from the course materials provided by"], ["GVHD TS. Nguyễn Thị Cẩm Thu", "advisor Dr. Nguyễn Thị Cẩm Thu"], ["cung cấp.", "."], ["BED không tính đến tái sinh", "BED without repopulation"], ["Tính đồng thời", "Simultaneously calculate"], ["cho mô bướu, mô lành đáp ứng sớm và mô lành đáp ứng muộn:", "for tumour tissue, early-responding normal tissue, and late-responding normal tissue:"], ["BED có tính đến tái sinh", "BED with repopulation"], ["Hiệu chỉnh theo tổng thời gian xạ", "Adjust for overall treatment time"], ["thời gian trì hoãn", "kick-off time"], ["và hệ số tái sinh", "and repopulation factor"], ["Chuyển đổi phác đồ điều trị", "Radiotherapy Regimen Conversion"], ["Chuyển đổi giữa các mức phân liều theo nguyên tắc đẳng hiệu quả, kèm số phân liều lý thuyết và làm tròn nguyên:", "Convert between fractionation schedules using the equieffective principle, including the theoretical number of fractions and integer rounding:"], ["Xác định tổng liều còn lại", "Determine the remaining total dose"], ["liều hiệu chỉnh", "corrected dose per fraction"], ["và số phân liều hiệu chỉnh", "and corrected number of fractions"], ["Đặc biệt, trong chiến lược", "In particular, in the"], ["xạ trị phân liều gia tốc (Accelerated Fractionation)", "accelerated fractionation radiotherapy"], ["cho ung thư đầu – cổ, việc rút ngắn tổng thời gian điều trị", "strategy for head and neck cancer, shortening the overall treatment time"], ["giúp triệt tiêu hiện tượng tái tăng sinh tế bào bướu sau mốc", "helps counteract accelerated tumour-cell repopulation after"], ["từ đó nâng cao tỷ lệ kiểm soát tại chỗ.", "thereby improving local tumour control."], ["hỗ trợ pha tăng cường (Boost) và quy đổi", "supporting a boost phase and"], ["Đây là cơ sở sinh học trực tiếp của", "This is the direct biological rationale for"], ["xạ trị tăng tốc (Accelerated Fractionation)", "accelerated radiotherapy (Accelerated Fractionation)"], ["nhằm ngăn chặn sự tăng sinh bù trừ của tế bào bướu khi kéo dài thời gian điều trị.", "to prevent compensatory tumour-cell proliferation during prolonged treatment."], ["Nền tảng sinh học & toán học cốt lõi", "Core Biological & Mathematical Concepts"], ["5 chữ R trong sinh học xạ trị:", "The 5 Rs of radiobiology:"], ["Repair", "Repair"], ["Reoxygenation", "Reoxygenation"], ["Redistribution", "Redistribution"], ["Repopulation", "Repopulation"], ["Radiosensitivity", "Radiosensitivity"], ["Sửa chữa", "Repair"], ["Tái tạo lại oxy", "Reoxygenation"], ["Tái phân bố", "Redistribution"], ["Tái dân số tế bào", "Repopulation"], ["Sự nhạy xạ", "Radiosensitivity"], ["Tỷ lệ sống sót tế bào (LQ):", "Cell survival fraction (LQ):"], ["phân liều bằng nhau:", "equal fractions:"], ["Liều hiệu dụng sinh học:", "Biologically effective dose:"], ["Công thức, Tham số & Tài liệu", "Formulas, Parameters & References"], ["Chuẩn hóa ký hiệu theo bài giảng trên lớp, Hall & Giaccia và Basic Clinical Radiobiology", "Notation standardized to the course lectures, Hall & Giaccia, and Basic Clinical Radiobiology"], ["Nội dung / Đại lượng", "Item / Quantity"], ["Phương trình toán học", "Mathematical Equation"], ["Ký hiệu & Đơn vị", "Symbols & Units"], ["số phân liều", "number of fractions"], ["liều/phân liều (Gy)", "dose per fraction (Gy)"], ["thời gian xạ", "overall treatment time"], ["thời gian trì hoãn (ngày)", "kick-off time (days)"], ["Chuyển đổi phác đồ", "Regimen Conversion"], ["làm tròn số nguyên và kiểm tra lại", "round to an integer and recalculate"], ["Sửa sai phân liều", "Fractionation Error Correction"], ["kế hoạch", "planned"], ["xạ sai", "incorrectly delivered"], ["hiệu chỉnh", "corrected"], ["Liều tương đương 2 Gy", "Equivalent Dose in 2 Gy Fractions"], ["Hao hụt liều do tái sinh", "Dose Loss Due to Repopulation"], ["Hằng số tái sinh chuẩn:", "Standard repopulation factor:"], ["(xương, mô liên kết);", "(bone, connective tissue);"], ["(tủy sống)", "(spinal cord)"], ["Bảng tham số các phác đồ tăng tốc chuẩn", "Standard Accelerated Fractionation Regimen Parameters"], ["Phác đồ", "Regimen"], ["Chiến lược phân liều", "Fractionation Strategy"], ["Thời gian $T$ (ngày)", "Overall Time $T$ (days)"], ["Các thử nghiệm lâm sàng & hướng dẫn chuẩn:", "Key clinical trials & guidelines:"], ["Bảng tham số minh họa", "Illustrative Parameter Table"], ["Đối tượng mô / Endpoint", "Tissue / Endpoint"], ["Giá trị", "Value"], ["minh họa", "illustrative"], ["Đặc điểm sinh học cần lưu ý", "Relevant Biological Characteristics"], ["Mô bướu", "Tumour"], ["Mô lành đáp ứng sớm", "Early-responding normal tissue"], ["Mô lành đáp ứng muộn", "Late-responding normal tissue"], ["Có thể xuất hiện tái sinh nhanh sau thời gian trì hoãn", "Accelerated repopulation may occur after a kick-off time"], ["Có khả năng tái sinh trong liệu trình", "May repopulate during the treatment course"], ["Không mặc định", "Do not assume"], ["cho mọi mô lành", "for all normal tissues"], ["Nhạy mạnh với liều mỗi phân liều", "Highly sensitive to dose per fraction"], ["Không so sánh trực tiếp BED khác", "BED values with different"], ["Tài liệu tiêu biểu", "Selected References"], ["Slide bài giảng & ghi chép môn Sinh học Bức xạ", "Radiobiology lecture slides and course notes"], ["Chương 6: Mô hình tuyến tính bậc hai và Chương 7: Thời gian, liều, phân liều trong xạ trị", "Chapter 6: The Linear–Quadratic Model; Chapter 7: Time, Dose, and Fractionation in Radiotherapy"], ["Thông số phác đồ xạ trị", "Radiotherapy Schedule Parameters"], ["Thông số phác đồ & thời gian điều trị chung", "Schedule Parameters & Overall Treatment Time"], ["Số phân liều", "Number of Fractions"], ["Số phân liều gốc", "Original Number of Fractions"], ["Số phân liều kế hoạch", "Planned Number of Fractions"], ["Số phân liều sai", "Number of Incorrect Fractions"], ["Số phân liều xạ sai", "Number of Incorrectly Delivered Fractions"], ["Số phân liều hiệu chỉnh", "Corrected Number of Fractions"], ["Liều mỗi phân liều", "Dose per Fraction"], ["Liều mỗi phân liều gốc", "Original Dose per Fraction"], ["Liều mỗi phân liều mới", "New Dose per Fraction"], ["Liều kế hoạch", "Planned Dose"], ["Liều đã phát sai", "Incorrectly Delivered Dose"], ["Tổng liều đối chiếu", "Reference Total Dose"], ["Tổng liều kế hoạch", "Planned Total Dose"], ["Tổng liều còn lại", "Remaining Total Dose"], ["Tổng liều vật lý", "Total Physical Dose"], ["Liều mỗi phân liều", "Dose per Fraction"], ["Tỷ số", "Ratio"], ["theo từng nhóm mô", "by Tissue Type"], ["Mô bướu (Gy)", "Tumour (Gy)"], ["Mô lành đáp ứng sớm (Gy)", "Early-responding Normal Tissue (Gy)"], ["Mô lành đáp ứng muộn (Gy)", "Late-responding Normal Tissue (Gy)"], ["BED Mô bướu", "Tumour BED"], ["BED Mô lành sớm", "Early-responding Normal Tissue BED"], ["BED Mô lành muộn", "Late-responding Normal Tissue BED"], ["Mô lành sớm", "Early-responding normal tissue"], ["Mô lành muộn", "Late-responding normal tissue"], ["niêm mạc, da", "mucosa, skin"], ["tủy sống, xương", "spinal cord, bone"], ["Tỷ số α/β", "α/β Ratio"], ["Tỷ số $\\alpha/\\beta$", "α/β Ratio"], ["Tỷ số \\alpha/\\beta", "α/β Ratio"], ["Thời gian xạ", "Treatment Time"], ["Thời gian xạ T", "Treatment Time T"], ["Thời gian trì hoãn", "Kick-off Time"], ["Hệ số tái sinh", "Repopulation Factor"], ["Chọn nhóm mô cần tính:", "Select Tissue Type(s) to Calculate:"], ["Cả ba", "All Three"], ["1. Mô bướu", "1. Tumour"], ["2. Mô lành đáp ứng sớm", "2. Early-responding Normal Tissue"], ["3. Mô lành đáp ứng muộn", "3. Late-responding Normal Tissue"], ["BED₀", "BED₀"], ["Hao hụt do tái sinh", "BED Loss Due to Repopulation"], ["BED hiệu chỉnh", "Corrected BED"], ["BED hiệu chỉnh (Gy)", "Corrected BED (Gy)"], ["Đối tượng / Endpoint", "Tissue / Endpoint"], ["Đối tượng", "Tissue"], ["Quá trình tính toán", "Calculation Steps"], ["Chi tiết thay số & Đối chiếu BED", "Substitution Details & BED Comparison"], ["Diễn giải & giới hạn:", "Interpretation & Limitations:"], ["Diễn giải & lưu ý học thuật:", "Interpretation & Academic Notes:"], ["Lưu ý kiểm tra", "Consistency Check"], ["Lưu ý kiểm tra $D = n \\times d$:", "Check $D = n \\times d$ consistency:"], ["Biểu đồ cột: So sánh BED giữa các nhóm mô", "Bar Chart: BED Comparison Across Tissue Types"], ["Biểu đồ đường: Sự suy giảm BED", "Line Chart: BED Reduction"], ["Biểu đồ quỹ đạo tích lũy BED qua từng phân liều (Kế hoạch và Sau sửa sai)", "Cumulative BED Across Fractions (Planned vs. Corrected)"], ["Đường cong Đẳng hiệu quả (Iso-effect): Tổng liều D theo liều mỗi phân liều d", "Equieffective Curve (Iso-effect): Total Dose D vs. Dose per Fraction d"], ["Mọi điểm trên đường cong đều cho cùng", "Every point on the curve has the same"], ["Khi tăng $d$, tổng liều $D$ cần thiết giảm xuống.", "As $d$ increases, the required total dose $D$ decreases."], ["Số phân liều lý thuyết", "Theoretical Number of Fractions"], ["Phương án làm tròn xuống", "Rounded-Down Option"], ["Phương án làm tròn lên", "Rounded-Up Option"], ["Phương án làm tròn số phân liều", "Fraction-Count Rounding Option"], ["Làm tròn xuống", "Round Down"], ["Làm tròn lên", "Round Up"], ["Tổng liều mới", "New Total Dose"], ["Chênh lệch so với", "Difference from"], ["Giai đoạn điều trị", "Treatment Phase"], ["Kế hoạch ban đầu", "Original Plan"], ["Phần đã xạ sai", "Incorrectly Delivered Portion"], ["Phần hiệu chỉnh còn lại", "Remaining Corrected Portion"], ["Tham số đối chiếu BED", "BED Comparison Parameters"], ["Thêm pha tăng cường (Boost)", "Add Boost Phase"], ["Số phân liều pha tăng cường", "Boost Phase Fractions"], ["Liều mỗi phân liều pha tăng cường", "Boost Phase Dose per Fraction"], ["Phác đồ hoàn tất trước mốc tái sinh", "Regimen completed before repopulation kick-off time"], ["bảo toàn 100%", "preserving 100% of"], ["Thời gian điều trị vượt quá", "Treatment time exceeded"], ["do tái sinh tăng tốc.", "due to accelerated repopulation."], ["Mô lành đáp ứng sớm (niêm mạc, da) cũng có thể tái sinh nên cho phép nhập hệ số", "Early-responding normal tissues (mucosa, skin) can also repopulate, so a repopulation factor"], ["khi cần tính tái sinh mô lành.", "can be entered when normal-tissue repopulation is modeled."], ["Tính BED có tái sinh", "Calculate BED with Repopulation"], ["Tình huống sai phân liều mẫu:", "Sample Fractionation Error Scenarios:"], ["Quá liều (Ví dụ lớp)", "Overdose (Classroom Example)"], ["Quá liều nặng", "Severe Overdose"], ["Thiếu liều (Giảm liều nhầm)", "Underdose (Accidental Dose Reduction)"], ["Độ lệch BED sau hiệu chỉnh", "Post-Correction BED Difference"], ["Đối chiếu mô lành đáp ứng muộn", "Late Normal-Tissue Comparison"], ["kiểm tra độ an toàn tủy sống/xương", "spinal cord/bone safety check"], ["Công thức này ưu tiên bảo toàn tổng liều vật lý", "This formula prioritizes preserving total physical dose"], ["và cân bằng", "and balancing"], ["sau đó đối chiếu lại độ lệch BED thực tế.", "then checks the actual BED deviation."], ["Tính hiệu chỉnh phân liều", "Calculate Fractionation Correction"], ["Tính chuyển đổi phác đồ", "Convert Regimen"], ["Nạp nhanh phác đồ thử nghiệm:", "Load Trial Regimen Preset:"], ["Tính BED & EQD2", "Calculate BED & EQD2"], ["Tỷ số điều trị thực tế", "Actual Therapeutic Ratio"], ["Tỷ số tham chiếu chuẩn", "Standard Reference Ratio"], ["Tỷ số điều trị", "Therapeutic Ratio"], ["Tăng lợi thế bảo vệ mô lành muộn", "Increased late normal-tissue sparing advantage"], ["Giảm lợi thế bảo vệ mô lành muộn", "Reduced late normal-tissue sparing advantage"], ["so với chuẩn 2 Gy", "vs. 2 Gy standard"], ["Mốc tham chiếu chuẩn (2.0 Gy)", "Standard reference benchmark (2.0 Gy)"], ["Nhận xét lâm sàng:", "Clinical Note:"], ["Cỡ liều mỗi buổi lớn", "Large dose per fraction"], ["Làm tăng mạnh BED ở mô lành đáp ứng muộn", "Sharply increases BED in late-responding normal tissue"], ["cần thận trọng nguy cơ biến chứng muộn ở tủy sống, xương.", "watch carefully for late complication risks in the spinal cord and bone."], ["Phân liều chuẩn", "Standard fractionation"], ["Mốc tham chiếu cơ bản trong lâm sàng, cân bằng giữa kiểm soát bướu và độc tính mô lành.", "Baseline clinical reference balancing tumour control and normal-tissue toxicity."], ["Cỡ liều nhỏ", "Small dose per fraction"], ["Phát huy hiệu ứng bảo vệ mô lành đáp ứng muộn (sparing effect), giảm đáng kể BED trên tủy sống và xương so với liều chuẩn.", "Enhances late normal-tissue sparing, substantially lowering BED on the spinal cord and bone compared with standard fractionation."], ["Biểu đồ cột: So sánh BED và EQD2 giữa các nhóm mô", "Bar Chart: BED and EQD2 Comparison Across Tissue Types"], ["Liều sinh học (Gy)", "Biological Dose (Gy)"], ["Tính BED", "Calculate BED"], ["Nạp lại ví dụ lớp", "Load Classroom Example"], ["Vui lòng kiểm tra lại các thông số đầu vào.", "Please check the input parameters."], ["Lỗi dữ liệu:", "Input Error:"], ["Tất cả thông số đầu vào phải là số dương (> 0).", "All input parameters must be positive numbers (> 0)."], ["Số phân liều (n) phải là số nguyên dương.", "The number of fractions (n) must be a positive integer."], ["Số phân liều (n) phải là số nguyên dương", "The number of fractions (n) must be a positive integer"], ["Liều mỗi phân liều (d) và thời gian xạ (T) phải là số dương (> 0).", "Dose per fraction (d) and treatment time (T) must be positive (> 0)."], ["Tỷ số α/β phải là số dương (> 0).", "The α/β ratio must be positive (> 0)."], ["Mô bướu (Tumor)", "Tumour"], ["màu cam", "orange"], ["màu xanh ngọc", "teal"], ["để hội tụ về đúng BED mục tiêu.", "to converge to the target BED."], ["Cùng tổng liều vật lý", "At the same total physical dose"], ["nhưng mô đáp ứng muộn", "late-responding tissue"], ["có giá trị", "has a"], ["cao hơn rõ rệt so với mô bướu và mô lành đáp ứng sớm.", "substantially higher value than tumour and early-responding normal tissue."], ["Rút ngắn thời gian", "Shortening the treatment time"], ["(xạ trị tăng tốc) giúp bảo toàn", "(accelerated radiotherapy) helps preserve"], ["Mô lành đáp ứng sớm cũng có thể tái sinh nên cho phép nhập riêng hệ số", "Early-responding normal tissue can also repopulate, so its repopulation factor can be entered separately rather than assuming"], ["thay vì mặc định bằng", "by default."], ["Giả định tổn thương dưới mức gây chết được sửa chữa hoàn toàn giữa các phân liều và chưa xét tái sinh tế bào theo thời gian. Không so sánh trực tiếp giá trị BED giữa hai endpoint có", "Assumes that sublethal damage is fully repaired between fractions and does not account for time-dependent cellular repopulation. Do not directly compare BED values for endpoints with different"], ["khác nhau.", "."], ["Website triển khai", "The website provides"], ["4 phần tính toán thống nhất", "four integrated calculation functions"], ["Số phân liều gốc (n1) phải là số nguyên dương.", "The original number of fractions (n1) must be a positive integer."], ["Số phân liều kế hoạch (n_p) phải là số nguyên dương.", "The planned number of fractions (n_p) must be a positive integer."], ["Số phân liều xạ sai (n_e) phải là số nguyên dương.", "The number of incorrectly delivered fractions (n_e) must be a positive integer."], ["Tổng liều vật lý (D)", "Total Physical Dose (D)"], ["Hao hụt do tái sinh", "BED Loss Due to Repopulation"], ["Biểu đồ đường:", "Line Chart:"], ["Đường cong gãy khúc sau mốc", "The curve changes slope after"], ["độ dốc", "slope"], ["ngày", "days"], ["Gy/ngày", "Gy/day"], ["phân liều", "fractions"], ["buổi", "session"], ["Tính đồng thời", "Calculate simultaneously"], ["Biểu đồ", "Chart"], ["Ví dụ lớp:", "Classroom example:"], ["Ví dụ lớp", "Classroom example"], ["Tính BED", "Calculate BED"], ["Công thức toán học", "Mathematical formula"], ["Mô lành đáp ứng sớm", "Early-responding normal tissue"], ["Mô lành đáp ứng muộn", "Late-responding normal tissue"], ["Tổng liều", "Total Dose"], ["Liều / phân liều", "Dose / Fraction"], ["Liều mỗi phân liều mới", "New Dose per Fraction"], ["Số phân liều mới", "New Number of Fractions"], ["Lượng BED giảm do tái sinh", "BED reduction due to repopulation"], ["Mức phân liều mới", "New Dose per Fraction"], ["Kế hoạch ban đầu (p)", "Original Plan (p)"], ["Phần đã xạ sai (e)", "Incorrectly Delivered Portion (e)"], ["Phần hiệu chỉnh còn lại (c)", "Remaining Corrected Portion (c)"], ["Tham số phác đồ & thời gian điều trị chung", "Schedule Parameters & Overall Treatment Time"], ["Thông số phác đồ & thời gian điều trị chung", "Schedule Parameters & Overall Treatment Time"], ["Phác đồ chuẩn ban đầu (1)", "Original Standard Regimen (1)"], ["Phác đồ mục tiêu (2) & đặc tính mô", "Target Regimen (2) & Tissue Characteristics"], ["Sửa sai phân liều", "Fractionation Error Correction"], ["BED cho mô lành và mô bướu không tính đến tái sinh", "BED for Tumour and Normal Tissues Without Repopulation"], ["BED cho mô lành và mô bướu tính đến tái sinh", "BED for Tumour and Normal Tissues with Repopulation"], ["Chuyển đổi phác đồ điều trị", "Radiotherapy Regimen Conversion"], ["Tỷ số $\\alpha/\\beta$ theo từng nhóm mô", "α/β Ratio by Tissue Type"], ["Nạp lại ví dụ lớp (60 Gy/30F)", "Reload classroom example (60 Gy/30 fractions)"], ["Nạp lại ví dụ lớp (60 Gy/30F, T=39)", "Reload classroom example (60 Gy/30 fractions, T = 39 days)"], ["Nạp lại ví dụ lớp (50 Gy/25F → 3 Gy)", "Reload classroom example (50 Gy/25 fractions → 3 Gy)"], ["Nạp lại ví dụ lớp (30×1.8 Gy, sai 5F×2 Gy)", "Reload classroom example (30 × 1.8 Gy, first 5 fractions incorrectly delivered at 2 Gy)"], ["Tổng liều vật lý (D)", "Total Physical Dose (D)"], ["Đối tượng", "Tissue"], ["Đặc điểm sinh học cần lưu ý", "Relevant Biological Characteristics"], ["Diễn giải học thuật:", "Academic Interpretation:"], ["Không được dùng để kê đơn hay quyết định điều trị lâm sàng.", "Must not be used to prescribe or make clinical treatment decisions."], ["Lưu ý:", "Note:"], ["Trợ lý học thuật Sinh học bức xạ", "Academic Radiobiology Assistant"], ["Chào bạn! Mình có thể hỗ trợ gì?", "Hello! How can I help you?"], ["Hỏi lý thuyết, xin ví dụ có lời giải, mô tả tình huống thực tế, gửi số liệu để tính hoặc nhờ hướng dẫn sử dụng website. Mình dùng giáo trình làm nền tảng, Gemini để phân tích/tổng hợp theo câu hỏi và Python để kiểm tra phép tính.", "Ask about theory, request worked examples, describe real-world scenarios, provide data for calculations, or get help using the website. I use the textbooks as the foundation and call Gemini when a new example or extended analysis is needed."], ["Hỏi Radiobiology AI", "Ask Radiobiology AI"], ["Hỏi trợ lý Sinh học bức xạ", "Ask the Radiobiology Assistant"], ["Mở Radiobiology AI Assistant", "Open Radiobiology AI Assistant"], ["Đóng cửa sổ chat", "Close chat window"], ["Đang truy xuất giáo trình, đối chiếu kiến thức và phân tích câu hỏi...", "Reviewing context and selecting an appropriate response..."], ["Không gửi được câu hỏi. Bạn thử lại nhé.", "Could not send your question. Please try again."], ["Mình chưa tạo được câu trả lời. Bạn thử diễn đạt theo cách khác nhé.", "I could not generate an answer. Please try rephrasing your question."], ["Máy chủ AI mất hơn 160 giây để phản hồi. Bạn kiểm tra kết nối Gemini/quota rồi thử lại; các phép tính trực tiếp bằng Python vẫn hoạt động.", "The AI server is taking too long to respond. Please try again shortly. Basic questions and built-in calculations can still be handled without Gemini."], ["Không kết nối được máy chủ trợ lý. Hãy kiểm tra cửa sổ CMD và kết nối Internet.", "Could not connect to the assistant server. Please check the CMD window and your Internet connection."], ["Kết nối Gemini cho câu hỏi nâng cao (không bắt buộc)", "Connect Gemini for advanced questions (optional)"], ["Khi kết nối API key, các câu hỏi chuyên môn sẽ dùng giáo trình làm nguồn chính và Gemini để tổng hợp, phân tích. Phép tính được kiểm chứng bằng Python. Tạo khóa tại", "Basic questions, textbook lookup, website guidance, and Python calculations work without an API key. Gemini is only used for advanced analysis or synthesis. Create a key at"], ["Không bật Billing nếu bạn chỉ muốn dùng Free Tier.", "Do not enable Billing if you only want to use the Free Tier."], ["Dán Gemini API key từ Google AI Studio", "Paste your Gemini API key from Google AI Studio"], ["Lưu khóa trên máy này", "Save key on this device"], ["Bạn chưa dán Gemini API key.", "You have not pasted a Gemini API key."], ["Đang lưu khóa...", "Saving key..."], ["Không lưu được Gemini API key.", "Could not save the Gemini API key."], ["Đã kết nối Gemini thành công.", "Gemini connected successfully."], ["Mình đã kết nối Gemini. Mình vẫn ưu tiên giáo trình và tính toán nội bộ; khi bạn cần ví dụ mới, ứng dụng thực tế hoặc phân tích chuyên sâu, mình sẽ dùng Gemini để trả lời đầy đủ hơn.", "Gemini is now connected. I will continue to prioritize the textbooks and built-in calculations. When you need a new example, practical application, or in-depth analysis, I will use Gemini to provide a more complete answer."], ["Chưa kết nối Gemini. Giáo trình, tra cứu PubMed và các phép tính nội bộ vẫn dùng được.", "Gemini is not connected. Textbook lookup, PubMed search, and built-in calculations are still available."], ["Không kiểm tra được trạng thái kết nối. Bạn vẫn có thể thử lưu API key.", "Could not check the connection status. You can still try saving your API key."], ["Chưa kết nối", "Not connected"], ["Đã trả lời bằng giáo trình/Python", "Answered using textbooks/Python"], ["Đang xử lý", "Processing"], ["Trợ lý đang suy nghĩ", "The assistant is thinking"], ["Bạn có thể hỏi về khái niệm, cơ chế, công thức, ví dụ học thuật, bài tập tính toán, phân liều gia tốc, đáp ứng mô, DNA, oxy, LQ/BED/EQD2 và cách dùng các chức năng của website.", "You can ask about concepts, mechanisms, formulas, academic examples, calculation exercises, accelerated fractionation, tissue response, DNA, oxygen, LQ/BED/EQD2, and how to use the website."], ["Mình sẽ ưu tiên trả lời nội bộ; chỉ chuyển sang Gemini khi cần phân tích/tổng hợp nâng cao hoặc ví dụ mới chưa có trong kho nội bộ.", "I will prioritize local answers and use Gemini only when advanced analysis, synthesis, or new examples not available in the local knowledge base are needed."], ["Mình hỗ trợ Sinh học bức xạ và Vật lý xạ trị.", "I can help with radiobiology and radiation therapy physics."], ["Bạn hãy nhập câu hỏi trước nhé.", "Please enter a question first."], ["Câu hỏi hơi dài. Bạn vui lòng rút gọn còn tối đa 4.000 ký tự.", "Your question is a little too long. Please shorten it to no more than 4,000 characters."], ["Bạn gửi câu hỏi hơi nhanh. Chờ một chút rồi thử lại nhé.", "You are sending questions too quickly. Please wait a moment and try again."], ["Mình nhận diện được dạng bài nhưng có thông số chưa hợp lệ:", "I recognized the problem type, but one or more parameters are invalid:"], ["Bạn kiểm tra lại giá trị và đơn vị nhé.", "Please check the values and units."], ["Chưa đủ thông tin để kết luận chắc chắn.", "There is not enough information to reach a confident conclusion."], ["Mình không tìm thấy đoạn giáo trình đủ sát để trả lời chắc chắn câu hỏi này.", "I could not find a sufficiently relevant textbook passage to answer this question confidently."], ["Nguồn tham khảo", "References"], ["Tài liệu tham khảo", "References"], ["Tìm kiếm tài liệu", "Search literature"], ["Tra cứu giáo trình", "Search textbooks"], ["Câu hỏi của bạn", "Your question"], ["Câu trả lời", "Answer"], ["Gửi câu hỏi", "Send question"], ["Nhập câu hỏi về Sinh học bức xạ...", "Ask a radiobiology question..."], ["Cài đặt Gemini API", "Gemini API settings"], ["Cài đặt kết nối AI", "AI connection settings"], ["Tạo khóa tại", "Create a key at"], ["Dữ liệu gửi lên Gemini có thể được Google dùng để cải thiện sản phẩm. Không nhập thông tin bệnh nhân hoặc dữ liệu định danh.", "Content sent to Gemini may be used by Google to improve its products. Do not enter patient information or personally identifying data."], ["Công cụ mô phỏng học thuật môn Sinh học Bức xạ", "Academic simulation tool for Radiobiology"], ["Khoa Vật lý – Vật lý Kỹ thuật", "Faculty of Physics and Engineering Physics"], ["Chuyên ngành Vật lý Y khoa", "Medical Physics major"], ["Trong xạ trị", "In radiotherapy"], ["cùng một tổng liều vật lý", "the same total physical dose"], ["tổng thời gian điều trị", "overall treatment time"], ["đáp ứng sinh học", "biological response"], ["trong xạ trị", "in radiotherapy"], ["sinh học bức xạ", "radiobiology"], ["vật lý xạ trị", "radiation therapy physics"], ["phân liều gia tốc", "accelerated fractionation"], ["hiệu chỉnh phân liều", "fractionation correction"], ["tái sinh tế bào", "cellular repopulation"], ["thời gian điều trị", "treatment time"], ["liều mỗi lần chiếu", "dose per fraction"], ["tổng liều vật lý", "total physical dose"], ["đường cong sống sót", "survival curve"], ["tỷ lệ sống sót", "surviving fraction"], ["tổn thương DNA", "DNA damage"], ["sửa chữa DNA", "DNA repair"], ["tái oxy hóa", "reoxygenation"], ["tái phân bố", "redistribution"], ["độ nhạy bức xạ", "radiosensitivity"], ["sửa chữa tổn thương dưới mức gây chết", "sublethal damage repair"], ["hiệu ứng oxy", "oxygen effect"], ["tỷ số tăng cường oxy", "oxygen enhancement ratio"], ["khả năng sống sót", "survival"], ["liều hiệu dụng sinh học", "biologically effective dose"], ["phương trình tuyến tính – bậc hai", "linear–quadratic equation"], ["mô hình tuyến tính – bậc hai", "linear–quadratic model"], ["công thức tính", "calculation formula"], ["ý nghĩa sinh học", "biological significance"], ["đáp ứng mô", "tissue response"], ["mô đáp ứng sớm", "early-responding tissue"], ["mô đáp ứng muộn", "late-responding tissue"], ["tổn thương dưới mức gây chết", "sublethal damage"], ["phân liều bằng nhau", "equal fractions"], ["hệ số tái sinh", "repopulation factor"], ["hệ số sửa chữa", "repair factor"], ["thông số đầu vào", "input parameters"], ["kết quả tính toán", "calculation results"], ["kết quả tính", "calculated result"], ["tổng quan đề tài", "project overview"], ["công thức & tham số", "formulas & parameters"], ["tổng quan & lý thuyết", "overview & theory"], ["đăng nhập", "sign in"], ["đăng xuất", "sign out"], ["tạo tài khoản", "create account"], ["khôi phục", "restore"], ["sao lưu", "back up"], ["thông tin trường và bộ môn", "university and department information"], ["điều hướng", "navigation"], ["tên đăng nhập", "username"], ["tên hiển thị", "display name"], ["mật khẩu", "password"], ["lịch sử tính toán", "calculation history"], ["xóa tất cả", "clear all"], ["hướng dẫn sử dụng", "user guide"], ["hướng dẫn", "guide"], ["chọn nhóm mô cần tính", "select tissue type(s) to calculate"], ["phác đồ điều trị", "treatment regimen"], ["phác đồ gốc", "original regimen"], ["phác đồ mới", "new regimen"], ["số phân liều mới", "new number of fractions"], ["liều mới mỗi phân liều", "new dose per fraction"], ["liều còn lại", "remaining dose"], ["sửa sai", "correction"], ["cảnh báo", "warning"], ["lưu ý", "note"], ["lưu ý học thuật", "academic note"], ["giải thích", "explanation"], ["tham số", "parameters"], ["đơn vị", "units"], ["giờ", "hours"], ["phút", "minutes"], ["Logo Bộ môn Vật lý Hạt nhân - Kỹ thuật Hạt nhân - Vật lý Y khoa", "Department of Nuclear Physics, Nuclear Engineering and Medical Physics logo"], ["Logo Trường Đại học Khoa học Tự nhiên - ĐHQG-HCM", "University of Science, VNU-HCM logo"], ["Mở trang chủ Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM", "Open the University of Science homepage"], ["Trang chủ Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM", "University of Science homepage"], ["Mở trang chủ Bộ môn Vật lý Hạt nhân – Kỹ thuật Hạt nhân – Vật lý Y khoa", "Open the Department of Nuclear Physics, Nuclear Engineering and Medical Physics homepage"], ["Trang chủ Bộ môn Vật lý Hạt nhân – Kỹ thuật Hạt nhân – Vật lý Y khoa", "Department of Nuclear Physics, Nuclear Engineering and Medical Physics homepage"], ["Nhập câu hỏi", "Enter your question"], ["Ví dụ: nhom8", "Example: group8"], ["Ví dụ: abc", "Example: abc"], ["Đóng", "Close"], ["Gửi", "Send"], ["Với phác đồ 6 tuần trên lớp", "For the 6-week classroom regimen"], ["Hiển thị độ lệch BED trong", "Display the BED difference during"], ["(Chương 9–12 & Chương 16).", "(Chapters 9–12 & Chapter 16)."], ["(Chương 3 & Chương 23).", "(Chapters 3 & Chapter 23)."], ["Đối chiếu BED", "BED comparison"], ["BED₀ (Không tái sinh)", "BED₀ (Without Repopulation)"], ["Đường đẳng hiệu quả", "Equieffective curve"], ["Đường đẳng hiệu quả (BED =", "Equieffective curve (BED ="], ["BED thực tế", "Actual BED"], ["BED mục tiêu", "Target BED"], ["Liều hiệu dụng sinh học (BED)", "Biologically Effective Dose (BED)"], ["Đây là website học tập và hỗ trợ tính toán về Sinh học bức xạ, Vật lý xạ trị, tập trung vào phân liều xạ trị và mô hình LQ/BED.", "This website is an educational platform for radiobiology and radiation therapy physics, with a focus on radiotherapy fractionation and the LQ/BED models."], ["Website có 4 chức năng tính toán chính:", "The website provides four main calculation functions:"], ["BED/EQD2 cơ bản; BED có hiệu chỉnh tái sinh theo thời gian; chuyển đổi phác đồ theo nguyên tắc đẳng hiệu quả BED; và tính phần liều hiệu chỉnh khi có sai khác phân liều.", "basic BED/EQD2; BED adjusted for time-dependent repopulation; regimen conversion based on BED equivalence; and calculation of dose corrections when delivered fractions differ from the planned schedule."], ["Ngoài ra còn có phần công thức, tham số và lý thuyết tham khảo.", "It also includes formulas, parameters, and reference theory."], ["Bạn có thể chọn chức năng ở thanh bên trái hoặc hỏi mình để được hướng dẫn chọn đúng chức năng.", "Select a function from the left navigation panel, or ask me to help you choose the appropriate tool."], ["Các kết quả chỉ phục vụ học tập, không dùng để quyết định điều trị lâm sàng.", "The results are for educational purposes only and must not be used to make clinical treatment decisions."], ["Website hiện có 4 nhóm tính toán:", "The website currently provides four calculation functions:"], ["BED cơ bản (Module 1):", "Basic BED (Module 1):"], ["tính BED và EQD2 từ số phân liều n, liều mỗi phân liều d và α/β; chưa xét tái sinh.", "calculates BED and EQD2 from the number of fractions n, dose per fraction d, and α/β; repopulation is not included."], ["BED có tái sinh (Module 2):", "BED with repopulation (Module 2):"], ["tính BED sau hiệu chỉnh theo tổng thời gian điều trị T, thời điểm bắt đầu tái sinh Tk và hệ số K.", "calculates BED after adjustment for overall treatment time T, repopulation kick-off time Tk, and factor K."], ["Chuyển đổi phác đồ (Module 3):", "Regimen conversion (Module 3):"], ["tìm số phân liều của phác đồ mới để đạt BED tương đương, sau đó so sánh phương án làm tròn.", "determines the number of fractions in a new regimen to achieve an equivalent BED, then compares integer-rounding options."], ["Sửa sai phân liều (Module 4):", "Fractionation error correction (Module 4):"], ["tính phần liều còn lại và liều mỗi phân liều hiệu chỉnh khi liều đã phát khác kế hoạch.", "calculates the remaining dose and corrected dose per fraction when the delivered dose differs from the plan."], ["Website còn có trang công thức/tham số và phần lý thuyết tổng quan.", "The website also includes a formulas/parameters page and an overview of the underlying theory."], ["Nếu bạn gửi mục tiêu cùng số liệu, mình sẽ chỉ module phù hợp và nói rõ còn thiếu thông số nào.", "If you provide your goal and available data, I can recommend the appropriate module and identify any missing parameters."], ["Bạn dùng website như sau:", "Use the website as follows:"], ["Chọn một chức năng ở thanh điều hướng bên trái.", "Select a function from the left navigation panel."], ["Nhập các thông số vào biểu mẫu (đọc đơn vị Gy, ngày và α/β ở nhãn từng ô).", "Enter the parameters in the form (check the units Gy, days, and α/β shown beside each field)."], ["Nhấn Tính toán để xem kết quả, bảng đối chiếu và đồ thị.", "Click Calculate to view the results, comparison table, and charts."], ["Chưa biết chọn chức năng nào? Hãy nói bạn muốn tính gì hoặc gửi nguyên đề bài; mình sẽ chỉ đúng module và liệt kê dữ liệu cần nhập.", "Not sure which function to choose? Tell me what you want to calculate or send the full problem; I will identify the correct module and list the required inputs."], ["Bạn chọn chức năng theo mục tiêu như sau:", "Choose a function based on your goal:"], ["Bạn gửi mục tiêu tính cùng các thông số đang có, mình sẽ chỉ chính xác module và dữ liệu còn thiếu.", "Share your calculation goal and the parameters you have; I will identify the appropriate module and any missing data."], ["Mình chỉ hỗ trợ các nội dung thuộc Sinh học bức xạ, Vật lý xạ trị và phân liều xạ trị.", "I can only help with topics related to radiobiology, radiation therapy physics, and radiotherapy fractionation."], ["Vì vậy, mình không thể trả lời câu hỏi không liên quan đến những chủ đề này nhé!", "I’m therefore unable to answer questions outside these subjects."], ["Các chữ R mô tả những yếu tố ảnh hưởng đến đáp ứng khi chia liều:", "The Rs describe factors that influence the response to fractionated irradiation:"], ["sửa chữa tổn thương dưới mức gây chết giữa các lần chiếu.", "repair of sublethal damage between fractions."], ["tế bào dịch chuyển qua các pha chu kỳ tế bào có độ nhạy xạ khác nhau.", "cells move through cell-cycle phases with different radiosensitivities."], ["các tế bào sống sót tăng sinh trở lại.", "surviving cells proliferate again."], ["vùng thiếu oxy có thể được oxy hóa tốt hơn giữa các phân liều.", "hypoxic regions may become better oxygenated between fractions."], ["độ nhạy hoặc tính kháng xạ nội tại của tế bào.", "the intrinsic radiosensitivity or radioresistance of cells."], ["Lưu ý: cách gọi chữ R thứ năm có thể khác giữa tài liệu; Hall & Giaccia nêu intrinsic resistance trong phần tổng kết.", "Note: the fifth R may be named differently across references; Hall & Giaccia use “intrinsic resistance” in their summary."], ["Phân liều gia tốc là cách rút ngắn tổng thời gian của liệu trình xạ trị so với lịch phân liều quy ước.", "Accelerated fractionation shortens the overall duration of a radiotherapy course compared with a conventional fractionation schedule."], ["Mục tiêu sinh học quan trọng là hạn chế thời gian để các tế bào u sống sót tăng sinh trong quá trình điều trị.", "An important biological aim is to limit the time available for surviving tumour cells to repopulate during treatment."], ["Tuy nhiên, rút ngắn thời gian có thể làm phản ứng sớm của mô lành nặng hơn; hiệu quả và độc tính phụ thuộc loại mô, liều mỗi phân liều, tổng liều và lịch điều trị.", "However, shortening treatment time may worsen early reactions in normal tissues; efficacy and toxicity depend on tissue type, dose per fraction, total dose, and schedule."], ["Không thể kết luận mọi khối u đều có lợi như nhau.", "The same benefit cannot be assumed for every tumour type."], ["Sinh học bức xạ là ngành nghiên cứu cách bức xạ ion hóa tác động lên hệ sống, từ phân tử và DNA đến tế bào, mô và cơ quan.", "Radiobiology studies how ionizing radiation affects living systems, from molecules and DNA to cells, tissues, and organs."], ["Trong xạ trị, lĩnh vực này giúp giải thích vì sao khối u và mô lành đáp ứng khác nhau, vì sao chia liều có ý nghĩa, và cách cân nhắc liều mỗi phân liều cùng thời gian điều trị.", "In radiotherapy, it helps explain why tumours and normal tissues respond differently, why fractionation matters, and how dose per fraction and treatment time influence biological response."], ["Nó là nền tảng sinh học để hiểu các mô hình LQ, BED/EQD2 và các yếu tố ảnh hưởng đến đáp ứng xạ trị.", "It provides the biological foundation for understanding the LQ model, BED/EQD2, and factors that influence radiotherapy response."], ["Mô hình tuyến tính–bậc hai (LQ) mô tả đáp ứng sống sót của tế bào theo liều bức xạ:", "The linear–quadratic (LQ) model describes cell-survival response as a function of radiation dose:"], ["biểu diễn thành phần tuyến tính;", "represents the linear component;"], ["là thành phần bậc hai.", "is the quadratic component."], ["Tỷ số α/β liên quan đến mức nhạy của mô với thay đổi liều mỗi phân liều.", "The α/β ratio is related to how sensitive a tissue is to changes in dose per fraction."], ["Trong phân liều, mô hình này là cơ sở để so sánh BED và EQD2.", "In fractionation analysis, this model provides the basis for comparing BED and EQD2."], ["LQ thường được dùng trong vùng liều phân liều thông thường; cần thận trọng khi ngoại suy sang liều mỗi phân liều rất cao.", "The LQ model is commonly used in the conventional fraction-size range; caution is required when extrapolating to very high doses per fraction."], ["EQD2 là tổng liều tương đương nếu toàn bộ liệu trình được phát với 2 Gy mỗi phân liều, theo mô hình LQ.", "EQD2 is the equivalent total dose if the entire course were delivered in 2 Gy fractions, according to the LQ model."], ["EQD2 giúp đưa các lịch phân liều khác nhau về cùng một mốc 2 Gy/phân liều để so sánh, nhưng kết quả phụ thuộc giá trị α/β được chọn và giả định của mô hình.", "EQD2 allows different fractionation schedules to be compared on a common 2 Gy-per-fraction basis, but the result depends on the selected α/β value and model assumptions."], ["BED (liều hiệu dụng sinh học) là đại lượng dùng để so sánh tác dụng sinh học dự đoán của các lịch phân liều khác nhau theo mô hình LQ.", "BED (biologically effective dose) is a quantity used to compare the predicted biological effects of different fractionation schedules under the LQ model."], ["BED không phải liều vật lý được máy xạ trị phát ra.", "BED is not the physical dose delivered by the radiotherapy machine."], ["Khi cần quy đổi về lịch 2 Gy/phân liều, dùng EQD2.", "Use EQD2 when converting to a 2 Gy-per-fraction reference schedule."], ["Nếu xét tái sinh theo thời gian, cần hiệu chỉnh thêm yếu tố thời gian theo mô hình đang áp dụng.", "When time-dependent repopulation is considered, an additional time correction is required according to the model being used."], ["Tỷ số α/β (Gy) trong mô hình LQ phản ánh mức độ đáp ứng của mô đối với thay đổi liều mỗi phân liều.", "The α/β ratio (Gy) in the LQ model reflects a tissue’s response to changes in dose per fraction."], ["Mô có α/β thấp thường nhạy hơn với thay đổi kích thước phân liều; mô có α/β cao ít nhạy hơn tương đối.", "Tissues with a low α/β ratio are generally more sensitive to changes in fraction size; tissues with a high α/β ratio are relatively less sensitive."], ["Các giá trị minh họa thường gặp là khoảng 10 Gy cho một số mô/endpoint đáp ứng sớm và khoảng 3 Gy cho nhiều mô đáp ứng muộn, nhưng giá trị thực tế phụ thuộc mô và endpoint cụ thể; không nên áp dụng máy móc.", "Common illustrative values are around 10 Gy for some early-responding tissues/endpoints and around 3 Gy for many late-responding tissues. Actual values depend on the specific tissue and endpoint and should not be applied indiscriminately."], ["Repair: tế bào khắc phục một phần tổn thương do bức xạ giữa các phân liều; quá trình này có thể làm giảm tổn thương còn tồn lưu.", "Repair: cells repair some radiation-induced damage between fractions; this can reduce residual damage."], ["Repopulation: các tế bào còn khả năng phân chia tăng sinh, làm thay đổi số lượng tế bào trong thời gian điều trị.", "Repopulation: surviving cells that retain the ability to divide proliferate, changing the cell population during treatment."], ["Nói ngắn gọn: repair là phục hồi tổn thương; repopulation là tăng sinh tế bào.", "In short, repair means damage recovery, whereas repopulation means cell proliferation."], ["Cả hai đều có thể ảnh hưởng đến đáp ứng của mô khi chia liều, nhưng cơ chế và cách đưa vào mô hình tính toán không giống nhau.", "Both can affect tissue response to fractionated irradiation, but their mechanisms and their treatment in calculation models are different."], ["Mình là Radiobiology AI Assistant, trợ lý học thuật của website.", "I am the Radiobiology AI Assistant, the website’s academic assistant."], ["Mình hỗ trợ Sinh học bức xạ, Vật lý xạ trị, phân liều và các công cụ tính toán trên trang.", "I can help with radiobiology, radiation therapy physics, fractionation, and the calculation tools on this site."], ["Không có gì nhé! Bạn cứ hỏi tiếp nếu còn phần nào muốn làm rõ.", "You’re welcome! Feel free to ask if you would like anything clarified."], ["Tạm biệt bạn! Chúc bạn học tốt. Khi cần hỗ trợ về Sinh học bức xạ, cứ quay lại nhé.", "Goodbye! Best of luck with your studies. Come back whenever you need help with radiobiology."], ["Mình vẫn hoạt động bình thường và sẵn sàng hỗ trợ bạn. Hôm nay mình cùng học phần nào nhé?", "I am working normally and ready to help. What would you like to study today?"], ["Bạn chỉ cần nhập câu hỏi ở ô phía dưới rồi nhấn Gửi hoặc Enter.", "Type your question in the box below, then press Send or Enter."], ["Mình ưu tiên tra giáo trình và tính toán nội bộ trước; chỉ dùng Gemini khi câu hỏi cần phân tích nâng cao.", "I prioritize textbook retrieval and built-in calculations; Gemini is used only when a question requires advanced analysis."], ["Bạn có thể hỏi lý thuyết, công thức, chọn module hoặc gửi số liệu tính toán.", "You can ask about theory, formulas, module selection, or provide data for calculations."], ["Không nhập dữ liệu định danh hay hồ sơ bệnh nhân nhé!", "Please do not enter personally identifying information or patient records."], ["bướu, đáp ứng sớm", "tumour and early-responding tissue"], ["đáp ứng muộn", "late-responding"], ["với u vú", "for breast tumours"], ["$\\text{BED}_2$ thực tế (Gy)", "$\\text{BED}_2$ actual (Gy)"], ["(không trừ tái sinh vì $", "(no repopulation correction is subtracted because $"], ["và", "and"], ["với", "with"], ["là", "is"], ["của", "of"], ["hoặc", "or"], ["trên", "on"], ["dưới", "below"], ["từ", "from"], ["theo", "according to"], ["khi", "when"], ["cho", "for"], ["một", "a"], ["các", "the"], ["Website này có những chức năng tính toán nào?", "What calculations can this website perform?"], ["Cho tôi một ví dụ tiêu chuẩn để tính BED, trình bày lời giải từng bước.", "Give me a standard BED calculation example with a step-by-step solution."], ["Giải thích ngắn gọn phân liều gia tốc và vai trò của tái sinh.", "Briefly explain accelerated fractionation and the role of repopulation."], ["**Ví dụ minh họa LET bằng số:** giả sử một hạt mang điện truyền trung bình", "**Numerical LET illustration:** suppose a charged particle transfers an average of"],
["cho môi trường dọc theo quãng đường", "to the medium along a path length of"],
["LET trung bình trong ví dụ đơn giản này là:", "The average LET in this simple example is:"],
["Đây là số liệu giả định để minh họa phép chia năng lượng cho chiều dài đường đi, không đại diện cho một chùm tia lâm sàng cụ thể.", "These are assumed values to illustrate energy transferred per unit path length; they do not represent a specific clinical beam."],
["LET là đại lượng vật lý; không thể suy ra RBE chính xác chỉ từ một giá trị LET.", "LET is a physical quantity; an exact RBE cannot be inferred from a single LET value."],
["**Ví dụ minh họa các chữ R trong phân liều**", "**Illustration of the Rs in fractionation**"],
["Bốn chữ R kinh điển gồm:", "The four classical Rs are:"],
["(sửa chữa tổn thương giữa các phân liều)", "(repair of damage between fractions)"],
["(tái phân bố tế bào qua các pha chu kỳ)", "(redistribution of cells through cell-cycle phases)"],
["(tái sinh/tăng sinh tế bào sống sót)", "(repopulation/proliferation of surviving cells)"],
["(tái oxy hóa các tế bào u thiếu oxy).", "(reoxygenation of hypoxic tumour cells)."],
["Một số tài liệu bổ sung chữ R thứ năm là **Resistance** (tính kháng xạ nội tại; Hall & Giaccia dùng cách gọi này trong phần tổng kết).", "Some references add a fifth R: **Resistance** (intrinsic radioresistance; this is the term used by Hall & Giaccia in their summary)."],
["Các tài liệu khác có thể nhấn mạnh radiosensitivity như đặc tính đáp ứng của tế bào.", "Other references may emphasize radiosensitivity as a characteristic of cellular response."],
["Vì vậy, khi học cần theo đúng cách phân loại của giáo trình đang sử dụng, không coi radiosensitivity và resistance là hai quá trình độc lập giống bốn chữ R còn lại.", "Therefore, follow the classification used by the assigned textbook; do not treat radiosensitivity and resistance as two separate processes equivalent to the other four Rs."],
["**Ví dụ học thuật: tính hiệu quả sinh học tương đối (RBE)**", "**Worked example: calculating relative biological effectiveness (RBE)**"],
["Giả sử với cùng một endpoint, bức xạ tham chiếu cần", "Suppose that, for the same endpoint, the reference radiation requires"],
["còn loại bức xạ đang xét cần", "whereas the test radiation requires"],
["**Kết quả:** RBE bằng 2 trong ví dụ này: liều của bức xạ đang xét bằng một nửa liều tham chiếu để tạo cùng endpoint.", "**Result:** the RBE is 2 in this example: the test-radiation dose is half the reference dose for the same endpoint."],
["RBE phụ thuộc loại bức xạ, liều, mô và endpoint; không phải hằng số phổ quát.", "RBE depends on radiation quality, dose, tissue, and endpoint; it is not a universal constant."],
["Ví dụ minh họa LET bằng số:", "Numerical example of LET:"],
["Ví dụ minh họa các chữ R trong phân liều", "Illustration of the Rs in fractionation"],
["Bốn chữ R kinh điển trong phân liều là:", "The four classical Rs in fractionation are:"],
["Một số tài liệu bổ sung chữ R thứ năm là **Resistance** (tính kháng xạ nội tại). Hall & Giaccia nêu bốn chữ R kinh điển và ghi nhận Resistance là chữ R thứ năm được một số tác giả bổ sung.", "Some references add a fifth R: **Resistance** (intrinsic radioresistance). Hall & Giaccia list the four classical Rs and note that some authors add Resistance as a fifth R."],
["Vì vậy, khi học cần theo cách phân loại của giáo trình đang dùng; không nên đánh đồng radiosensitivity với một quá trình sinh học riêng biệt.", "Follow the classification used by the assigned textbook; radiosensitivity should not be treated as a separate biological process equivalent to the four classical Rs."],
["Ví dụ học thuật: tính BED và EQD2 cho phân liều đều", "Worked example: calculating BED and EQD2 for equal fractions"],
["Giả sử có ", "Assume there are "],
[" phân liều, mỗi phân liều ", " fractions, each of "],
["; chọn ", "; choose "],
[" làm giá trị minh họa.", " as an illustrative value."],
["Bước 1 – Tổng liều vật lý", "Step 1 – Total physical dose"],
["Bước 2 – Tính BED", "Step 2 – Calculate BED"],
["Bước 3 – Quy đổi EQD2", "Step 3 – Convert to EQD2"],
["Đây là ví dụ để luyện cách thay số; ", "This example is for practicing numerical substitution; "],
[" phải được chọn theo mô và endpoint được xét.", " must be selected for the tissue and endpoint being evaluated."],
["Ví dụ học thuật: quy đổi EQD2", "Worked example: converting to EQD2"],
["Bước 2 – BED:", "Step 2 – BED:"],
["Bước 3 – EQD2:", "Step 3 – EQD2:"],
["Ví dụ học thuật: dùng mô hình LQ để tính phần sống sót tế bào", "Worked example: using the LQ model to calculate cell survival fraction"],
["Giả sử trong một mô hình minh họa có ", "Assume an illustrative model has "],
[" và liều ", " and a dose of "],
["Bước 1 – Viết phương trình sống sót", "Step 1 – Write the survival equation"],
["Bước 2 – Thay số", "Step 2 – Substitute the values"],
["Ví dụ học thuật: ảnh hưởng của $\\\\alpha/\\\\beta$ đến BED", "Worked example: effect of the $\\\\alpha/\\\\beta$ ratio on BED"],
["Ví dụ học thuật: tính tỷ số tăng cường oxy (OER)", "Worked example: calculating the oxygen enhancement ratio (OER)"],
["Ví dụ học thuật: tính hiệu quả sinh học tương đối (RBE)", "Worked example: calculating relative biological effectiveness (RBE)"],
["Giả sử với cùng một endpoint, bức xạ tham chiếu cần ", "For the same endpoint, suppose the reference radiation requires "],
[" còn loại bức xạ đang xét cần ", " while the test radiation requires "],
["**Kết quả:** RBE bằng 2 trong ví dụ này:", "**Result:** the RBE is 2 in this example:"],
["Bạn có thể hỏi lý thuyết, công thức, chọn module hoặc gửi số liệu tính toán.", "You can ask about theory, formulas, module selection, or provide data for calculations."],
["Bạn chỉ cần nhập câu hỏi ở ô phía dưới rồi nhấn Gửi hoặc Enter.", "Type your question in the box below, then press Send or Enter."],
["Chào bạn! Mình là Radiobiology AI Assistant. Bạn muốn hỏi lý thuyết, xem ví dụ, hay cần hỗ trợ tính toán nội dung nào hôm nay?", "Hello! I am the Radiobiology AI Assistant. Would you like to ask about theory, see an example, or get help with a calculation today?"],
["Được nhé! Khi nào cần làm rõ thêm về Sinh học bức xạ hoặc phép tính, bạn cứ hỏi tiếp.", "Sure! Ask anytime if you would like more clarification about radiobiology or a calculation."],
["Mình vẫn hoạt động bình thường và sẵn sàng hỗ trợ bạn. Hôm nay mình cùng học phần nào nhé?", "I am working normally and ready to help. What would you like to study today?"],
["Bạn muốn hỏi gì?", "What would you like to ask?"]];
  // Complete labels used by dynamically-created shared-regimen cards and
  // common mixed-language classroom examples. Translation-only additions.
  pairs.push(
    ["Dùng chung bộ dữ liệu", "Shared dataset"],
    ["Bộ dữ liệu phác đồ hiện tại", "Current regimen dataset"],
    ["bộ dữ liệu", "dataset"],
    ["Dùng chung", "Shared"],
    ["phác đồ hiện tại", "current regimen"],
    ["mô duy trì BED", "BED-maintaining tissue"],
    ["phân liều", "fractions"],
    ["Đăng nhập tài khoản để tự động lưu và xem lại các phép tính trước đó.", "Sign in to automatically save and review previous calculations."],
    ["Đăng nhập ngay", "Sign in now"],
    ["Chưa có phép tính nào được lưu cho", "No calculations have been saved for"],
    ["Hãy thực hiện tính toán ở một trong 4 mục bên trái.", "Run a calculation in one of the four modules on the left."],
    ["Đăng nhập tài khoản để lưu lịch sử", "Sign in to save your calculation history"],
    ["Xuất bảng báo cáo", "Export Calculation Report"],
    ["Tải PDF", "Download PDF"],
    ["Xuất CSV", "Export CSV"],
    ["In báo cáo", "Print Report"],
    ["Nguồn tham khảo", "References"],
    ["Giáo trình", "Textbook"],
    ["Đang truy xuất giáo trình, đối chiếu kiến thức và phân tích câu hỏi...", "Reading the context and preparing an appropriate response..."],
    ["Không gửi được câu hỏi. Bạn thử lại nhé.", "Could not send the question. Please try again."],
    ["Mình chưa tạo được câu trả lời. Bạn thử diễn đạt theo cách khác nhé.", "I could not generate an answer. Please rephrase your question."],
    ["Máy chủ AI phản hồi quá chậm.", "The AI server is taking too long to respond."],
    ["Không kết nối được máy chủ trợ lý. Hãy kiểm tra cửa sổ CMD và kết nối Internet.", "Could not connect to the assistant server. Check the CMD window and your Internet connection."],
    ["Gemini đã được kết nối.", "Gemini is connected."],
    ["Chưa kết nối Gemini.", "Gemini is not connected."],
    ["Bạn chưa dán Gemini API key.", "You have not pasted a Gemini API key."],
    ["Đang lưu khóa...", "Saving key..."],
    ["Nạp lại ví dụ lớp (30×1.8 Gy, sai 5F×2 Gy)", "Reload classroom example (30 × 1.8 Gy, first 5 fractions incorrectly delivered at 2 Gy)"],
    ["mô đáp ứng muộn", "late-responding tissue"],
    ["thực tế", "actual"],
    ["lý thuyết", "theoretical"],
    ["cần thiết", "required"],
    ["giảm xuống", "decreases"],
    ["tái sinh", "repopulation"],
    ["phác đồ", "regimen"],
    ["mô hình", "model"],
    ["tính toán", "calculation"],
    ["kết quả", "result"],
    ["giá trị", "value"],
    ["đơn vị", "unit"],
    ["biểu đồ", "chart"],
    ["so sánh", "comparison"],
    ["thời gian", "time"],
    ["hệ số", "factor"],
    ["tỷ số", "ratio"],
    ["nhóm mô", "tissue group"],
    ["tuyến tính", "linear"],
    ["bậc hai", "quadratic"],
    ["nạp lại", "reload"],
    ["ví dụ", "example"],
    ["dữ liệu", "data"] ,
    ["Ví dụ lớp:", "Classroom example:"],
    ["trong 6 tuần", "over 6 weeks"],
    ["mô liên kết", "connective tissue"],
    ["Tổng liều đối chiếu", "Reference Total Dose"],
    ["Tỷ số α/β của mô duy trì BED", "α/β Ratio for BED-maintaining Tissue"],
    ["Liều/phân liều", "Dose per fraction"],
    ["phân liều còn lại", "remaining fractions"],
    ["làm tròn số nguyên", "rounded to an integer"],
    ["làm tròn lên", "rounded up"],
    ["làm tròn xuống", "rounded down"],
    ["làm tròn", "rounding"],
    ["đầu xạ sai", "first incorrectly delivered"],
    ["xạ sai", "incorrectly delivered"],
    ["chênh lệch", "difference"],
    ["còn lại", "remaining"],
    ["tùy chọn", "optional"],
    ["trong", "in"],
    ["sang", "to"],
    ["Chuyển", "Convert"],
    ["vú", "breast"],
    ["nhưng", "but"],
    ["nhỏ", "low"],
    ["đầu", "first"],
    ["ngày", "days"],
    ["Dữ liệu gửi lên Gemini có thể được Google dùng để cải thiện sản phẩm.", "Data sent to Gemini may be used by Google to improve its products."],
    ["Free Tier có hạn mức", "The Free tier has usage limits"],
    ["Không nhập thông tin bệnh nhân hoặc dữ liệu định danh.", "Do not enter patient information or personally identifying data."],
    ["phải là số nguyên nên", "must be an integer, so"],
    ["và số phân liều", "and the number of fractions"],
    ["và", "and"], ["với", "with"], ["là", "is"], ["của", "of"],
    ["hoặc", "or"], ["trên", "on"], ["dưới", "below"], ["từ", "from"],
    ["theo", "according to"], ["khi", "when"], ["cho", "for"], ["một", "a"],
    ["các", "the"]
  );
  pairs.push(
    ["Đang truy xuất giáo trình, đối chiếu kiến thức và phân tích câu hỏi...", "Retrieving textbook passages, cross-checking concepts, and analyzing your question..."],
    ["Gemini đã được kết nối. Câu hỏi chuyên môn sẽ được đối chiếu với giáo trình rồi Gemini phân tích; phép tính được kiểm chứng bằng Python.", "Gemini is connected. Subject-matter questions are grounded in the textbooks and analyzed by Gemini; calculations are verified with Python."],
    ["Khi kết nối API key, các câu hỏi chuyên môn sẽ dùng giáo trình làm nguồn chính và Gemini để tổng hợp, phân tích. Phép tính được kiểm chứng bằng Python.", "With an API key connected, subject-matter questions use the textbooks as the primary source and Gemini for synthesis and analysis. Calculations are verified with Python."],
    ["Mình dùng giáo trình làm nền tảng, Gemini để phân tích/tổng hợp theo câu hỏi và Python để kiểm tra phép tính.", "I use the textbooks as the knowledge foundation, Gemini to analyze and synthesize each question, and Python to verify calculations."]
  );
  pairs.push(
    ["ĐIỀU HƯỚNG", "NAVIGATION"],
    ["Tổng quan & Lý thuyết", "Overview & Theory"],
    ["BED (Không tái sinh)", "BED (Without Repopulation)"],
    ["BED (Có tái sinh)", "BED (With Repopulation)"],
    ["Chuyển đổi phác đồ", "Regimen Conversion"],
    ["Sửa sai phân liều", "Fractionation Error Correction"],
    ["Công thức & Tham số", "Formulas & Parameters"],
    ["Hệ thống tính toán Liều hiệu dụng sinh học, Chuyển đổi phác đồ và Sửa sai phân liều trong xạ trị", "A system for calculating biologically effective dose, converting treatment regimens, and correcting fractionation errors in radiotherapy"],
    ["* Công cụ phục vụ cho mục đích học tập, không được dùng để kê đơn hay quyết định điều trị lâm sàng.", "* This tool is for educational purposes only and must not be used for prescribing or clinical treatment decisions."],
    ["RADIOBIOLOGY · LINEAR-QUADRATIC MODEL & BED", "RADIOBIOLOGY · LINEAR-QUADRATIC MODEL & BED"],
    ["Công cụ mô phỏng học thuật môn Sinh học Bức xạ — Khoa Vật lý – Vật lý Kỹ thuật (Chuyên ngành Vật lý Y khoa)", "Academic simulation tool for Radiation Biology — Faculty of Physics and Engineering Physics (Medical Physics major)"],
    ["Nhóm thực hiện: Nhóm 8", "Project team: Group 8"],
    ["Tài khoản lưu lịch sử", "Account for saving history"],
    ["Tạo tài khoản", "Create account"],
    ["Tên đăng nhập (tối thiểu 4 ký tự)", "Username (at least 4 characters)"],
    ["Tên hiển thị", "Display name"],
    ["Mật khẩu (tối thiểu 4 ký tự)", "Password (at least 4 characters)"],
    ["Đăng xuất", "Sign out"],
    ["Khôi phục tài khoản & lịch sử từ tệp sao lưu (.json)", "Restore account & history from backup (.json)"],
    ["Sao lưu (.json)", "Back up (.json)"],
    ["Khôi phục (.json)", "Restore (.json)"],
    ["Xóa tất cả", "Clear all"]
  );
  const exact = new Map(pairs);
  const standaloneOnly = new Set(['và','với','là','của','hoặc','trên','dưới','từ','theo','khi','cho','một','các','trong','sang','Chuyển','vú','nhưng','nhỏ','đầu','ngày','tái sinh','phác đồ','mô hình','tính toán','kết quả','giá trị','đơn vị','biểu đồ','so sánh','thời gian','hệ số','tỷ số','nhóm mô','tuyến tính','bậc hai','nạp lại','ví dụ','dữ liệu']);
  const sorted = pairs.slice().sort((a,b)=>b[0].length-a[0].length);
  // Escape dictionary phrases without relying on a fragile nested character class.
  function escapeRegExp(value){
    const slash = String.fromCharCode(92);
    const special = '.^$*+?()[]{}|' + slash;
    let out = '';
    for(const ch of String(value)) out += special.includes(ch) ? slash + ch : ch;
    return out;
  }
  const textOriginal = new WeakMap();
  const internalTextWrite = new WeakMap();
  const attrOriginal = new WeakMap();
  const skipTags = new Set(['SCRIPT','STYLE','NOSCRIPT','CODE','PRE','TEXTAREA','SVG','MJX-CONTAINER']);
  function setTextNodeLanguage(node, lang){
    if(!textOriginal.has(node)) textOriginal.set(node, node.nodeValue || '');
    const original = textOriginal.get(node);
    const desired = lang === 'en' ? translateValue(original) : original;
    if(node.nodeValue !== desired){
      internalTextWrite.set(node, desired);
      node.nodeValue = desired;
    }
  }
  // Translate prose while preserving TeX syntax, operators, variables and values.
  function isEscapedAt(value, index){
    let slashes = 0;
    for(let k=index-1; k>=0 && value[k]==='\\\\'; k--) slashes++;
    return (slashes % 2) === 1;
  }
  function findUnescaped(value, token, from){
    let at = value.indexOf(token, from);
    while(at !== -1){
      if(!isEscapedAt(value, at)) return at;
      at = value.indexOf(token, at + token.length);
    }
    return -1;
  }
  function findMathSpan(value, start){
    if(isEscapedAt(value, start)) return -1;
    let open = '', close = '', env = '';
    if(value.startsWith('$$', start)){ open='$$'; close='$$'; }
    else if(value.startsWith('\\\\(', start)){ open='\\\\('; close='\\\\)'; }
    else if(value.startsWith('\\\\[', start)){ open='\\\\['; close='\\\\]'; }
    else if(value[start] === '$'){
      if(value[start + 1] === '$') return -1;
      open='$'; close='$';
    } else if(value.startsWith('\\\\begin{', start)){
      const m = value.slice(start).match(/^\\\\begin\\{([A-Za-z]+\\*?)\\}/);
      if(!m) return -1;
      env = m[1]; open = m[0]; close = '\\\\end{' + env + '}';
    } else return -1;

    const closeAt = findUnescaped(value, close, start + open.length);
    return closeAt < 0 ? -1 : closeAt + close.length;
  }
  function translatePlainText(value){
    if(!value) return value;
    if(exact.has(value)) return exact.get(value);
    const trimmed = value.trim();
    if(standaloneOnly.has(trimmed) && exact.has(trimmed)) return value.replace(trimmed, exact.get(trimmed));
    let out = value;
    for(const [vi,en] of sorted){
      if(!vi || standaloneOnly.has(vi)) continue;
      const escaped = escapeRegExp(vi);
      out = out.replace(new RegExp(escaped, 'gi'), en);
    }
    // Translate short function words only as complete Unicode words; this
    // fixes mixed captions such as "... (tumour tissue) và 3 Gy" safely.
    for(const vi of standaloneOnly){
      if(!exact.has(vi)) continue;
      const escaped = escapeRegExp(vi);
      const re = new RegExp('(^|[^\\\\p{L}\\\\p{N}_])(' + escaped + ')(?=$|[^\\\\p{L}\\\\p{N}_])', 'giu');
      out = out.replace(re, (_m, lead) => lead + exact.get(vi));
    }
    return out;
  }
  // Translate only human-readable text inside TeX \\text{...} arguments.
  // TeX commands, variables, numeric values, units, delimiters and operators
  // are left unchanged.
  function translateTexText(value){
    if(!value || !value.includes('\\\\text')) return value;
    const marker = /\\\\text\\s*\\{/g;
    let out = '', cursor = 0, match;
    while((match = marker.exec(value))){
      const openBrace = marker.lastIndex - 1;
      let depth = 1, j = openBrace + 1;
      for(; j < value.length; j++){
        if((value[j] === '{' || value[j] === '}') && !isEscapedAt(value,j)){
          if(value[j] === '{') depth++;
          else if(--depth === 0) break;
        }
      }
      if(depth !== 0) continue;
      out += value.slice(cursor, openBrace + 1);
      out += translatePlainText(value.slice(openBrace + 1, j));
      out += '}';
      cursor = j + 1;
      marker.lastIndex = cursor;
    }
    return out ? out + value.slice(cursor) : value;
  }
  const mathSourceOriginal = new WeakMap();
  function isMathSourceElement(el){
    return !!(el && el.nodeType === 1 && ((el.classList && el.classList.contains('math-preserve')) || (el.hasAttribute && el.hasAttribute('data-math-preserve'))));
  }
  function translateMathSourceElement(el, lang){
    if(!el) return;
    let original = mathSourceOriginal.get(el);
    if(original === undefined){
      original = el.getAttribute('data-math-source');
      if(original === null) original = el.textContent || '';
      mathSourceOriginal.set(el, original);
      el.setAttribute('data-math-source', original);
    }
    const next = lang === 'en' ? translateTexText(original) : original;
    if(el.textContent !== next) el.textContent = next;
  }
  function translateValue(value){
    if(!value) return value;
    let out = '', plainStart = 0, i = 0;
    while(i < value.length){
      const end = findMathSpan(value, i);
      if(end > i){
        out += translatePlainText(value.slice(plainStart, i));
        out += translateTexText(value.slice(i, end));
        i = end;
        plainStart = end;
      } else {
        i++;
      }
    }
    out += translatePlainText(value.slice(plainStart));
    return out;
  }
  function rememberAttr(el, name){
    let saved = attrOriginal.get(el); if(!saved){saved={};attrOriginal.set(el,saved);} 
    if(!(name in saved)) saved[name] = el.getAttribute(name);
  }
  function isMathJaxContent(node){
    const el = node && (node.nodeType === 1 ? node : node.parentElement);
    return !!(el && el.closest('mjx-container, .MathJax, script[type^="math/tex"]'));
  }
  function translateElement(el, lang){
    if(!el || el.nodeType!==1) return;
    if(skipTags.has(el.tagName) || isMathJaxContent(el)) return;
    const mathSource = isMathSourceElement(el) ? el : (el.closest && el.closest('.math-preserve, [data-math-preserve="true"]'));
    if(mathSource){ translateMathSourceElement(mathSource,lang); return; }
    if(el.classList && el.classList.contains('assistant-message') && el.classList.contains('user')) return;
    const attrNames=['placeholder','title','aria-label','alt','data-label'];
    for(const name of attrNames){
      if(el.hasAttribute(name)){
        rememberAttr(el,name); const original=attrOriginal.get(el)[name];
        if(lang==='en') el.setAttribute(name,translateValue(original));
        else el.setAttribute(name,original);
      }
    }
    if(el.tagName==='CANVAS' || el.tagName==='MJX-CONTAINER' || el.tagName==='INPUT' || el.tagName==='TEXTAREA') return;
    for(const child of Array.from(el.childNodes)){
      if(child.nodeType===3){
        setTextNodeLanguage(child, lang);
      } else if(child.nodeType===1){
        translateElement(child,lang);
      }
    }
  }
  const chartOriginal = new WeakMap();
  function translateCharts(lang){
    if(!window.Chart || !Chart.instances) return;
    Object.values(Chart.instances).forEach(ch=>{
      try{
        let original = chartOriginal.get(ch);
        if(!original){
          original = {
            labels: (ch.data.labels || []).map(v => v),
            datasets: (ch.data.datasets || []).map(ds => ds.label),
            axes: {},
            title: ch.options && ch.options.plugins && ch.options.plugins.title ? ch.options.plugins.title.text : undefined
          };
          const scales = ch.options && ch.options.scales || {};
          Object.entries(scales).forEach(([key,axis]) => { if(axis.title) original.axes[key] = axis.title.text; });
          chartOriginal.set(ch, original);
        }
        ch.data.labels = original.labels.map(v => typeof v==='string' && lang==='en' ? translateValue(v) : v);
        (ch.data.datasets || []).forEach((ds,i)=>{ const v=original.datasets[i]; if(typeof v==='string') ds.label=lang==='en'?translateValue(v):v; });
        const scales = ch.options && ch.options.scales || {};
        Object.entries(scales).forEach(([key,axis])=>{ if(axis.title && Object.prototype.hasOwnProperty.call(original.axes,key)) axis.title.text=lang==='en'?translateValue(original.axes[key]):original.axes[key]; });
        if(ch.options.plugins && ch.options.plugins.title && original.title!==undefined) ch.options.plugins.title.text=lang==='en'?translateValue(original.title):original.title;
        ch.update('none');
      }catch(_e){}
    });
  }
  function setLanguage(lang){
    lang = lang==='en'?'en':'vi';
    localStorage.setItem('siteLanguage',lang);
    document.documentElement.lang = lang;
    document.querySelectorAll('[data-site-language]').forEach(btn=>{
      const active = btn.getAttribute('data-site-language')===lang;
      btn.classList.toggle('active',active); btn.setAttribute('aria-pressed',String(active));
    });
    const mathSources = Array.from(document.querySelectorAll('.math-preserve, [data-math-preserve="true"]'));
    if(window.MathJax && typeof window.MathJax.typesetClear === 'function' && mathSources.length){
      try { window.MathJax.typesetClear(mathSources); } catch(_e) {}
    }
    translateElement(document.body,lang);
    document.title = lang==='en' ? 'Accelerated Fractionation — LQ & BED Calculator' : 'Accelerated Fractionation — LQ & BED Calculator';
    if(window.MathJax && typeof window.MathJax.typesetPromise === 'function' && mathSources.length){
      window.MathJax.typesetPromise(mathSources).catch(()=>{});
    }
    window.setTimeout(()=>translateCharts(lang),120);
    window.setTimeout(()=>translateCharts(lang),600);
  }
  document.querySelectorAll('[data-site-language]').forEach(btn=>btn.addEventListener('click',()=>setLanguage(btn.getAttribute('data-site-language'))));
  const observer = new MutationObserver(records=>{
    const lang = localStorage.getItem('siteLanguage') || 'vi';
    for(const rec of records){
      if(rec.type === 'childList'){
        rec.addedNodes.forEach(node=>{
          if(isMathJaxContent(node)) return;
          if(node.nodeType === 1) translateElement(node, lang);
          else if(node.nodeType === 3){
            const parent = node.parentElement;
            if((parent && parent.closest('.assistant-message.user')) || isMathJaxContent(node)) return;
            const mathSource = parent && parent.closest('.math-preserve, [data-math-preserve="true"]');
            if(mathSource){ translateMathSourceElement(mathSource, lang); return; }
            if(!textOriginal.has(node)) textOriginal.set(node, node.nodeValue || '');
            else if(lang === 'en') setTextNodeLanguage(node, 'en');
          }
        });
      } else if(rec.type === 'characterData'){
        const node = rec.target;
        const expected = internalTextWrite.get(node);
        if(expected !== undefined && node.nodeValue === expected){
          internalTextWrite.delete(node);
          continue;
        }
        const parent = node.parentElement;
        if((parent && parent.closest('.assistant-message.user')) || isMathJaxContent(node)) continue;
        const mathSource = parent && parent.closest('.math-preserve, [data-math-preserve="true"]');
        if(mathSource){ translateMathSourceElement(mathSource, lang); continue; }
        // A character-data change not produced by this switcher is genuinely new
        // page text; capture it as the new source before translating it.
        textOriginal.set(node, node.nodeValue || '');
        if(lang === 'en') setTextNodeLanguage(node, 'en');
      }
    }
  });
  observer.observe(document.body,{childList:true,subtree:true,characterData:true});
  setLanguage(localStorage.getItem('siteLanguage')||'vi');
  window.setSiteLanguage=setLanguage;

  // MathJax runs its normal deferred startup typeset after this script.
  // Static HTML math has already been normalized to explicit MathJax delimiters.
})();
</script>
</body>
</html>
"""


def _repop_math_line(label, bed0, k_val, total_time, tk_val, bed_corr):
    """Tạo chuỗi công thức thay số MathJax đẹp (phân số, dấu nhân, không dùng max(0,...))."""
    if total_time > tk_val and k_val > 0:
        return (
            f"<li><strong>{label}:</strong><br>"
            f"<span class=\"math-pill\">"
            f"$\\text{{BED}} = \\text{{BED}}_0 - K \\times (T - T_k) "
            f"= {bed0:.4f} - {k_val:g} \\times ({total_time:g} - {tk_val:g}) "
            f"= {bed_corr:.4f}\\text{{ Gy}}$"
            f"</span></li>"
        )
    reason = "K = 0" if k_val == 0 else f"T = {total_time:g} \\le T_k = {tk_val:g}"
    return (
        f"<li><strong>{label}:</strong><br>"
        f"<span class=\"math-pill\">"
        f"$\\text{{BED}} = \\text{{BED}}_0 = {bed_corr:.4f}\\text{{ Gy}}$ "
        f"<span style=\"font-size:12.5px;color:var(--muted);\">(không trừ tái sinh vì ${reason}$)</span>"
        f"</span></li>"
    )


@app.route("/")
@app.route("/home")
def home():
    content = """
    <div class="card-header">
      <h2>Tổng quan đề tài</h2>
      <p class="subtitle">Mô hình hóa tác dụng sinh học của phân liều xạ trị dựa trên phương trình Tuyến tính – Bậc hai (LQ)</p>
    </div>

    <p>
      Trong xạ trị, cùng một tổng liều vật lý $D = n \\times d$ nhưng thay đổi số phân liều <span class="nobr">$n$,</span> liều mỗi phân liều $d$ và tổng thời gian điều trị $T$
      sẽ tạo ra đáp ứng sinh học khác nhau trên <strong>mô bướu</strong> và <strong>mô lành</strong>. Website triển khai 4 phần tính toán thống nhất, phát triển từ giáo trình do <strong>GVHD TS. Nguyễn Thị Cẩm Thu</strong> cung cấp.
      Đặc biệt, trong chiến lược <strong>xạ trị phân liều gia tốc (Accelerated Fractionation)</strong> cho ung thư đầu – cổ, việc rút ngắn tổng thời gian điều trị $T$ giúp triệt tiêu hiện tượng tái tăng sinh tế bào bướu sau mốc $T_k$, từ đó nâng cao tỷ lệ kiểm soát tại chỗ.
    </p>

    <div class="grid-2" style="margin-top:18px;">
      <div class="sub-panel">
        <h4>BED không tính đến tái sinh</h4>
        <p style="margin:0;font-size:13.5px;">Tính đồng thời $\\text{BED}$ cho mô bướu, mô lành đáp ứng sớm và mô lành đáp ứng muộn:</p>
        <div class="mini-eq">$\\text{BED} = n \\times d\\left(1 + \\dfrac{d}{\\alpha/\\beta}\\right)$</div>
      </div>
      <div class="sub-panel">
        <h4>BED có tính đến tái sinh</h4>
        <p style="margin:0;font-size:13.5px;">Hiệu chỉnh theo tổng thời gian xạ <span class="nobr">$T$,</span> thời gian trì hoãn $T_k$, hệ số tái sinh $K$ (khi <span class="nobr">$T &gt; T_k$),</span> hỗ trợ pha tăng cường (Boost) và quy đổi $\\text{EQD}_2$:</p>
        <div class="mini-eq" style="flex-direction:column;gap:6px;"><span>$\\text{BED} = \\text{BED}_0 - K \\times (T - T_k)$</span><span style="font-size:12px;">$\\text{BED}_0 = n_1 \\times d_1\\left(1 + \\dfrac{d_1}{\\alpha/\\beta}\\right) + n_2 \\times d_2\\left(1 + \\dfrac{d_2}{\\alpha/\\beta}\\right)$</span></div>
        <div class="mini-eq" style="margin-top:8px;">$\\text{EQD}_2 = \\dfrac{\\text{BED}}{1 + \\frac{2}{\\alpha/\\beta}}$</div>
      </div>
      <div class="sub-panel">
        <h4>Chuyển đổi phác đồ điều trị</h4>
        <p style="margin:0;font-size:13.5px;">Chuyển đổi giữa các mức phân liều theo nguyên tắc đẳng hiệu quả, kèm số phân liều lý thuyết và làm tròn nguyên:</p>
        <div class="mini-eq">$\\text{BED}_1 = \\text{BED}_2$</div>
      </div>
      <div class="sub-panel">
        <h4>Sửa sai phân liều</h4>
        <p style="margin:0;font-size:13.5px;">Xác định tổng liều còn lại <span class="nobr">$D_c = D_p - D_e$,</span> liều hiệu chỉnh $d_c$ và số phân liều hiệu chỉnh <span class="nobr">$n_c$:</span></p>
        <div class="mini-eq">$d_c = \\dfrac{D_p \\times d_p - D_e \\times d_e}{D_p - D_e} \\quad ; \\quad n_c = \\dfrac{D_c}{d_c}$</div>
      </div>
    </div>

    <div class="formula-box">
      <h4>Nền tảng sinh học & toán học cốt lõi</h4>
      <ul>
        <li>
          <strong>5 chữ R trong sinh học xạ trị:</strong>
          <ul class="r5-list">
            <li><em>Repair</em><span class="r5-vi-gloss"> (Sửa chữa)</span></li>
            <li><em>Reoxygenation</em><span class="r5-vi-gloss"> (Tái tạo lại oxy)</span></li>
            <li><em>Redistribution</em><span class="r5-vi-gloss"> (Tái phân bố)</span></li>
            <li><strong><em>Repopulation</em><span class="r5-vi-gloss"> (Tái dân số tế bào)</span></strong></li>
            <li><em>Radiosensitivity</em><span class="r5-vi-gloss"> (Sự nhạy xạ)</span></li>
          </ul>
          <p style="margin:8px 0 0 0;font-size:13.3px;color:var(--muted);">Đây là cơ sở sinh học trực tiếp của <strong>xạ trị tăng tốc (Accelerated Fractionation)</strong> nhằm ngăn chặn sự tăng sinh bù trừ của tế bào bướu khi kéo dài thời gian điều trị.</p>
        </li>
        <li><strong>Tỷ lệ sống sót tế bào (LQ):</strong> <span class="nobr">$S(D) = e^{-(\\alpha D + \\beta D^{2})}$;</span> với $n$ phân liều bằng nhau: <span class="nobr">$S_n = e^{-n(\\alpha d + \\beta d^{2})}$.</span></li>
        <li><strong>Liều hiệu dụng sinh học:</strong> <span class="nobr">$\\text{BED} = -\\dfrac{\\ln S}{\\alpha} = n \\times d\\left(1 + \\dfrac{d}{\\alpha/\\beta}\\right)$.</span></li>
      </ul>
    </div>
    """
    return render_template_string(BASE_HTML, content=_normalize_math_html(content), active_page="home")


@app.route("/references")
def references():
    content = r"""
    <div class="card-header">
      <h2>Công thức, Tham số & Tài liệu</h2>
      <p class="subtitle">Chuẩn hóa ký hiệu theo bài giảng trên lớp, Hall & Giaccia và Basic Clinical Radiobiology</p>
    </div>

    <table>
      <tr>
        <th>Nội dung / Đại lượng</th>
        <th>Phương trình toán học</th>
        <th>Ký hiệu & Đơn vị</th>
      </tr>
      <tr>
        <td>BED (Không tái sinh)</td>
        <td>$\text{BED} = n \times d\left(1 + \dfrac{d}{\alpha/\beta}\right)$</td>
        <td>$n$: số phân liều<br>$d$: liều/phân liều (Gy)<br>$\alpha/\beta$ (Gy)</td>
      </tr>
      <tr>
        <td>Liều tương đương 2 Gy ($\text{EQD}_2$) &amp; Tỷ số điều trị</td>
        <td>$\text{EQD}_2 = \dfrac{\text{BED}}{1 + \frac{2}{\alpha/\beta}} \quad ; \quad \text{Tỷ số điều trị} = \dfrac{\text{BED}_{\text{bướu}}}{\text{BED}_{\text{mô lành muộn}}}$</td>
        <td>$R_{\text{chuẩn}}$ tại $d = 2{,}0\text{ Gy}$<br>(so sánh lợi thế bảo vệ mô lành muộn)</td>
      </tr>
      <tr>
        <td>BED (Có tái sinh)</td>
        <td>$\text{BED} = \text{BED}_0 - K \times (T - T_k)$ &nbsp;(khi $T &gt; T_k$)</td>
        <td>$T$: thời gian xạ<br>$T_k$: thời gian trì hoãn (ngày)<br>$K$ (Gy/ngày)</td>
      </tr>
      <tr>
        <td>Hao hụt liều do tái sinh ($\text{BED}_{\text{lost}}$)</td>
        <td>$\text{BED}_{\text{lost}} = K \times \max(0, T - T_k)$</td>
        <td>$\text{BED}_{\text{lost}} = 0$ khi $T \le T_k$<br>(bảo toàn $100\%$ $\text{BED}_0$)</td>
      </tr>
      <tr>
        <td>Chuyển đổi phác đồ</td>
        <td>$n_1 \times d_1\left(1 + \dfrac{d_1}{\alpha/\beta}\right) = n_2 \times d_2\left(1 + \dfrac{d_2}{\alpha/\beta}\right)$</td>
        <td>$n_2$ làm tròn số nguyên và kiểm tra lại $\text{BED}_2$</td>
      </tr>
      <tr>
        <td>Sửa sai phân liều</td>
        <td>$D_c = D_p - D_e \quad ; \quad d_c = \dfrac{D_p \times d_p - D_e \times d_e}{D_p - D_e} \quad ; \quad n_c = \dfrac{D_c}{d_c}$</td>
        <td>$p$: kế hoạch<br>$e$: xạ sai<br>$c$: hiệu chỉnh</td>
      </tr>
    </table>

    <h4 style="margin-top:20px;margin-bottom:8px;color:#0f294a;">Bảng tham số minh họa (Ung thư đầu – cổ)</h4>
    <table>
      <tr>
        <th>Đối tượng mô / Endpoint</th>
        <th>Giá trị $\alpha/\beta$ minh họa</th>
        <th>Đặc điểm sinh học cần lưu ý</th>
      </tr>
      <tr>
        <td>Mô bướu</td>
        <td>$10\text{ Gy}$ (hoặc $4\text{–}4{,}5\text{ Gy}$ với u vú)</td>
        <td>Có thể xuất hiện tái sinh nhanh sau thời gian trì hoãn $T_k \approx 21\text{–}28\text{ ngày}$<br>Hằng số tái sinh chuẩn: $K \approx 0{,}90\text{ Gy/ngày}$</td>
      </tr>
      <tr>
        <td>Mô lành đáp ứng sớm</td>
        <td>$10\text{ Gy}$ (niêm mạc, da)</td>
        <td>Có khả năng tái sinh trong liệu trình<br>Không mặc định $K = 0$ cho mọi mô lành</td>
      </tr>
      <tr>
        <td>Mô lành đáp ứng muộn</td>
        <td>$3\text{ Gy}$ (xương, mô liên kết); $2\text{ Gy}$ (tủy sống)</td>
        <td>Nhạy mạnh với liều mỗi phân liều $d$<br>Không so sánh trực tiếp BED khác $\alpha/\beta$</td>
      </tr>
    </table>

    <h4 style="margin-top:20px;margin-bottom:8px;color:#0f294a;">Bảng tham số các phác đồ tăng tốc chuẩn</h4>
    <table>
      <tr>
        <th>Phác đồ</th>
        <th>Chiến lược phân liều</th>
        <th>$n$ (phân liều)</th>
        <th>$d$ (Gy)</th>
        <th>Tổng liều $D$ (Gy)</th>
        <th>Thời gian $T$ (ngày)</th>
      </tr>
      <tr>
        <td><strong>RTOG SFX</strong></td>
        <td>Phân liều chuẩn (Nhóm đối chứng)</td>
        <td>35</td>
        <td>2.0</td>
        <td>70.0</td>
        <td>47</td>
      </tr>
      <tr>
        <td><strong>RTOG HFX</strong></td>
        <td>Tăng phân liều (Hyperfractionation)</td>
        <td>68</td>
        <td>1.2</td>
        <td>81.6</td>
        <td>47</td>
      </tr>
      <tr>
        <td><strong>DAHANCA 6&amp;7</strong></td>
        <td>Tăng tốc 6 buổi/tuần</td>
        <td>33</td>
        <td>2.0</td>
        <td>66.0</td>
        <td>39</td>
      </tr>
      <tr>
        <td><strong>CHART 54Gy</strong></td>
        <td>Tăng tốc liên tục (Continuous Accelerated)</td>
        <td>36</td>
        <td>1.5</td>
        <td>54.0</td>
        <td>12</td>
      </tr>
    </table>

    <div class="formula-box">
      <h4>Tài liệu tiêu biểu</h4>
      <ul>
        <li><strong>Thử nghiệm RTOG 9003</strong> (Phác đồ chuẩn SFX 70 Gy/35F, HFX 81.6 Gy/68F, và AFX-C 72 Gy/42F): Fu KK, Pajak TF, Trotti A, et al. — <em>A Radiation Therapy Oncology Group (RTOG) phase III randomized study to compare hyperfractionation and two variants of accelerated fractionation to standard fractionation radiotherapy for head and neck squamous cell carcinomas: first report of RTOG 9003</em> (Int J Radiat Oncol Biol Phys, 2000; 48(1): 7–16).</li>
        <li><strong>Thử nghiệm DAHANCA 6&amp;7</strong> (Phác đồ tăng tốc 6 buổi/tuần 66–68 Gy/33–34F): Overgaard J, Hansen HS, Specht L, et al. — <em>Five compared with six fractions per week of conventional radiotherapy of squamous-cell carcinoma of head and neck: DAHANCA 6 and 7 randomised controlled trial</em> (The Lancet, 2003; 362(9388): 933–940).</li>
        <li><strong>Thử nghiệm CHART</strong> (Phác đồ tăng tốc liên tục 54 Gy/36F trong 12 ngày): Dische S, Saunders M, Barrett A, et al. — <em>A randomised multicentre trial of CHART versus conventional radiotherapy in head and neck cancer</em> (Radiother Oncol, 1997; 44(2): 123–136).</li>
        <li><strong>Hướng dẫn xử lý gián đoạn điều trị &amp; tham số $\alpha/\beta, T_k, K$</strong>: The Royal College of Radiologists (RCR) — <em>The timely delivery of radical radiotherapy: guidelines for the management of unscheduled treatment interruptions</em> (4th edition, 2019).</li>
        <li><strong>Tài liệu gốc bài giảng trên lớp</strong>: Slide bài giảng &amp; ghi chép môn Sinh học Bức xạ — GV Nguyễn Thị Cẩm Thu (Chương 6: Mô hình tuyến tính bậc hai và Chương 7: Thời gian, liều, phân liều trong xạ trị).</li>
        <li>Hall EJ, Giaccia AJ — <em>Radiobiology for the Radiologist</em> (Chương 3 &amp; Chương 23).</li>
        <li>Joiner MC, van der Kogel AJ — <em>Basic Clinical Radiobiology</em> (Chương 9–12 &amp; Chương 16).</li>
      </ul>
    </div>
    """
    return render_template_string(BASE_HTML, content=_normalize_math_html(content), active_page="ref")


@app.route("/module1", methods=["GET", "POST"])
def module1():
    n, d = 30, 2.0
    ab_tumor, ab_early, ab_late = 10.0, 10.0, 3.0
    d_total_in = 60.0
    res = None
    error_msg = None

    if request.method == "POST":
        try:
            raw_n = request.form.get("n", "").strip()
            if not raw_n or float(raw_n) <= 0 or not float(raw_n).is_integer():
                raise ValueError("Số phân liều (n) phải là số nguyên dương.")
            n = int(float(raw_n))
            d = float(request.form["d"])
            ab_tumor = float(request.form["ab_tumor"])
            ab_early = float(request.form["ab_early"])
            ab_late = float(request.form["ab_late"])
            raw_d_total = request.form.get("d_total", "").strip()
            d_total_in = float(raw_d_total) if raw_d_total else n * d
            if d <= 0 or ab_tumor <= 0 or ab_early <= 0 or ab_late <= 0 or d_total_in <= 0:
                raise ValueError("Tất cả thông số đầu vào phải là số dương (> 0).")
            res = calc_bed_no_repop(n, d, ab_tumor, ab_early, ab_late, d_total_in)
        except (ValueError, KeyError, ZeroDivisionError) as exc:
            error_msg = str(exc)

    detail_html = ""
    if error_msg:
        detail_html = f'<div class="error-box"><strong>Lỗi dữ liệu:</strong> {error_msg}</div>'
    elif res:
        warn_html = ""
        if res["consistency_warning"]:
            warn_html = f'<div class="note"><strong>Lưu ý kiểm tra $D = n \\times d$:</strong> {res["consistency_warning"]}</div>'

        eqd2_tumor = res["tumor"]["bed"] / (1.0 + 2.0 / res["tumor"]["alpha_beta"])
        eqd2_early = res["early"]["bed"] / (1.0 + 2.0 / res["early"]["alpha_beta"])
        eqd2_late = res["late"]["bed"] / (1.0 + 2.0 / res["late"]["alpha_beta"])

        r_actual = res["tumor"]["bed"] / res["late"]["bed"]
        r_std = (1.0 + 2.0 / res["tumor"]["alpha_beta"]) / (1.0 + 2.0 / res["late"]["alpha_beta"])
        diff_pct = ((r_actual - r_std) / r_std) * 100.0

        if r_actual > r_std + 1e-6:
            ratio_badge_html = (
                f'<div class="ratio-badge ratio-badge-good">'
                f'▲ Tăng lợi thế bảo vệ mô lành muộn (+{diff_pct:.1f}% so với chuẩn 2 Gy)'
                f'</div>'
            )
        elif r_actual < r_std - 1e-6:
            ratio_badge_html = (
                f'<div class="ratio-badge ratio-badge-warn">'
                f'▼ Giảm lợi thế bảo vệ mô lành muộn ({diff_pct:.1f}% so với chuẩn 2 Gy)'
                f'</div>'
            )
        else:
            ratio_badge_html = (
                '<div class="ratio-badge ratio-badge-neutral">'
                '● Mốc tham chiếu chuẩn (2.0 Gy)'
                '</div>'
            )

        if d > 2.0 + 1e-9:
            clinical_note_html = (
                '<div class="clinical-note clinical-note-warn">'
                '⚠️ <strong>Nhận xét lâm sàng:</strong> Cỡ liều mỗi buổi lớn ($d > 2\\text{ Gy}$): '
                'Làm tăng mạnh BED ở mô lành đáp ứng muộn ($\\alpha/\\beta = 3\\text{ Gy}$), '
                'cần thận trọng nguy cơ biến chứng muộn ở tủy sống, xương.'
                '</div>'
            )
        elif abs(d - 2.0) <= 1e-9:
            clinical_note_html = (
                '<div class="clinical-note clinical-note-info">'
                'ℹ️ <strong>Nhận xét lâm sàng:</strong> Phân liều chuẩn ($d = 2.0\\text{ Gy}$): '
                'Mốc tham chiếu cơ bản trong lâm sàng, cân bằng giữa kiểm soát bướu và độc tính mô lành.'
                '</div>'
            )
        else:
            clinical_note_html = (
                '<div class="clinical-note clinical-note-good">'
                '✅ <strong>Nhận xét lâm sàng:</strong> Cỡ liều nhỏ ($d < 2\\text{ Gy}$): '
                'Phát huy hiệu ứng bảo vệ mô lành đáp ứng muộn (sparing effect), '
                'giảm đáng kể BED trên tủy sống và xương so với liều chuẩn.'
                '</div>'
            )

        detail_html = f"""
        <div class="result-section" data-report-title="BED khong tai sinh">
          {warn_html}
          <div class="kpi-grid">
            <div class="kpi">
              <div class="kpi-label">Tổng liều vật lý (D)</div>
              <div class="kpi-value">{res['dose_total']:.2f} Gy</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">BED Mô bướu</div>
              <div class="kpi-value">{res['tumor']['bed']:.2f} Gy</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">BED Mô lành sớm</div>
              <div class="kpi-value">{res['early']['bed']:.2f} Gy</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">BED Mô lành muộn</div>
              <div class="kpi-value">{res['late']['bed']:.2f} Gy</div>
            </div>
          </div>

          <table>
            <tr>
              <th>Đối tượng / Endpoint</th>
              <th>$\\alpha/\\beta$ (Gy)</th>
              <th>$\\text{{BED}} = n \\times d\\left(1 + \\dfrac{{d}}{{\\alpha/\\beta}}\\right)$</th>
              <th>$\\text{{EQD}}_2 = \\dfrac{{\\text{{BED}}}}{{1 + \\frac{{2}}{{\\alpha/\\beta}}}}$</th>
            </tr>
            <tr>
              <td>Mô bướu (Tumor)</td>
              <td>{res['tumor']['alpha_beta']:g}</td>
              <td><strong>{res['tumor']['bed']:.4f} Gy</strong></td>
              <td><strong>{eqd2_tumor:.4f} Gy</strong></td>
            </tr>
            <tr>
              <td>Mô lành đáp ứng sớm (niêm mạc, da)</td>
              <td>{res['early']['alpha_beta']:g}</td>
              <td><strong>{res['early']['bed']:.4f} Gy</strong></td>
              <td><strong>{eqd2_early:.4f} Gy</strong></td>
            </tr>
            <tr>
              <td>Mô lành đáp ứng muộn (tủy sống, xương)</td>
              <td>{res['late']['alpha_beta']:g}</td>
              <td><strong>{res['late']['bed']:.4f} Gy</strong></td>
              <td><strong>{eqd2_late:.4f} Gy</strong></td>
            </tr>
          </table>

          <div class="ratio-card">
            <h4>Tỷ số điều trị ($R = \\dfrac{{\\text{{BED}}_{{\\text{{bướu}}}}}}{{\\text{{BED}}_{{\\text{{mô lành muộn}}}}}}$)</h4>
            <div class="ratio-metrics">
              <div class="ratio-metric-item">
                <div class="ratio-metric-label">Tỷ số điều trị thực tế ($R_{{\\text{{thực}}}}$)</div>
                <div class="ratio-metric-val">{r_actual:.2f} <span style="font-size:12.5px;font-weight:500;color:var(--muted);">({r_actual:.4f})</span></div>
              </div>
              <div class="ratio-metric-item">
                <div class="ratio-metric-label">Tỷ số tham chiếu chuẩn ($R_{{\\text{{chuẩn}}}}$ tại $d = 2.0\\text{{ Gy}}$)</div>
                <div class="ratio-metric-val">{r_std:.2f} <span style="font-size:12.5px;font-weight:500;color:var(--muted);">({r_std:.4f})</span></div>
              </div>
            </div>
            {ratio_badge_html}
          </div>

          <div class="formula-box">
            <h4>Quá trình tính toán</h4>
            <ul>
              <li>
                <strong>Mô bướu ($\\alpha/\\beta = {res['tumor']['alpha_beta']:g}\\text{{ Gy}}$):</strong><br>
                <span class="math-pill">$\\text{{BED}} = {n} \\times {d:g} \\left(1 + \\dfrac{{{d:g}}}{{{res['tumor']['alpha_beta']:g}}}\\right) = {res['tumor']['bed']:.4f}\\text{{ Gy}}$ &nbsp;;&nbsp; $\\text{{EQD}}_2 = \\dfrac{{{res['tumor']['bed']:.4f}}}{{1 + \\frac{{2}}{{{res['tumor']['alpha_beta']:g}}}}} = {eqd2_tumor:.4f}\\text{{ Gy}}$</span>
              </li>
              <li>
                <strong>Mô lành đáp ứng sớm ($\\alpha/\\beta = {res['early']['alpha_beta']:g}\\text{{ Gy}}$):</strong><br>
                <span class="math-pill">$\\text{{BED}} = {n} \\times {d:g} \\left(1 + \\dfrac{{{d:g}}}{{{res['early']['alpha_beta']:g}}}\\right) = {res['early']['bed']:.4f}\\text{{ Gy}}$ &nbsp;;&nbsp; $\\text{{EQD}}_2 = \\dfrac{{{res['early']['bed']:.4f}}}{{1 + \\frac{{2}}{{{res['early']['alpha_beta']:g}}}}} = {eqd2_early:.4f}\\text{{ Gy}}$</span>
              </li>
              <li>
                <strong>Mô lành đáp ứng muộn ($\\alpha/\\beta = {res['late']['alpha_beta']:g}\\text{{ Gy}}$):</strong><br>
                <span class="math-pill">$\\text{{BED}} = {n} \\times {d:g} \\left(1 + \\dfrac{{{d:g}}}{{{res['late']['alpha_beta']:g}}}\\right) = {res['late']['bed']:.4f}\\text{{ Gy}}$ &nbsp;;&nbsp; $\\text{{EQD}}_2 = \\dfrac{{{res['late']['bed']:.4f}}}{{1 + \\frac{{2}}{{{res['late']['alpha_beta']:g}}}}} = {eqd2_late:.4f}\\text{{ Gy}}$</span>
              </li>
              <li>
                <strong>Tỷ số điều trị:</strong><br>
                <span class="math-pill">$R_{{\\text{{thực}}}} = \\dfrac{{{res['tumor']['bed']:.4f}}}{{{res['late']['bed']:.4f}}} = {r_actual:.4f}$ &nbsp;;&nbsp; $R_{{\\text{{chuẩn}}}} = \\dfrac{{1 + \\frac{{2.0}}{{{res['tumor']['alpha_beta']:g}}}}}{{1 + \\frac{{2.0}}{{{res['late']['alpha_beta']:g}}}}} = {r_std:.4f}$</span>
              </li>
            </ul>
          </div>

          <!-- ĐỒ THỊ: Cột so sánh BED và EQD2 giữa các nhóm mô -->
          <div class="chart-box">
            <h4>Biểu đồ cột: So sánh BED và EQD2 giữa các nhóm mô</h4>
            <p class="chart-sub">Cùng tổng liều vật lý $D = {res['dose_total']:.2f}\\text{{ Gy}}$ nhưng mô đáp ứng muộn ($\\alpha/\\beta$ nhỏ) có giá trị $\\text{{BED}}$ và $\\text{{EQD}}_2$ chênh lệch rõ rệt so với mô bướu và mô lành đáp ứng sớm.</p>
            <div class="chart-canvas-wrap">
              <canvas id="chartM1"></canvas>
            </div>
          </div>
          <script>
            document.addEventListener("DOMContentLoaded", function() {{
              const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
              const textColor = isDark ? '#dfe6f7' : '#18233d';
              const gridColor = isDark ? '#1e2a52' : '#e2e8f4';
              new Chart(document.getElementById('chartM1'), {{
                  type: 'bar',
                  data: {{
                      labels: ['Mô bướu (α/β={res['tumor']['alpha_beta']:g})', 'Mô lành sớm (α/β={res['early']['alpha_beta']:g})', 'Mô lành muộn (α/β={res['late']['alpha_beta']:g})'],
                      datasets: [
                          {{
                              label: 'BED (Gy)',
                              data: [{res['tumor']['bed']:.4f}, {res['early']['bed']:.4f}, {res['late']['bed']:.4f}],
                              backgroundColor: 'rgba(47, 91, 255, 0.84)',
                              borderColor: '#2f5bff',
                              borderWidth: 1.5,
                              borderRadius: 8,
                              maxBarThickness: 56
                          }},
                          {{
                              label: 'EQD2 (Gy)',
                              data: [{eqd2_tumor:.4f}, {eqd2_early:.4f}, {eqd2_late:.4f}],
                              backgroundColor: 'rgba(20, 184, 166, 0.84)',
                              borderColor: '#0d9488',
                              borderWidth: 1.5,
                              borderRadius: 8,
                              maxBarThickness: 56
                          }}
                      ]
                  }},
                  options: {{
                      responsive: true,
                      maintainAspectRatio: false,
                      plugins: {{
                          legend: {{ position: 'top', labels: {{ color: textColor, font: {{ family: 'Be Vietnam Pro', weight: '600' }} }} }},
                          tooltip: {{ callbacks: {{ label: function(ctx) {{ return ctx.dataset.label + ': ' + ctx.parsed.y.toFixed(2) + ' Gy'; }} }} }}
                      }},
                      scales: {{
                          y: {{ beginAtZero: true, title: {{ display: true, text: 'Liều sinh học (Gy)', color: textColor, font: {{ family: 'Be Vietnam Pro', weight: '600' }} }}, grid: {{ color: gridColor }}, ticks: {{ color: textColor, font: {{ family: 'Be Vietnam Pro' }} }} }},
                          x: {{ grid: {{ display: false }}, ticks: {{ color: textColor, font: {{ family: 'Be Vietnam Pro', weight: '600' }} }} }}
                      }}
                  }}
              }});
            }});
          </script>

          {clinical_note_html}

          <div class="note">
            <strong>Diễn giải & giới hạn:</strong> Giả định tổn thương dưới mức gây chết được sửa chữa hoàn toàn giữa các phân liều và chưa xét tái sinh tế bào theo thời gian. Không so sánh trực tiếp giá trị BED giữa hai endpoint có $\\alpha/\\beta$ khác nhau.
          </div>
        </div>
        """

    content = f"""
    <div class="card-header">
      <h2>BED cho mô lành và mô bướu không tính đến tái sinh</h2>
      <p class="subtitle">Ví dụ lớp: $60\\text{{ Gy}} / 30\\text{{ phân liều}}$ <span class="nobr">($d = 2\\text{{ Gy}}$),</span> $\\alpha/\\beta = 10\\text{{ Gy}}$ (bướu, đáp ứng sớm) và $3\\text{{ Gy}}$ (đáp ứng muộn)</p>
    </div>

    <div class="preset-regimen-bar" id="m1PresetBar">
      <div class="preset-regimen-head">
        <span class="preset-regimen-label">Nạp nhanh phác đồ thử nghiệm:</span>
        <div class="preset-pills">
          <button type="button" class="preset-pill" data-n="35" data-d="2.0" data-total="70.0" data-desc="<strong>RTOG: SFX — Phân liều chuẩn (35 × 2.0 Gy = 70.0 Gy):</strong> Mốc chuẩn kinh điển (1 buổi/ngày, 5 ngày/tuần). Cho ra BED₁₀ = 84.0 Gy và BED₃ = 116.7 Gy.">RTOG: SFX</button>
          <button type="button" class="preset-pill" data-n="68" data-d="1.2" data-total="81.6" data-desc="<strong>RTOG: HFX — Tăng phân liều (68 × 1.2 Gy = 81.6 Gy):</strong> Chia nhỏ liều mỗi buổi (2 lần/ngày) để nâng tổng liều vật lý lên 81.6 Gy mà BED mô lành muộn vẫn giữ ở mức an toàn (BED₃ = 114.2 Gy).">RTOG: HFX</button>
          <button type="button" class="preset-pill" data-n="36" data-d="1.5" data-total="54.0" data-desc="<strong>CHART 54Gy — Tăng tốc liên tục (36 × 1.5 Gy = 54.0 Gy):</strong> Giảm mạnh liều mỗi buổi (1.5 Gy × 3 lần/ngày), giúp BED mô lành đáp ứng muộn giảm sâu xuống còn 81.0 Gy₃ (bảo vệ tủy sống, xương hàm).">CHART 54Gy</button>
          <button type="button" class="preset-pill" data-n="33" data-d="2.0" data-total="66.0" data-desc="<strong>DAHANCA 6&amp;7 — Tăng tốc 6 buổi/tuần (33 × 2.0 Gy = 66.0 Gy):</strong> Giữ nguyên cỡ liều 2.0 Gy nhưng chiếu 6 buổi/tuần (rút ngắn 1 tuần). Khi bỏ qua yếu tố thời gian ở Module 1, BED₁₀ = 79.2 Gy sẽ thấp hơn SFX — tạo cầu nối để chuyển sang Module 2 (Có tái sinh) chứng minh vai trò của thời gian T.">DAHANCA 6&amp;7</button>
        </div>
      </div>
      <div class="preset-meaning" id="m1PresetMeaning"></div>
    </div>

    <form method="post" action="/module1" id="m1Form" novalidate>
      <div class="grid-2">
        <div class="sub-panel">
          <h4>Thông số phác đồ xạ trị</h4>
          <div class="field"><label>Số phân liều ($n$):</label><input type="number" name="n" value="{n}" min="1" step="1" data-validate="pos-int" data-label="Số phân liều" required></div>
          <div class="field"><label>Liều mỗi phân liều $d$ (Gy):</label><input type="number" step="any" name="d" value="{d}" min="0.01" data-validate="pos-num" data-label="Liều mỗi phân liều" required></div>
          <div class="field"><label>Tổng liều đối chiếu $D$ (Gy, tùy chọn):</label><input type="number" step="any" name="d_total" value="{d_total_in}" min="0.01" data-validate="pos-num-opt" data-label="Tổng liều đối chiếu"></div>
        </div>
        <div class="sub-panel">
          <h4>Tỷ số $\\alpha/\\beta$ theo từng nhóm mô</h4>
          <div class="field"><label>$\\alpha/\\beta$ Mô bướu (Gy):</label><input type="number" step="any" name="ab_tumor" value="{ab_tumor}" min="0.01" data-validate="pos-num" data-label="Tỷ số α/β Mô bướu" required></div>
          <div class="field"><label>$\\alpha/\\beta$ Mô lành đáp ứng sớm (Gy):</label><input type="number" step="any" name="ab_early" value="{ab_early}" min="0.01" data-validate="pos-num" data-label="Tỷ số α/β Mô lành đáp ứng sớm" required></div>
          <div class="field"><label>$\\alpha/\\beta$ Mô lành đáp ứng muộn (Gy):</label><input type="number" step="any" name="ab_late" value="{ab_late}" min="0.01" data-validate="pos-num" data-label="Tỷ số α/β Mô lành đáp ứng muộn" required></div>
        </div>
      </div>
      <div class="btn-row">
        <button type="submit" class="btn-primary">Tính BED &amp; EQD2</button>
        <a href="/module1?reset=1" class="btn-secondary">Nạp lại ví dụ lớp (60 Gy/30F)</a>
      </div>
      <div class="form-error-banner" role="alert"><span class="form-error-dot">!</span><span>Vui lòng kiểm tra lại các thông số đầu vào.</span></div>
    </form>
    <script>
      document.addEventListener("DOMContentLoaded", function() {{
        var bar = document.getElementById('m1PresetBar');
        var form = document.getElementById('m1Form');
        var meaning = document.getElementById('m1PresetMeaning');
        if (!bar || !form) return;
        var nInput = form.querySelector('input[name="n"]');
        var dInput = form.querySelector('input[name="d"]');
        var totalInput = form.querySelector('input[name="d_total"]');
        var pills = bar.querySelectorAll('.preset-pill');
        pills.forEach(function(btn) {{
          btn.addEventListener('click', function() {{
            pills.forEach(function(p) {{ p.classList.remove('active'); }});
            btn.classList.add('active');
            if (nInput) nInput.value = btn.getAttribute('data-n') || '';
            if (dInput) dInput.value = btn.getAttribute('data-d') || '';
            if (totalInput) totalInput.value = btn.getAttribute('data-total') || '';
            [nInput, dInput, totalInput].forEach(function(inp) {{
              if (inp) inp.dispatchEvent(new Event('input', {{ bubbles: true }}));
            }});
            if (meaning) {{
              meaning.innerHTML = btn.getAttribute('data-desc') || '';
              meaning.classList.add('is-visible');
            }}
          }});
        }});
      }});
    </script>
    {detail_html}
    """
    return render_template_string(BASE_HTML, content=_normalize_math_html(content), active_page="m1")


@app.route("/module2", methods=["GET", "POST"])
def module2():
    n, d, total_time = 30, 2.0, 39.0
    use_boost = False
    n2, d2 = 12, 1.5
    t_ab, t_tk, t_k, t_dp = 10.0, 28.0, 0.9, 0.0
    e_ab, e_tk, e_k, e_dp = 10.0, 28.0, 0.0, 0.0
    l_ab, l_tk, l_k, l_dp = 3.0, 28.0, 0.0, 0.0
    tissue_mode = "tumor"

    res = None
    error_msg = None

    if request.method == "POST":
        try:
            tissue_mode = request.form.get("tissue_mode", "tumor").strip()
            if tissue_mode not in ("tumor", "early", "late", "all"):
                tissue_mode = "tumor"

            raw_n = request.form.get("n", "").strip()
            if not raw_n or float(raw_n) <= 0 or not float(raw_n).is_integer():
                raise ValueError("Số phân liều (n) phải là số nguyên dương.")
            n = int(float(raw_n))
            d = float(request.form["d"])
            total_time = float(request.form["total_time"])

            use_boost = request.form.get("use_boost") == "1"
            if use_boost:
                raw_n2 = request.form.get("n2", "").strip()
                if not raw_n2 or float(raw_n2) <= 0 or not float(raw_n2).is_integer():
                    raise ValueError("Số phân liều pha tăng cường (n2) phải là số nguyên dương.")
                n2 = int(float(raw_n2))
                d2 = float(request.form.get("d2", "0"))
                if d2 <= 0:
                    raise ValueError("Liều mỗi phân liều pha tăng cường (d2) phải là số dương (> 0).")
            else:
                raw_n2 = request.form.get("n2", "").strip()
                raw_d2 = request.form.get("d2", "").strip()
                if raw_n2:
                    try:
                        n2 = max(1, int(float(raw_n2)))
                    except ValueError:
                        pass
                if raw_d2:
                    try:
                        d2 = max(0.1, float(raw_d2))
                    except ValueError:
                        pass

            t_ab = float(request.form["t_ab"])
            t_tk = float(request.form["t_tk"])
            t_k = float(request.form["t_k"])
            t_dp = float(request.form["t_dp"])

            e_ab = float(request.form["e_ab"])
            e_tk = float(request.form["e_tk"])
            e_k = float(request.form["e_k"])
            e_dp = float(request.form["e_dp"])

            l_ab = float(request.form["l_ab"])
            l_tk = float(request.form["l_tk"])
            l_k = float(request.form["l_k"])
            l_dp = float(request.form["l_dp"])

            if d <= 0 or total_time <= 0:
                raise ValueError("Liều mỗi phân liều (d) và thời gian xạ (T) phải là số dương (> 0).")
            if (tissue_mode in ("tumor", "all") and t_ab <= 0) or (tissue_mode in ("early", "all") and e_ab <= 0) or (tissue_mode in ("late", "all") and l_ab <= 0):
                raise ValueError("Tỷ số α/β phải là số dương (> 0).")

            res = calc_bed_repop(
                n=n,
                d=d,
                total_time=total_time,
                tumor_cfg={"ab": t_ab, "tk": t_tk, "k": t_k, "d_prolif": t_dp},
                early_cfg={"ab": e_ab, "tk": e_tk, "k": e_k, "d_prolif": e_dp},
                late_cfg={"ab": l_ab, "tk": l_tk, "k": l_k, "d_prolif": l_dp},
            )

            if use_boost:
                for t_key, ab_val in (("tumor", t_ab), ("early", e_ab), ("late", l_ab)):
                    boost_bed0 = n2 * d2 * (1.0 + d2 / ab_val)
                    new_bed0 = res[t_key]["bed_0"] + boost_bed0
                    res[t_key]["bed_0"] = new_bed0
                    res[t_key]["bed_corrected"] = max(0.0, new_bed0 - res[t_key]["repop_loss_bed"])
        except (ValueError, KeyError, ZeroDivisionError) as exc:
            error_msg = str(exc)

    detail_html = ""
    if error_msg:
        detail_html = f'<div class="error-box"><strong>Lỗi dữ liệu:</strong> {error_msg}</div>'
    elif res:
        tissue_meta = {
            "tumor": ("Mô bướu", t_ab, t_tk, t_k, res["tumor"]),
            "early": ("Mô lành đáp ứng sớm", e_ab, e_tk, e_k, res["early"]),
            "late": ("Mô lành đáp ứng muộn", l_ab, l_tk, l_k, res["late"]),
        }
        selected_keys = ["tumor", "early", "late"] if tissue_mode == "all" else [tissue_mode]
        primary_key = "tumor" if tissue_mode == "all" else tissue_mode
        p_label, p_ab, p_tk, p_k, p_res = tissue_meta[primary_key]
        p_eqd2_corr = p_res["bed_corrected"] / (1.0 + 2.0 / p_ab)

        rows_html = ""
        formulas_html = ""
        for k_name in selected_keys:
            lbl, ab_v, tk_v, k_v, r_v = tissue_meta[k_name]
            eqd2_v = r_v["bed_corrected"] / (1.0 + 2.0 / ab_v)
            rows_html += f"""
            <tr>
              <td>{lbl}</td>
              <td>{ab_v:g}</td>
              <td>{tk_v:g} ngày</td>
              <td>{k_v:g}</td>
              <td>{r_v['bed_0']:.4f}</td>
              <td><strong>{r_v['bed_corrected']:.4f} Gy</strong></td>
              <td><strong>{eqd2_v:.4f} Gy</strong></td>
            </tr>"""
            if use_boost:
                bed0_p1 = n * d * (1.0 + d / ab_v)
                bed0_p2 = n2 * d2 * (1.0 + d2 / ab_v)
                boost_line = (
                    f"<span class=\"math-pill\" style=\"margin-bottom:6px;\">"
                    f"$\\text{{BED}}_0 = {n} \\times {d:g}\\left(1 + \\dfrac{{{d:g}}}{{{ab_v:g}}}\\right) "
                    f"+ {n2} \\times {d2:g}\\left(1 + \\dfrac{{{d2:g}}}{{{ab_v:g}}}\\right) "
                    f"= {bed0_p1:.4f} + {bed0_p2:.4f} = {r_v['bed_0']:.4f}\\text{{ Gy}}$"
                    f"</span><br>"
                )
            else:
                boost_line = ""

            if total_time > tk_v and k_v > 0:
                repop_line = (
                    f"<span class=\"math-pill\">"
                    f"$\\text{{BED}} = \\text{{BED}}_0 - K \\times (T - T_k) "
                    f"= {r_v['bed_0']:.4f} - {k_v:g} \\times ({total_time:g} - {tk_v:g}) "
                    f"= {r_v['bed_corrected']:.4f}\\text{{ Gy}}$ "
                    f"&nbsp;;&nbsp; $\\text{{EQD}}_{{2,\\text{{hiệu chỉnh}}}} = \\dfrac{{{r_v['bed_corrected']:.4f}}}{{1 + \\frac{{2}}{{{ab_v:g}}}}} = {eqd2_v:.4f}\\text{{ Gy}}$"
                    f"</span>"
                )
            else:
                reason = "K = 0" if k_v == 0 else f"T = {total_time:g} \\le T_k = {tk_v:g}"
                repop_line = (
                    f"<span class=\"math-pill\">"
                    f"$\\text{{BED}} = \\text{{BED}}_0 = {r_v['bed_corrected']:.4f}\\text{{ Gy}}$ "
                    f"<span style=\"font-size:12.5px;color:var(--muted);\">(không trừ tái sinh vì ${reason}$)</span> "
                    f"&nbsp;;&nbsp; $\\text{{EQD}}_{{2,\\text{{hiệu chỉnh}}}} = \\dfrac{{{r_v['bed_corrected']:.4f}}}{{1 + \\frac{{2}}{{{ab_v:g}}}}} = {eqd2_v:.4f}\\text{{ Gy}}$"
                    f"</span>"
                )
            formulas_html += f"<li><strong>{lbl}:</strong><br>{boost_line}{repop_line}</li>"

        if total_time <= p_tk:
            m2_note_html = (
                f'<div class="clinical-note clinical-note-good">'
                f'✅ <strong>Diễn giải học thuật:</strong> Phác đồ hoàn tất trước mốc tái sinh $T_k$ ($T = {total_time:g} \\le T_k = {p_tk:g}$ ngày), bảo toàn 100% $\\text{{BED}}_0$ ({p_res["bed_0"]:.2f} Gy).'
                f'<div style="margin-top:8px;font-size:13px;opacity:0.92;"><strong>Lưu ý học thuật:</strong> Mô lành đáp ứng sớm (niêm mạc, da) cũng có thể tái sinh nên cho phép nhập hệ số $K > 0$ khi cần tính tái sinh mô lành.</div>'
                f'</div>'
            )
        else:
            over_days = total_time - p_tk
            m2_note_html = (
                f'<div class="clinical-note clinical-note-warn">'
                f'⚠️ <strong>Diễn giải học thuật:</strong> Thời gian điều trị vượt quá $T_k$ thêm {over_days:g} ngày ($T = {total_time:g} > T_k = {p_tk:g}$), làm hao hụt $\\text{{BED}}_{{\\text{{lost}}}} = {p_res["repop_loss_bed"]:.2f}\\text{{ Gy}}$ do tái sinh tăng tốc.'
                f'<div style="margin-top:8px;font-size:13px;opacity:0.92;"><strong>Lưu ý học thuật:</strong> Mô lành đáp ứng sớm (niêm mạc, da) cũng có thể tái sinh nên cho phép nhập hệ số $K > 0$ khi cần tính tái sinh mô lành.</div>'
                f'</div>'
            )

        detail_html = f"""
        <div class="result-section">
          <div class="kpi-grid">
            <div class="kpi">
              <div class="kpi-label">Thời gian xạ <span class="var-paren">(<em>T</em>)</span></div>
              <div class="kpi-value">{res['total_time']:g} ngày</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">BED₀ {p_label}</div>
              <div class="kpi-value">{p_res['bed_0']:.2f} Gy</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">Hao hụt do tái sinh</div>
              <div class="kpi-value">-{p_res['repop_loss_bed']:.2f} Gy</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">BED {p_label} (hiệu chỉnh)</div>
              <div class="kpi-value">{p_res['bed_corrected']:.2f} Gy</div>
              <div style="font-size:12px;color:var(--muted);margin-top:4px;font-weight:600;">EQD₂ hiệu chỉnh: {p_eqd2_corr:.2f} Gy</div>
            </div>
          </div>

          <table>
            <tr>
              <th>Đối tượng</th>
              <th>$\\alpha/\\beta$ (Gy)</th>
              <th>Thời gian trì hoãn $T_k$</th>
              <th>$K$ (Gy/ngày)</th>
              <th>$\\text{{BED}}_0$ (Gy)</th>
              <th>$\\text{{BED}}$ hiệu chỉnh (Gy)</th>
              <th>$\\text{{EQD}}_{{2,\\text{{hiệu chỉnh}}}}$ (Gy)</th>
            </tr>
            {rows_html}
          </table>

          <div class="formula-box">
            <h4>Quá trình tính toán</h4>
            <ul>
              {formulas_html}
            </ul>
          </div>

          <!-- ĐỒ THỊ: Đường cong suy giảm BED theo tổng thời gian điều trị T -->
          <div class="chart-box">
            <h4>Biểu đồ đường: Sự suy giảm BED {p_label.lower()} theo tổng thời gian điều trị T</h4>
            <p class="chart-sub">Khi $T \\le T_k$: $\\text{{BED}}(T) = \\text{{BED}}_0$ (nằm ngang); khi $T > T_k = {p_tk:g}\\text{{ ngày}}$: $\\text{{BED}}(T) = \\text{{BED}}_0 - K \\times (T - T_k)$ (dốc xuống với độ dốc $-{p_k:g}\\text{{ Gy/ngày}}$).</p>
            <div class="chart-canvas-wrap">
              <canvas id="chartM2"></canvas>
            </div>
          </div>
          <script>
            document.addEventListener("DOMContentLoaded", function() {{
              const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
              const textColor = isDark ? '#dfe6f7' : '#18233d';
              const gridColor = isDark ? '#1e2a52' : '#e2e8f4';

              const bed0 = {p_res['bed_0']:.6f};
              const tk = {p_tk:.6f};
              const kVal = {p_k:.6f};
              const curT = {res['total_time']:.6f};
              const curBed = {p_res['bed_corrected']:.6f};

              const minT = Math.min(7, Math.floor(curT));
              const maxT = Math.max(60, Math.ceil(curT + 4));
              const curvePts = [];
              const refPts = [];
              for (let t = minT; t <= maxT; t += 1) {{
                const b = Math.max(0, bed0 - kVal * Math.max(0, t - tk));
                curvePts.push({{ x: t, y: b }});
                refPts.push({{ x: t, y: bed0 }});
              }}

              const tkVerticalLinePlugin = {{
                id: 'tkVerticalLine',
                afterDatasetsDraw: function(chart) {{
                  const xScale = chart.scales.x;
                  const yScale = chart.scales.y;
                  if (!xScale || !yScale) return;
                  if (tk < xScale.min || tk > xScale.max) return;
                  const ctx = chart.ctx;
                  const xPx = xScale.getPixelForValue(tk);
                  ctx.save();
                  ctx.beginPath();
                  ctx.setLineDash([6, 5]);
                  ctx.lineWidth = 2;
                  ctx.strokeStyle = isDark ? '#fbbf24' : '#d97706';
                  ctx.moveTo(xPx, yScale.top);
                  ctx.lineTo(xPx, yScale.bottom);
                  ctx.stroke();
                  ctx.setLineDash([]);
                  ctx.fillStyle = isDark ? '#fbbf24' : '#b45309';
                  ctx.font = '600 12px "Be Vietnam Pro", sans-serif';
                  const lblText = 'Mốc kích hoạt tái sinh Tk (' + tk + 'd)';
                  const textW = ctx.measureText(lblText).width;
                  const drawLeft = (xPx + textW + 12 > xScale.right) ? (xPx - textW - 8) : (xPx + 8);
                  ctx.fillText(lblText, drawLeft, yScale.top + 16);
                  ctx.restore();
                }}
              }};

              new Chart(document.getElementById('chartM2'), {{
                  type: 'line',
                  plugins: [tkVerticalLinePlugin],
                  data: {{
                      datasets: [
                          {{
                              label: 'BED₀ (Không tái sinh)',
                              data: refPts,
                              borderColor: 'rgba(148, 163, 184, 0.90)',
                              borderDash: [6, 5],
                              borderWidth: 2,
                              pointRadius: 0,
                              pointStyle: 'line',
                              fill: false
                          }},
                          {{
                              label: 'BED {p_label.lower()} có tái sinh',
                              data: curvePts,
                              borderColor: '#2f5bff',
                              backgroundColor: 'rgba(47, 91, 255, 0.12)',
                              borderWidth: 2.6,
                              pointRadius: 0,
                              pointStyle: 'line',
                              tension: 0,
                              fill: true
                          }},
                          {{
                              label: 'Phác đồ đang tính (T = {res['total_time']:g} ngày)',
                              data: [{{ x: curT, y: curBed }}],
                              borderColor: '#e5484d',
                              backgroundColor: '#e5484d',
                              pointRadius: 4.5,
                              pointHoverRadius: 6.5,
                              pointStyle: 'circle',
                              showLine: false
                          }}
                      ]
                  }},
                  options: {{
                      responsive: true,
                      maintainAspectRatio: false,
                      plugins: {{
                          legend: {{
                              position: 'top',
                              labels: {{
                                  usePointStyle: true,
                                  boxWidth: 24,
                                  boxHeight: 6,
                                  padding: 16,
                                  color: textColor,
                                  font: {{ family: 'Be Vietnam Pro', weight: '600' }}
                              }}
                          }},
                          tooltip: {{ callbacks: {{ label: function(ctx) {{ return ctx.dataset.label + ': ' + ctx.parsed.y.toFixed(2) + ' Gy (T = ' + ctx.parsed.x + ' ngày)'; }} }} }}
                      }},
                      scales: {{
                          x: {{ type: 'linear', min: minT, max: maxT, title: {{ display: true, text: 'Tổng thời gian điều trị T (ngày)', color: textColor, font: {{ family: 'Be Vietnam Pro', weight: '600' }} }}, grid: {{ color: gridColor }}, ticks: {{ color: textColor, font: {{ family: 'Be Vietnam Pro' }} }} }},
                          y: {{ beginAtZero: false, title: {{ display: true, text: 'BED {p_label} (Gy)', color: textColor, font: {{ family: 'Be Vietnam Pro', weight: '600' }} }}, grid: {{ color: gridColor }}, ticks: {{ color: textColor, font: {{ family: 'Be Vietnam Pro' }} }} }}
                      }}
                  }}
              }});
            }});
          </script>

          {m2_note_html}
        </div>
        """

    boost_checked_attr = "checked" if use_boost else ""
    boost_panel_cls = "boost-panel is-visible" if use_boost else "boost-panel"

    content = f"""
    <div class="card-header">
      <h2>BED cho mô lành và mô bướu tính đến tái sinh</h2>
      <p class="subtitle">Ví dụ lớp: $60\\text{{ Gy}} / 30\\text{{F}}$ trong 6 tuần <span class="nobr">($T = 39\\text{{ ngày}}$),</span> thời gian trì hoãn <span class="nobr">$T_k = 28\\text{{ ngày}}$,</span> $K = 0{{,}}9\\text{{ Gy/ngày}} \\rightarrow \\text{{BED}} = 62{{,}}1\\text{{ Gy}}$</p>
    </div>

    <div class="preset-regimen-bar" id="m2PresetBar">
      <div class="preset-regimen-head">
        <span class="preset-regimen-label">Nạp nhanh phác đồ thử nghiệm:</span>
        <div class="preset-pills">
          <button type="button" class="preset-pill" data-n="35" data-d="2.0" data-time="47" data-boost="0" data-desc="<strong>RTOG: SFX (35 × 2.0 Gy, T = 47 ngày):</strong> Phân liều chuẩn đối chứng kéo dài gần 7 tuần.">RTOG: SFX</button>
          <button type="button" class="preset-pill" data-n="33" data-d="2.0" data-time="39" data-boost="0" data-desc="<strong>DAHANCA 6&amp;7 (33 × 2.0 Gy, T = 39 ngày):</strong> Chiếu 6 buổi/tuần giúp rút ngắn thời gian T từ 47 xuống 39 ngày để hạn chế tái sinh tăng tốc.">DAHANCA 6&amp;7</button>
          <button type="button" class="preset-pill" data-n="36" data-d="1.5" data-time="12" data-boost="0" data-desc="<strong>CHART 54Gy (36 × 1.5 Gy, T = 12 ngày):</strong> Tăng tốc liên tục 12 ngày, hoàn tất trước mốc kích hoạt tái sinh T_k = 28 ngày nên bảo toàn 100% BED₀.">CHART 54Gy</button>
          <button type="button" class="preset-pill" data-n="30" data-d="1.8" data-time="40" data-boost="1" data-n2="12" data-d2="1.5" data-desc="<strong>RTOG: AFX-C (Pha 1: 30 × 1.8 Gy + Pha 2 Boost: 12 × 1.5 Gy, T = 40 ngày):</strong> Kết hợp pha tăng cường (concomitant boost) để rút ngắn tổng thời gian điều trị.">RTOG: AFX-C</button>
        </div>
      </div>
      <div class="preset-meaning" id="m2PresetMeaning"></div>
    </div>

    <form method="post" action="/module2" id="m2Form" novalidate>
      <input type="hidden" name="tissue_mode" id="tissueModeInput" value="{tissue_mode}">

      <div class="sub-panel" style="margin-bottom:16px;">
        <h4>Thông số phác đồ & thời gian điều trị chung</h4>
        <div class="grid-3">
          <div class="field"><label>Số phân liều ($n$):</label><input type="number" name="n" value="{n}" min="1" step="1" data-validate="pos-int" data-label="Số phân liều" required></div>
          <div class="field"><label>Liều mỗi phân liều $d$ (Gy):</label><input type="number" step="any" name="d" value="{d}" min="0.01" data-validate="pos-num" data-label="Liều mỗi phân liều" required></div>
          <div class="field"><label>Thời gian xạ $T$ (ngày):</label><input type="number" step="any" name="total_time" value="{total_time}" min="0.01" data-validate="pos-num" data-label="Thời gian xạ T" required></div>
        </div>

        <div class="boost-toggle-row">
          <label class="boost-toggle-label">
            <input type="checkbox" name="use_boost" id="m2UseBoost" value="1" {boost_checked_attr}>
            <span>Thêm pha tăng cường (Boost) — dùng cho phác đồ 2 pha (vd: RTOG: AFX-C)</span>
          </label>
        </div>

        <div class="{boost_panel_cls}" id="m2BoostPanel">
          <div class="grid-2">
            <div class="field"><label>Số phân liều pha tăng cường ($n_2$):</label><input type="number" name="n2" id="m2N2Input" value="{n2}" min="1" step="1" {'data-validate="pos-int" required' if use_boost else ''} data-label="Số phân liều Boost (n2)"></div>
            <div class="field"><label>Liều mỗi phân liều pha tăng cường $d_2$ (Gy):</label><input type="number" step="any" name="d2" id="m2D2Input" value="{d2}" min="0.01" {'data-validate="pos-num" required' if use_boost else ''} data-label="Liều mỗi phân liều Boost (d2)"></div>
          </div>
        </div>
      </div>

      <div class="tissue-selector-bar">
        <span class="tissue-selector-label">Chọn nhóm mô cần tính:</span>
        <div class="tissue-pills">
          <button type="button" class="tissue-pill {'active' if tissue_mode == 'tumor' else ''}" data-tissue="tumor">Mô bướu</button>
          <button type="button" class="tissue-pill {'active' if tissue_mode == 'early' else ''}" data-tissue="early">Mô lành sớm</button>
          <button type="button" class="tissue-pill {'active' if tissue_mode == 'late' else ''}" data-tissue="late">Mô lành muộn</button>
          <button type="button" class="tissue-pill {'active' if tissue_mode == 'all' else ''}" data-tissue="all">Cả ba</button>
        </div>
      </div>

      <div class="{'grid-3' if tissue_mode == 'all' else 'tissue-grid-single'}" id="tissuePanelsGrid">
        <div class="sub-panel tissue-panel {'' if tissue_mode in ('tumor', 'all') else 'is-hidden'}" data-tissue-panel="tumor">
          <h4>1. Mô bướu</h4>
          <div class="field"><label>$\\alpha/\\beta$ (Gy):</label><input type="number" step="any" name="t_ab" value="{t_ab}" data-validate="pos-num" data-label="Tỷ số α/β Mô bướu" required></div>
          <div class="field"><label>Thời gian trì hoãn $T_k$ (ngày):</label><input type="number" step="any" name="t_tk" value="{t_tk}" data-validate="non-neg" data-label="Thời gian trì hoãn Tk" required></div>
          <div class="field"><label>Hệ số tái sinh $K$ (Gy/ngày):</label><input type="number" step="any" name="t_k" value="{t_k}" data-validate="non-neg" data-label="Hệ số tái sinh K" required></div>
          <div class="field"><label>$D_{{\\text{{prolif}}}}$ (Gy/ngày, tùy chọn):</label><input type="number" step="any" name="t_dp" value="{t_dp}" data-validate="non-neg" data-label="D_prolif" required></div>
        </div>

        <div class="sub-panel tissue-panel {'' if tissue_mode in ('early', 'all') else 'is-hidden'}" data-tissue-panel="early">
          <h4>2. Mô lành đáp ứng sớm</h4>
          <div class="field"><label>$\\alpha/\\beta$ (Gy):</label><input type="number" step="any" name="e_ab" value="{e_ab}" data-validate="pos-num" data-label="Tỷ số α/β Mô lành sớm" required></div>
          <div class="field"><label>Thời gian trì hoãn $T_k$ (ngày):</label><input type="number" step="any" name="e_tk" value="{e_tk}" data-validate="non-neg" data-label="Thời gian trì hoãn Tk" required></div>
          <div class="field"><label>Hệ số tái sinh $K$ (Gy/ngày):</label><input type="number" step="any" name="e_k" value="{e_k}" data-validate="non-neg" data-label="Hệ số tái sinh K" required></div>
          <div class="field"><label>$D_{{\\text{{prolif}}}}$ (Gy/ngày, tùy chọn):</label><input type="number" step="any" name="e_dp" value="{e_dp}" data-validate="non-neg" data-label="D_prolif" required></div>
        </div>

        <div class="sub-panel tissue-panel {'' if tissue_mode in ('late', 'all') else 'is-hidden'}" data-tissue-panel="late">
          <h4>3. Mô lành đáp ứng muộn</h4>
          <div class="field"><label>$\\alpha/\\beta$ (Gy):</label><input type="number" step="any" name="l_ab" value="{l_ab}" data-validate="pos-num" data-label="Tỷ số α/β Mô lành muộn" required></div>
          <div class="field"><label>Thời gian trì hoãn $T_k$ (ngày):</label><input type="number" step="any" name="l_tk" value="{l_tk}" data-validate="non-neg" data-label="Thời gian trì hoãn Tk" required></div>
          <div class="field"><label>Hệ số tái sinh $K$ (Gy/ngày):</label><input type="number" step="any" name="l_k" value="{l_k}" data-validate="non-neg" data-label="Hệ số tái sinh K" required></div>
          <div class="field"><label>$D_{{\\text{{prolif}}}}$ (Gy/ngày, tùy chọn):</label><input type="number" step="any" name="l_dp" value="{l_dp}" data-validate="non-neg" data-label="D_prolif" required></div>
        </div>
      </div>

      <div class="btn-row">
        <button type="submit" class="btn-primary">Tính BED có tái sinh</button>
        <a href="/module2?reset=1" class="btn-secondary">Nạp lại ví dụ lớp (60 Gy/30F, T=39)</a>
      </div>
      <div class="form-error-banner" role="alert"><span class="form-error-dot">!</span><span>Vui lòng kiểm tra lại các thông số đầu vào.</span></div>
    </form>
    <script>
      document.addEventListener("DOMContentLoaded", function() {{
        var bar = document.getElementById('m2PresetBar');
        var form = document.getElementById('m2Form');
        var meaning = document.getElementById('m2PresetMeaning');
        var boostChk = document.getElementById('m2UseBoost');
        var boostPanel = document.getElementById('m2BoostPanel');
        var n2Input = document.getElementById('m2N2Input');
        var d2Input = document.getElementById('m2D2Input');

        function syncBoostUI() {{
          if (!boostChk || !boostPanel) return;
          var on = !!boostChk.checked;
          boostPanel.classList.toggle('is-visible', on);
          if (n2Input) {{
            if (on) {{ n2Input.setAttribute('data-validate', 'pos-int'); n2Input.setAttribute('required', 'required'); }}
            else {{ n2Input.removeAttribute('data-validate'); n2Input.removeAttribute('required'); }}
          }}
          if (d2Input) {{
            if (on) {{ d2Input.setAttribute('data-validate', 'pos-num'); d2Input.setAttribute('required', 'required'); }}
            else {{ d2Input.removeAttribute('data-validate'); d2Input.removeAttribute('required'); }}
          }}
        }}

        if (boostChk) {{
          boostChk.addEventListener('change', syncBoostUI);
          syncBoostUI();
        }}

        if (bar && form) {{
          var nInput = form.querySelector('input[name="n"]');
          var dInput = form.querySelector('input[name="d"]');
          var tInput = form.querySelector('input[name="total_time"]');
          var pills = bar.querySelectorAll('.preset-pill');
          pills.forEach(function(btn) {{
            btn.addEventListener('click', function() {{
              pills.forEach(function(p) {{ p.classList.remove('active'); }});
              btn.classList.add('active');
              if (nInput) nInput.value = btn.getAttribute('data-n') || '';
              if (dInput) dInput.value = btn.getAttribute('data-d') || '';
              if (tInput) tInput.value = btn.getAttribute('data-time') || '';
              var isBoost = btn.getAttribute('data-boost') === '1';
              if (boostChk) {{
                boostChk.checked = isBoost;
                syncBoostUI();
              }}
              if (isBoost) {{
                if (n2Input && btn.getAttribute('data-n2')) n2Input.value = btn.getAttribute('data-n2');
                if (d2Input && btn.getAttribute('data-d2')) d2Input.value = btn.getAttribute('data-d2');
              }}
              [nInput, dInput, tInput, n2Input, d2Input].forEach(function(inp) {{
                if (inp) inp.dispatchEvent(new Event('input', {{ bubbles: true }}));
              }});
              if (meaning) {{
                meaning.innerHTML = btn.getAttribute('data-desc') || '';
                meaning.classList.add('is-visible');
              }}
            }});
          }});
        }}
      }});
    </script>
    {detail_html}
    """
    return render_template_string(BASE_HTML, content=_normalize_math_html(content), active_page="m2")


@app.route("/module3", methods=["GET", "POST"])
def module3():
    n1, d1, d2, ab = 25, 2.0, 3.0, 4.5
    use_time = False
    t1, t2, tk, k_val = 47.0, 12.0, 28.0, 0.9
    res = None
    error_msg = None

    if request.method == "POST":
        try:
            raw_n1 = request.form.get("n1", "").strip()
            if not raw_n1 or float(raw_n1) <= 0 or not float(raw_n1).is_integer():
                raise ValueError("Số phân liều gốc (n1) phải là số nguyên dương.")
            n1 = int(float(raw_n1))
            d1 = float(request.form["d1"])
            d2 = float(request.form["d2"])
            ab = float(request.form["ab"])
            if d1 <= 0 or d2 <= 0 or ab <= 0:
                raise ValueError("Tất cả thông số đầu vào phải là số dương (> 0).")

            use_time = request.form.get("use_time") == "1"
            if use_time:
                t1 = float(request.form.get("t1", "47"))
                t2 = float(request.form.get("t2", "12"))
                tk = float(request.form.get("tk", "28"))
                k_val = float(request.form.get("k_val", "0.9"))
                if t1 <= 0 or t2 <= 0 or tk < 0 or k_val < 0:
                    raise ValueError("Thời gian T1, T2 phải > 0; Tk và K phải >= 0.")
                bed1_0 = n1 * d1 * (1.0 + d1 / ab)
                loss1 = k_val * max(0.0, t1 - tk)
                bed1_eff = max(0.0, bed1_0 - loss1)
                loss2 = k_val * max(0.0, t2 - tk)
                d2_unit = d2 * (1.0 + d2 / ab)
                n2_exact = (bed1_eff + loss2) / d2_unit
                n2_floor = max(1, math.floor(n2_exact))
                n2_ceil = max(1, math.ceil(n2_exact))
                bed2_floor = n2_floor * d2_unit - loss2
                bed2_ceil = n2_ceil * d2_unit - loss2
                res = {
                    "bed1": bed1_eff,
                    "bed1_0": bed1_0,
                    "loss1": loss1,
                    "loss2": loss2,
                    "d2": d2,
                    "n2_exact": n2_exact,
                    "n2_floor": n2_floor,
                    "n2_ceil": n2_ceil,
                    "bed2_floor": bed2_floor,
                    "bed2_ceil": bed2_ceil,
                }
            else:
                for fname, default_v in (("t1", 47.0), ("t2", 12.0), ("tk", 28.0), ("k_val", 0.9)):
                    raw_v = request.form.get(fname, "").strip()
                    if raw_v:
                        try:
                            val = float(raw_v)
                            if fname == "t1":
                                t1 = val
                            elif fname == "t2":
                                t2 = val
                            elif fname == "tk":
                                tk = val
                            elif fname == "k_val":
                                k_val = val
                        except ValueError:
                            pass
                res = convert_regimen(n1, d1, d2, ab)
        except (ValueError, KeyError, ZeroDivisionError) as exc:
            error_msg = str(exc)

    detail_html = ""
    if error_msg:
        detail_html = f'<div class="error-box"><strong>Lỗi dữ liệu:</strong> {error_msg}</div>'
    elif res:
        diff_floor = res["bed2_floor"] - res["bed1"]
        diff_ceil = res["bed2_ceil"] - res["bed1"]

        bed1_late = n1 * d1 * (1.0 + d1 / 3.0)
        bed2_late_floor = res["n2_floor"] * res["d2"] * (1.0 + res["d2"] / 3.0)
        bed2_late_ceil = res["n2_ceil"] * res["d2"] * (1.0 + res["d2"] / 3.0)
        late_diff_floor = bed2_late_floor - bed1_late
        late_diff_ceil = bed2_late_ceil - bed1_late

        if d2 > d1 + 1e-9 and (bed2_late_floor > bed1_late + 1e-6 or bed2_late_ceil > bed1_late + 1e-6):
            late_warn_html = (
                f'<div class="clinical-note clinical-note-warn">'
                f'⚠️ <strong>Cảnh báo độc tính mô lành muộn ($\\alpha/\\beta = 3\\text{{ Gy}}$):</strong> '
                f'Khi tăng cỡ liều mỗi phân liều ($d_2 = {d2:g} > d_1 = {d1:g}\\text{{ Gy}}$), dù giữ nguyên $\\text{{BED}}$ mục tiêu, '
                f'$\\text{{BED}}_{{\\text{{muộn}}}}$ tăng từ {bed1_late:.2f} Gy (gốc) lên {bed2_late_floor:.2f} Gy (làm tròn xuống) / {bed2_late_ceil:.2f} Gy (làm tròn lên).'
                f'</div>'
            )
        elif d2 < d1 - 1e-9:
            late_warn_html = (
                f'<div class="clinical-note clinical-note-good">'
                f'✅ <strong>Bảo vệ mô lành đáp ứng muộn ($\\alpha/\\beta = 3\\text{{ Gy}}$):</strong> '
                f'Khi giảm cỡ liều ($d_2 = {d2:g} < d_1 = {d1:g}\\text{{ Gy}}$), $\\text{{BED}}_{{\\text{{muộn}}}}$ giảm từ {bed1_late:.2f} Gy (gốc) xuống '
                f'{bed2_late_floor:.2f} Gy (làm tròn xuống) / {bed2_late_ceil:.2f} Gy (làm tròn lên).'
                f'</div>'
            )
        else:
            late_warn_html = ""

        if use_time:
            calc_steps_html = f"""
              <li>
                <strong>BED hiệu chỉnh thời gian phác đồ gốc ($T_1 = {t1:g}$ ngày, $T_k = {tk:g}$ ngày, $K = {k_val:g}$ Gy/ngày):</strong><br>
                <span class="math-pill">$\\text{{BED}}_1 = {n1} \\times {d1:g}\\left(1 + \\dfrac{{{d1:g}}}{{{ab:g}}}\\right) - {res['loss1']:.4f} = {res['bed1']:.4f}\\text{{ Gy}}$</span>
              </li>
              <li>
                <strong>Số phân liều lý thuyết $n_2$ có hiệu chỉnh thời gian ($T_2 = {t2:g}$ ngày):</strong><br>
                <span class="math-pill">$n_2 = \\dfrac{{\\text{{BED}}_1 + K \\times \\max(0, T_2 - T_k)}}{{d_2\\left(1 + \\dfrac{{d_2}}{{\\alpha/\\beta}}\\right)}} = \\dfrac{{{res['bed1']:.4f} + {res['loss2']:.4f}}}{{{res['d2']:g}\\left(1 + \\dfrac{{{res['d2']:g}}}{{{ab:g}}}\\right)}} = {res['n2_exact']:.4f}\\text{{ phân liều}}$</span>
              </li>
            """
        else:
            calc_steps_html = f"""
              <li>
                <strong>BED phác đồ gốc:</strong><br>
                <span class="math-pill">$\\text{{BED}}_1 = {n1} \\times {d1:g} \\left(1 + \\dfrac{{{d1:g}}}{{{ab:g}}}\\right) = {res['bed1']:.4f}\\text{{ Gy}}$</span>
              </li>
              <li>
                <strong>Số phân liều lý thuyết $n_2$ (từ $\\text{{BED}}_2 = \\text{{BED}}_1$):</strong><br>
                <span class="math-pill">$n_2 = \\dfrac{{\\text{{BED}}_1}}{{d_2\\left(1 + \\dfrac{{d_2}}{{\\alpha/\\beta}}\\right)}} = \\dfrac{{{res['bed1']:.4f}}}{{{res['d2']:g}\\left(1 + \\dfrac{{{res['d2']:g}}}{{{ab:g}}}\\right)}} = {res['n2_exact']:.4f}\\text{{ phân liều}}$</span>
              </li>
            """

        detail_html = f"""
        <div class="result-section">
          <div class="kpi-grid">
            <div class="kpi">
              <div class="kpi-label">BED phác đồ gốc</div>
              <div class="kpi-value">{res['bed1']:.2f} Gy</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">Số phân liều lý thuyết <span class="var-paren">(<em>n</em><sub>2</sub>)</span></div>
              <div class="kpi-value">{res['n2_exact']:.2f} F</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">Phương án làm tròn xuống</div>
              <div class="kpi-value">{res['n2_floor']} phân liều</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">Phương án làm tròn lên</div>
              <div class="kpi-value">{res['n2_ceil']} phân liều</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">Chênh lệch BED khi làm tròn</div>
              <div class="kpi-value" data-no-count="true" style="font-size:1.12rem;line-height:1.35;">{diff_floor:+.2f} Gy / {diff_ceil:+.2f} Gy</div>
            </div>
          </div>

          <table>
            <tr>
              <th>Phương án làm tròn số phân liều</th>
              <th>Số phân liều ($n_2$)</th>
              <th>Tổng liều mới ($n_2 \\times d_2$)</th>
              <th>$\\text{{BED}}_2$ thực tế (Gy)</th>
              <th>Chênh lệch so với $\\text{{BED}}_1$</th>
              <th>Độc tính mô lành muộn ($\\alpha/\\beta=3$, gốc: {bed1_late:.2f} Gy)</th>
            </tr>
            <tr>
              <td>Làm tròn xuống</td>
              <td><strong>{res['n2_floor']} phân liều</strong></td>
              <td>{res['n2_floor'] * res['d2']:.2f} Gy</td>
              <td>{res['bed2_floor']:.4f} Gy</td>
              <td>{diff_floor:+.4f} Gy</td>
              <td><strong>{bed2_late_floor:.2f} Gy</strong> ({late_diff_floor:+.2f} Gy)</td>
            </tr>
            <tr>
              <td>Làm tròn lên</td>
              <td><strong>{res['n2_ceil']} phân liều</strong></td>
              <td>{res['n2_ceil'] * res['d2']:.2f} Gy</td>
              <td>{res['bed2_ceil']:.4f} Gy</td>
              <td>{diff_ceil:+.4f} Gy</td>
              <td><strong>{bed2_late_ceil:.2f} Gy</strong> ({late_diff_ceil:+.2f} Gy)</td>
            </tr>
          </table>

          {late_warn_html}

          <div class="formula-box">
            <h4>Quá trình tính toán</h4>
            <ul>
              {calc_steps_html}
            </ul>
          </div>

          <!-- ĐỒ THỊ: Đường cong Đẳng hiệu quả (Iso-effect Curve) -->
          <div class="chart-box">
            <h4>Đường cong Đẳng hiệu quả (Iso-effect): Tổng liều D theo liều mỗi phân liều d</h4>
            <p class="chart-sub">Mọi điểm trên đường cong đều cho cùng $\\text{{BED}} = {res['bed1']:.2f}\\text{{ Gy}}$ (với $\\alpha/\\beta = {ab:g}\\text{{ Gy}}$). Khi tăng $d$, tổng liều $D$ cần thiết giảm xuống.</p>
            <div class="chart-canvas-wrap">
              <canvas id="chartM3"></canvas>
            </div>
          </div>
          <script>
            document.addEventListener("DOMContentLoaded", function() {{
              const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
              const textColor = isDark ? '#dfe6f7' : '#18233d';
              const gridColor = isDark ? '#1e2a52' : '#e2e8f4';

              const bed1 = {res['bed1']:.6f};
              const abVal = {ab:.6f};
              const d1Val = {d1:.6f};
              const D1Val = {n1 * d1:.6f};
              const d2Val = {res['d2']:.6f};
              const D2Floor = {res['n2_floor'] * res['d2']:.6f};
              const D2Ceil = {res['n2_ceil'] * res['d2']:.6f};

              const minD = Math.max(0.5, Math.min(1.0, d1Val - 0.5, d2Val - 0.5));
              const maxD = Math.max(6.0, d1Val + 1.5, d2Val + 1.5);
              const isoPts = [];
              for (let dv = minD; dv <= maxD + 0.001; dv += 0.2) {{
                const Dval = bed1 / (1 + dv / abVal);
                isoPts.push({{ x: Number(dv.toFixed(2)), y: Dval }});
              }}

              new Chart(document.getElementById('chartM3'), {{
                  type: 'line',
                  data: {{
                      datasets: [
                          {{
                              label: 'Đường đẳng hiệu quả (BED = {res['bed1']:.2f} Gy)',
                              data: isoPts,
                              borderColor: '#0284c7',
                              backgroundColor: 'rgba(2, 132, 199, 0.10)',
                              borderWidth: 2.6,
                              pointRadius: 0,
                              pointStyle: 'line',
                              tension: 0.25,
                              fill: true
                          }},
                          {{
                              label: 'Phác đồ gốc ({n1}×{d1:g} Gy = {n1 * d1:.1f} Gy)',
                              data: [{{ x: d1Val, y: D1Val }}],
                              borderColor: '#2f5bff',
                              backgroundColor: '#2f5bff',
                              pointRadius: 4.5,
                              pointHoverRadius: 6.5,
                              pointStyle: 'circle',
                              showLine: false
                          }},
                          {{
                              label: 'Làm tròn xuống ({res['n2_floor']}×{res['d2']:g} Gy = {res['n2_floor'] * res['d2']:.1f} Gy)',
                              data: [{{ x: d2Val, y: D2Floor }}],
                              borderColor: '#f5a524',
                              backgroundColor: '#f5a524',
                              pointRadius: 4.5,
                              pointHoverRadius: 6.5,
                              pointStyle: 'circle',
                              showLine: false
                          }},
                          {{
                              label: 'Làm tròn lên ({res['n2_ceil']}×{res['d2']:g} Gy = {res['n2_ceil'] * res['d2']:.1f} Gy)',
                              data: [{{ x: d2Val, y: D2Ceil }}],
                              borderColor: '#10b981',
                              backgroundColor: '#10b981',
                              pointRadius: 4.5,
                              pointHoverRadius: 6.5,
                              pointStyle: 'circle',
                              showLine: false
                          }}
                      ]
                  }},
                  options: {{
                      responsive: true,
                      maintainAspectRatio: false,
                      plugins: {{
                          legend: {{
                              position: 'top',
                              labels: {{
                                  usePointStyle: true,
                                  boxWidth: 24,
                                  boxHeight: 6,
                                  padding: 16,
                                  color: textColor,
                                  font: {{ family: 'Be Vietnam Pro', weight: '600' }}
                              }}
                          }},
                          tooltip: {{ callbacks: {{ label: function(ctx) {{ return ctx.dataset.label + ': D = ' + ctx.parsed.y.toFixed(2) + ' Gy tại d = ' + ctx.parsed.x + ' Gy'; }} }} }}
                      }},
                      scales: {{
                          x: {{ type: 'linear', min: minD, max: maxD, title: {{ display: true, text: 'Liều mỗi phân liều d (Gy)', color: textColor, font: {{ family: 'Be Vietnam Pro', weight: '600' }} }}, grid: {{ color: gridColor }}, ticks: {{ color: textColor, font: {{ family: 'Be Vietnam Pro' }} }} }},
                          y: {{ beginAtZero: false, title: {{ display: true, text: 'Tổng liều vật lý D (Gy)', color: textColor, font: {{ family: 'Be Vietnam Pro', weight: '600' }} }}, grid: {{ color: gridColor }}, ticks: {{ color: textColor, font: {{ family: 'Be Vietnam Pro' }} }} }}
                      }}
                  }}
              }});
            }});
          </script>

          <div class="note">
            <strong>Diễn giải học thuật:</strong> Số phân liều $n_2$ phải là số nguyên nên khi làm tròn lên hoặc xuống cần tính lại $\\text{{BED}}_2$ thực tế và đối chiếu thêm độc tính trên mô lành <span class="nobr">($\\alpha/\\beta \\approx 3\\text{{ Gy}}$).</span>
          </div>
        </div>
        """

    time_checked_attr = "checked" if use_time else ""
    time_panel_cls = "boost-panel is-visible" if use_time else "boost-panel"

    content = f"""
    <div class="card-header">
      <h2>Chuyển đổi phác đồ điều trị</h2>
      <p class="subtitle">Ví dụ lớp: Chuyển $50\\text{{ Gy}} / 25\\text{{F}}$ ($d_1 = 2\\text{{ Gy}}$) sang $d_2 = 3\\text{{ Gy}}$ cho mô bướu vú ($\\alpha/\\beta = 4{{,}}5\\text{{ Gy}}$) $\\rightarrow n_2 \\approx 14{{,}}44$ (làm tròn $14$ phân liều)</p>
    </div>

    <div class="preset-regimen-bar" id="m3PresetBar">
      <div class="preset-regimen-head">
        <span class="preset-regimen-label">Chọn nhanh phác đồ mẫu:</span>
        <div class="preset-pills">
          <button type="button" class="preset-pill" data-n1="25" data-d1="2.0" data-d2="3.0" data-ab="4.5" data-desc="<strong>Ví dụ lớp (Vú):</strong> $n_1 = 25, d_1 = 2.0\\text{{ Gy}} \\rightarrow d_2 = 3.0\\text{{ Gy}}$ ($\\alpha/\\beta = 4.5\\text{{ Gy}}$).">Ví dụ lớp (Vú)</button>
          <button type="button" class="preset-pill" data-n1="35" data-d1="2.0" data-d2="1.5" data-ab="10" data-desc="<strong>Chuẩn → CHART:</strong> $n_1 = 35, d_1 = 2.0\\text{{ Gy}} \\rightarrow d_2 = 1.5\\text{{ Gy}}$ ($\\alpha/\\beta = 10\\text{{ Gy}}$).">Chuẩn → CHART</button>
          <button type="button" class="preset-pill" data-n1="35" data-d1="2.0" data-d2="1.2" data-ab="10" data-desc="<strong>Chuẩn → RTOG HFX:</strong> $n_1 = 35, d_1 = 2.0\\text{{ Gy}} \\rightarrow d_2 = 1.2\\text{{ Gy}}$ ($\\alpha/\\beta = 10\\text{{ Gy}}$).">Chuẩn → RTOG HFX</button>
        </div>
      </div>
      <div class="preset-meaning" id="m3PresetMeaning"></div>
    </div>

    <form method="post" action="/module3" id="m3Form" novalidate>
      <div class="grid-2">
        <div class="sub-panel">
          <h4>Phác đồ chuẩn ban đầu (1)</h4>
          <div class="field"><label>Số phân liều $n_1$:</label><input type="number" name="n1" value="{n1}" min="1" step="1" data-validate="pos-int" data-label="Số phân liều gốc" required></div>
          <div class="field"><label>Liều mỗi phân liều $d_1$ (Gy):</label><input type="number" step="any" name="d1" value="{d1}" min="0.01" data-validate="pos-num" data-label="Liều mỗi phân liều gốc" required></div>
        </div>
        <div class="sub-panel">
          <h4>Phác đồ mục tiêu (2) & đặc tính mô</h4>
          <div class="field"><label>Liều mỗi phân liều mới $d_2$ (Gy):</label><input type="number" step="any" name="d2" value="{d2}" min="0.01" data-validate="pos-num" data-label="Liều mỗi phân liều mới" required></div>
          <div class="field"><label>Tỷ số $\\alpha/\\beta$ của mô duy trì BED (Gy):</label><input type="number" step="any" name="ab" value="{ab}" min="0.01" data-validate="pos-num" data-label="Tỷ số α/β" required></div>
        </div>
      </div>

      <div class="sub-panel" style="margin-top:16px;">
        <div class="boost-toggle-row" style="margin-top:0;padding-top:0;border-top:none;">
          <label class="boost-toggle-label">
            <input type="checkbox" name="use_time" id="m3UseTime" value="1" {time_checked_attr}>
            <span>+ Hiệu chỉnh theo thời gian điều trị $T_1, T_2$ (tùy chọn mở rộng)</span>
          </label>
        </div>
        <div class="{time_panel_cls}" id="m3TimePanel">
          <div class="grid-2">
            <div class="field"><label>Thời gian xạ phác đồ gốc $T_1$ (ngày):</label><input type="number" step="any" name="t1" id="m3T1Input" value="{t1}" min="0.01" {'data-validate="pos-num" required' if use_time else ''} data-label="Thời gian xạ T1"></div>
            <div class="field"><label>Thời gian xạ phác đồ mới $T_2$ (ngày):</label><input type="number" step="any" name="t2" id="m3T2Input" value="{t2}" min="0.01" {'data-validate="pos-num" required' if use_time else ''} data-label="Thời gian xạ T2"></div>
            <div class="field"><label>Thời gian trì hoãn $T_k$ (ngày):</label><input type="number" step="any" name="tk" id="m3TkInput" value="{tk}" min="0" {'data-validate="non-neg" required' if use_time else ''} data-label="Thời gian trì hoãn Tk"></div>
            <div class="field"><label>Hệ số tái sinh $K$ (Gy/ngày):</label><input type="number" step="any" name="k_val" id="m3KInput" value="{k_val}" min="0" {'data-validate="non-neg" required' if use_time else ''} data-label="Hệ số tái sinh K"></div>
          </div>
        </div>
      </div>

      <div class="btn-row">
        <button type="submit" class="btn-primary">Chuyển đổi phác đồ</button>
        <a href="/module3?reset=1" class="btn-secondary">Nạp lại ví dụ lớp (50 Gy/25F → 3 Gy)</a>
      </div>
      <div class="form-error-banner" role="alert"><span class="form-error-dot">!</span><span>Vui lòng kiểm tra lại các thông số đầu vào.</span></div>
    </form>
    <script>
      document.addEventListener("DOMContentLoaded", function() {{
        var bar = document.getElementById('m3PresetBar');
        var form = document.getElementById('m3Form');
        var meaning = document.getElementById('m3PresetMeaning');
        var timeChk = document.getElementById('m3UseTime');
        var timePanel = document.getElementById('m3TimePanel');
        var timeInputs = [
          document.getElementById('m3T1Input'),
          document.getElementById('m3T2Input'),
          document.getElementById('m3TkInput'),
          document.getElementById('m3KInput')
        ];

        function syncTimeUI() {{
          if (!timeChk || !timePanel) return;
          var on = !!timeChk.checked;
          timePanel.classList.toggle('is-visible', on);
          timeInputs.forEach(function(inp, idx) {{
            if (!inp) return;
            if (on) {{
              inp.setAttribute('data-validate', idx < 2 ? 'pos-num' : 'non-neg');
              inp.setAttribute('required', 'required');
            }} else {{
              inp.removeAttribute('data-validate');
              inp.removeAttribute('required');
            }}
          }});
        }}

        if (timeChk) {{
          timeChk.addEventListener('change', syncTimeUI);
          syncTimeUI();
        }}

        if (bar && form) {{
          var n1Input = form.querySelector('input[name="n1"]');
          var d1Input = form.querySelector('input[name="d1"]');
          var d2Input = form.querySelector('input[name="d2"]');
          var abInput = form.querySelector('input[name="ab"]');
          var pills = bar.querySelectorAll('.preset-pill');
          pills.forEach(function(btn) {{
            btn.addEventListener('click', function() {{
              pills.forEach(function(p) {{ p.classList.remove('active'); }});
              btn.classList.add('active');
              if (n1Input) n1Input.value = btn.getAttribute('data-n1') || '';
              if (d1Input) d1Input.value = btn.getAttribute('data-d1') || '';
              if (d2Input) d2Input.value = btn.getAttribute('data-d2') || '';
              if (abInput) abInput.value = btn.getAttribute('data-ab') || '';
              [n1Input, d1Input, d2Input, abInput].forEach(function(inp) {{
                if (inp) inp.dispatchEvent(new Event('input', {{ bubbles: true }}));
              }});
              if (meaning) {{
                meaning.innerHTML = btn.getAttribute('data-desc') || '';
                meaning.classList.add('is-visible');
              }}
            }});
          }});
        }}
      }});
    </script>
    {detail_html}
    """
    return render_template_string(BASE_HTML, content=_normalize_math_html(content), active_page="m3")


@app.route("/module4", methods=["GET", "POST"])
def module4():
    n_p, d_p, n_e, d_e, ab = 30, 1.8, 5, 2.0, 10.0
    res = None
    error_msg = None

    if request.method == "POST":
        try:
            raw_np = request.form.get("n_p", "").strip()
            raw_ne = request.form.get("n_e", "").strip()
            if not raw_np or float(raw_np) <= 0 or not float(raw_np).is_integer():
                raise ValueError("Số phân liều kế hoạch (n_p) phải là số nguyên dương.")
            if not raw_ne or float(raw_ne) <= 0 or not float(raw_ne).is_integer():
                raise ValueError("Số phân liều xạ sai (n_e) phải là số nguyên dương.")
            n_p = int(float(raw_np))
            d_p = float(request.form["d_p"])
            n_e = int(float(raw_ne))
            d_e = float(request.form["d_e"])
            ab = float(request.form["ab"])
            if d_p <= 0 or d_e <= 0 or ab <= 0:
                raise ValueError("Tất cả thông số đầu vào phải là số dương (> 0).")
            res = repair_schedule(n_p, d_p, n_e, d_e, ab)
        except (ValueError, KeyError, ZeroDivisionError) as exc:
            error_msg = str(exc)

    detail_html = ""
    if error_msg:
        detail_html = f'<div class="error-box"><strong>Lỗi dữ liệu:</strong> {error_msg}</div>'
    elif res:
        bed_diff = res["bed_actual_after_repair"] - res["bed_plan"]
        bed3_plan = res["n_p"] * res["d_p"] * (1.0 + res["d_p"] / 3.0)
        bed3_after = (
            res["n_e"] * res["d_e"] * (1.0 + res["d_e"] / 3.0)
            + res["n_c_round"] * res["d_c"] * (1.0 + res["d_c"] / 3.0)
        )
        bed3_diff = bed3_after - bed3_plan

        detail_html = f"""
        <div class="result-section">
          <div class="kpi-grid">
            <div class="kpi">
              <div class="kpi-label">Tổng liều kế hoạch <span class="var-paren">(<em>D</em><sub>p</sub>)</span></div>
              <div class="kpi-value">{res['d_p_total']:.2f} Gy</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">Tổng liều còn lại <span class="var-paren">(<em>D</em><sub>c</sub>)</span></div>
              <div class="kpi-value">{res['d_c_total']:.2f} Gy</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">Mức phân liều mới <span class="var-paren">(<em>d</em><sub>c</sub>)</span></div>
              <div class="kpi-value">{res['d_c']:.4f} Gy</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">Số phân liều hiệu chỉnh <span class="var-paren">(<em>n</em><sub>c</sub>)</span></div>
              <div class="kpi-value">{res['n_c_round']} F ({res['n_c_exact']:.2f})</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">Độ lệch BED sau hiệu chỉnh</div>
              <div class="kpi-value">{bed_diff:+.4f} Gy</div>
            </div>
          </div>

          <table>
            <tr>
              <th>Giai đoạn điều trị</th>
              <th>Số phân liều ($n$)</th>
              <th>Liều / phân liều ($d$)</th>
              <th>Tổng liều ($D$)</th>
            </tr>
            <tr>
              <td>Kế hoạch ban đầu ($p$)</td>
              <td>{res['n_p']}</td>
              <td>{res['d_p']:.4f} Gy</td>
              <td>{res['d_p_total']:.2f} Gy</td>
            </tr>
            <tr>
              <td>Phần đã xạ sai ($e$)</td>
              <td>{res['n_e']}</td>
              <td>{res['d_e']:.4f} Gy</td>
              <td>{res['d_e_total']:.2f} Gy</td>
            </tr>
            <tr>
              <td>Phần hiệu chỉnh còn lại ($c$)</td>
              <td><strong>{res['n_c_round']}</strong> (lý thuyết {res['n_c_exact']:.2f})</td>
              <td><strong>{res['d_c']:.4f} Gy</strong></td>
              <td><strong>{res['d_c_total']:.2f} Gy</strong></td>
            </tr>
          </table>

          <div class="formula-box">
            <h4>Quá trình tính toán</h4>
            <ul>
              <li>
                <strong>Tổng liều còn lại $D_c$:</strong><br>
                <span class="math-pill">$D_c = D_p - D_e = {res['d_p_total']:.2f} - {res['d_e_total']:.2f} = {res['d_c_total']:.2f}\\text{{ Gy}}$</span>
              </li>
              <li>
                <strong>Liều hiệu chỉnh $d_c$ và số phân liều $n_c$:</strong><br>
                <span class="math-pill">$d_c = \\dfrac{{D_p \\times d_p - D_e \\times d_e}}{{D_p - D_e}} = \\dfrac{{{res['d_p_total']:.2f} \\times {res['d_p']:g} - {res['d_e_total']:.2f} \\times {res['d_e']:g}}}{{{res['d_p_total']:.2f} - {res['d_e_total']:.2f}}} = {res['d_c']:.4f}\\text{{ Gy}} \\quad ; \\quad n_c = \\dfrac{{D_c}}{{d_c}} = \\dfrac{{{res['d_c_total']:.2f}}}{{{res['d_c']:.4f}}} = {res['n_c_exact']:.2f} \\approx {res['n_c_round']}\\text{{ phân liều}}$</span>
              </li>
              <li>
                <strong>Đối chiếu BED ($\\alpha/\\beta = {ab:g}\\text{{ Gy}}$):</strong>
                $\\text{{BED}}_{{\\text{{kế hoạch}}}} = {res['bed_plan']:.4f}\\text{{ Gy}}$ &nbsp;|&nbsp;
                $\\text{{BED}}_{{\\text{{sau sửa}}}} = {res['bed_actual_after_repair']:.4f}\\text{{ Gy}}$ <span class="nobr">(chênh lệch ${bed_diff:+.4f}\\text{{ Gy}}$).</span>
              </li>
              <li>
                <strong>Đối chiếu mô lành đáp ứng muộn ($\\alpha/\\beta = 3\\text{{ Gy}}$):</strong>
                $\\text{{BED}}_{{\\text{{kế hoạch}}}} = {bed3_plan:.4f}\\text{{ Gy}}$ &nbsp;|&nbsp;
                $\\text{{BED}}_{{\\text{{sau sửa}}}} = {bed3_after:.4f}\\text{{ Gy}}$ <span class="nobr">(chênh lệch ${bed3_diff:+.4f}\\text{{ Gy}}$ — kiểm tra độ an toàn tủy sống/xương).</span>
              </li>
            </ul>
          </div>

          <!-- ĐỒ THỊ: Quỹ đạo tích lũy BED qua từng phân liều -->
          <div class="chart-box">
            <h4>Biểu đồ quỹ đạo tích lũy BED qua từng phân liều (Kế hoạch và Sau sửa sai)</h4>
            <p class="chart-sub">Hiển thị độ lệch BED trong {res['n_e']} phân liều xạ sai đầu tiên (màu cam) và quá trình điều chỉnh {res['n_c_round']} phân liều còn lại (màu xanh ngọc) để hội tụ về đúng BED mục tiêu.</p>
            <div class="chart-canvas-wrap">
              <canvas id="chartM4"></canvas>
            </div>
          </div>
          <script>
            document.addEventListener("DOMContentLoaded", function() {{
              const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
              const textColor = isDark ? '#dfe6f7' : '#18233d';
              const gridColor = isDark ? '#1e2a52' : '#e2e8f4';

              const np = {res['n_p']};
              const dp = {res['d_p']:.6f};
              const ne = {res['n_e']};
              const de = {res['d_e']:.6f};
              const nc = {res['n_c_round']};
              const dc = {res['d_c']:.6f};
              const abVal = {ab:.6f};

              const bedPerP = dp * (1 + dp / abVal);
              const bedPerE = de * (1 + de / abVal);
              const bedPerC = dc * (1 + dc / abVal);

              const maxF = Math.max(np, ne + nc);
              const planPts = [];
              for (let i = 0; i <= np; i++) {{
                planPts.push({{ x: i, y: i * bedPerP }});
              }}

              const errPts = [];
              for (let i = 0; i <= ne; i++) {{
                errPts.push({{ x: i, y: i * bedPerE }});
              }}

              const corrPts = [];
              const bedAtErrEnd = ne * bedPerE;
              for (let j = 0; j <= nc; j++) {{
                corrPts.push({{ x: ne + j, y: bedAtErrEnd + j * bedPerC }});
              }}

              new Chart(document.getElementById('chartM4'), {{
                  type: 'line',
                  data: {{
                      datasets: [
                          {{
                              label: 'Kế hoạch ban đầu ({res['n_p']}×{res['d_p']:g} Gy)',
                              data: planPts,
                              borderColor: 'rgba(47, 91, 255, 0.85)',
                              borderDash: [6, 5],
                              borderWidth: 2.2,
                              pointRadius: 0,
                              pointStyle: 'line',
                              fill: false
                          }},
                          {{
                              label: 'Giai đoạn xạ sai ({res['n_e']}×{res['d_e']:g} Gy)',
                              data: errPts,
                              borderColor: '#f59e0b',
                              backgroundColor: 'rgba(245, 158, 11, 0.14)',
                              borderWidth: 2.6,
                              pointRadius: 2.5,
                              pointHoverRadius: 5,
                              pointStyle: 'line',
                              fill: false
                          }},
                          {{
                              label: 'Giai đoạn hiệu chỉnh ({res['n_c_round']}×{res['d_c']:.2f} Gy)',
                              data: corrPts,
                              borderColor: '#10b981',
                              backgroundColor: 'rgba(16, 185, 129, 0.12)',
                              borderWidth: 2.6,
                              pointRadius: 2,
                              pointHoverRadius: 4.5,
                              pointStyle: 'line',
                              fill: false
                          }}
                      ]
                  }},
                  options: {{
                      responsive: true,
                      maintainAspectRatio: false,
                      plugins: {{
                          legend: {{
                              position: 'top',
                              labels: {{
                                  usePointStyle: true,
                                  boxWidth: 24,
                                  boxHeight: 6,
                                  padding: 16,
                                  color: textColor,
                                  font: {{ family: 'Be Vietnam Pro', weight: '600' }}
                              }}
                          }},
                          tooltip: {{ callbacks: {{ label: function(ctx) {{ return ctx.dataset.label + ': ' + ctx.parsed.y.toFixed(2) + ' Gy (Buổi ' + ctx.parsed.x + ')'; }} }} }}
                      }},
                      scales: {{
                          x: {{ type: 'linear', min: 0, max: maxF, title: {{ display: true, text: 'Thứ tự phân liều (buổi)', color: textColor, font: {{ family: 'Be Vietnam Pro', weight: '600' }} }}, grid: {{ color: gridColor }}, ticks: {{ stepSize: 5, color: textColor, font: {{ family: 'Be Vietnam Pro' }} }} }},
                          y: {{ beginAtZero: true, title: {{ display: true, text: 'BED tích lũy (Gy)', color: textColor, font: {{ family: 'Be Vietnam Pro', weight: '600' }} }}, grid: {{ color: gridColor }}, ticks: {{ color: textColor, font: {{ family: 'Be Vietnam Pro' }} }} }}
                      }}
                  }}
              }});
            }});
          </script>

          <div class="note">
            <strong>Diễn giải học thuật:</strong> Công thức này ưu tiên bảo toàn tổng liều vật lý $D_p$ và cân bằng $\\sum n_i d_i^2$, sau đó đối chiếu lại độ lệch BED thực tế.
          </div>
        </div>
        """

    content = f"""
    <div class="card-header">
      <h2>Sửa sai phân liều</h2>
      <p class="subtitle">Ví dụ lớp: Kế hoạch $30 \\times 1{{,}}8\\text{{ Gy}}$ <span class="nobr">($D_p = 54\\text{{ Gy}}$),</span> $5$ phân liều đầu xạ sai $2\\text{{ Gy}}$ ($D_e = 10\\text{{ Gy}}$) $\\rightarrow$ <span class="nobr">$d_c \\approx 1{{,}}7545\\text{{ Gy}}$,</span> $n_c \\approx 25{{,}}1$ (làm tròn $25$ phân liều, $d_c \\approx 1{{,}}76\\text{{ Gy}}$)</p>
    </div>

    <div class="preset-regimen-bar" id="m4PresetBar">
      <div class="preset-regimen-head">
        <span class="preset-regimen-label">Tình huống sai phân liều mẫu:</span>
        <div class="preset-pills">
          <button type="button" class="preset-pill" data-np="30" data-dp="1.8" data-ne="5" data-de="2.0" data-ab="10" data-desc="<strong>Quá liều (Ví dụ lớp):</strong> Kế hoạch 30 × 1.8 Gy, sai 5F × 2.0 Gy (α/β = 10 Gy) → d_c ≈ 1.7545 Gy, n_c = 25F.">Quá liều (Ví dụ lớp)</button>
          <button type="button" class="preset-pill" data-np="35" data-dp="2.0" data-ne="3" data-de="3.0" data-ab="10" data-desc="<strong>Quá liều nặng:</strong> Kế hoạch 35 × 2.0 Gy, sai 3F × 3.0 Gy (α/β = 10 Gy).">Quá liều nặng</button>
          <button type="button" class="preset-pill" data-np="35" data-dp="2.0" data-ne="4" data-de="1.5" data-ab="10" data-desc="<strong>Thiếu liều (Giảm liều nhầm):</strong> Kế hoạch 35 × 2.0 Gy, sai 4F × 1.5 Gy (α/β = 10 Gy).">Thiếu liều (Giảm liều nhầm)</button>
        </div>
      </div>
      <div class="preset-meaning" id="m4PresetMeaning"></div>
    </div>

    <form method="post" action="/module4" id="m4Form" novalidate>
      <div class="grid-3">
        <div class="sub-panel">
          <h4>Kế hoạch ban đầu (p)</h4>
          <div class="field"><label>Số phân liều $n_p$:</label><input type="number" name="n_p" value="{n_p}" min="1" step="1" data-validate="pos-int" data-label="Số phân liều kế hoạch" required></div>
          <div class="field"><label>Liều/phân liều $d_p$ (Gy):</label><input type="number" step="any" name="d_p" value="{d_p}" min="0.01" data-validate="pos-num" data-label="Liều kế hoạch" required></div>
        </div>
        <div class="sub-panel">
          <h4>Phần đã xạ sai (e)</h4>
          <div class="field"><label>Số phân liều sai $n_e$:</label><input type="number" name="n_e" value="{n_e}" min="1" step="1" data-validate="pos-int" data-label="Số phân liều xạ sai" required></div>
          <div class="field"><label>Liều đã phát sai $d_e$ (Gy):</label><input type="number" step="any" name="d_e" value="{d_e}" min="0.01" data-validate="pos-num" data-label="Liều đã phát sai" required></div>
        </div>
        <div class="sub-panel">
          <h4>Tham số đối chiếu BED</h4>
          <div class="field"><label>Tỷ số $\\alpha/\\beta$ (Gy):</label><input type="number" step="any" name="ab" value="{ab}" min="0.01" data-validate="pos-num" data-label="Tỷ số α/β" required></div>
        </div>
      </div>
      <div class="btn-row">
        <button type="submit" class="btn-primary">Tính hiệu chỉnh phân liều</button>
        <a href="/module4?reset=1" class="btn-secondary">Nạp lại ví dụ lớp (30×1.8 Gy, sai 5F×2 Gy)</a>
      </div>
      <div class="form-error-banner" role="alert"><span class="form-error-dot">!</span><span>Vui lòng kiểm tra lại các thông số đầu vào.</span></div>
    </form>
    <script>
      document.addEventListener("DOMContentLoaded", function() {{
        var bar = document.getElementById('m4PresetBar');
        var form = document.getElementById('m4Form');
        var meaning = document.getElementById('m4PresetMeaning');
        if (!bar || !form) return;
        var npIn = form.querySelector('input[name="n_p"]');
        var dpIn = form.querySelector('input[name="d_p"]');
        var neIn = form.querySelector('input[name="n_e"]');
        var deIn = form.querySelector('input[name="d_e"]');
        var abIn = form.querySelector('input[name="ab"]');
        var pills = bar.querySelectorAll('.preset-pill');
        pills.forEach(function(btn) {{
          btn.addEventListener('click', function() {{
            pills.forEach(function(p) {{ p.classList.remove('active'); }});
            btn.classList.add('active');
            if (npIn) npIn.value = btn.getAttribute('data-np') || '';
            if (dpIn) dpIn.value = btn.getAttribute('data-dp') || '';
            if (neIn) neIn.value = btn.getAttribute('data-ne') || '';
            if (deIn) deIn.value = btn.getAttribute('data-de') || '';
            if (abIn) abIn.value = btn.getAttribute('data-ab') || '';
            [npIn, dpIn, neIn, deIn, abIn].forEach(function(inp) {{
              if (inp) inp.dispatchEvent(new Event('input', {{ bubbles: true }}));
            }});
            if (meaning) {{
              meaning.innerHTML = btn.getAttribute('data-desc') || '';
              meaning.classList.add('is-visible');
            }}
          }});
        }});
      }});
    </script>
    {detail_html}
    """
    return render_template_string(BASE_HTML, content=_normalize_math_html(content), active_page="m4")


# ============ API ĐĂNG KÝ, ĐĂNG NHẬP & LƯU LỊCH SỬ (SQLITE / POSTGRESQL) ============
@app.route("/api/auth/me", methods=["GET"])
def api_auth_me():
    key = session.get("user_key")
    if not key:
        return jsonify({"authenticated": False})
    conn = _db_conn()
    try:
        cur = conn.cursor()
        cur.execute(f"SELECT username, display_name FROM users WHERE username_key = {_ph()}", (key,))
        row = cur.fetchone()
    finally:
        conn.close()
    if not row:
        session.pop("user_key", None)
        return jsonify({"authenticated": False})
    return jsonify({
        "authenticated": True,
        "user": {"username": row[0], "name": row[1]},
        "history": _get_user_history(key),
    })


@app.route("/api/auth/register", methods=["POST"])
def api_auth_register():
    data = request.get_json(silent=True) or {}
    raw_user = str(data.get("username", "")).strip()
    display_name = str(data.get("name", "")).strip()
    password = str(data.get("password", "")).strip()
    key = raw_user.lower()

    if len(raw_user) < 4:
        return jsonify({"error": "Tên đăng nhập cần tối thiểu 4 ký tự."}), 400
    if not display_name:
        return jsonify({"error": "Vui lòng nhập Tên hiển thị."}), 400
    if len(password) < 4:
        return jsonify({"error": "Mật khẩu cần tối thiểu 4 ký tự."}), 400

    conn = _db_conn()
    try:
        cur = conn.cursor()
        cur.execute(f"SELECT 1 FROM users WHERE username_key = {_ph()}", (key,))
        if cur.fetchone():
            return jsonify({"error": "Tên đăng nhập này đã tồn tại. Hãy chuyển sang tab Đăng nhập."}), 409
        cur.execute(
            f"INSERT INTO users (username_key, username, display_name, password_hash) VALUES ({_ph()}, {_ph()}, {_ph()}, {_ph()})",
            (key, raw_user, display_name, generate_password_hash(password)),
        )
        conn.commit()
    finally:
        conn.close()

    session.permanent = True
    session["user_key"] = key
    return jsonify({"user": {"username": raw_user, "name": display_name}, "history": []})


@app.route("/api/auth/login", methods=["POST"])
def api_auth_login():
    data = request.get_json(silent=True) or {}
    raw_user = str(data.get("username", "")).strip()
    password = str(data.get("password", "")).strip()
    key = raw_user.lower()

    conn = _db_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"SELECT username, display_name, password_hash FROM users WHERE username_key = {_ph()}",
            (key,),
        )
        row = cur.fetchone()
    finally:
        conn.close()

    if not row:
        return jsonify({"error": 'Tài khoản chưa tồn tại. Hãy chuyển sang tab "Tạo tài khoản".'}), 404
    if not check_password_hash(row[2], password):
        return jsonify({"error": "Mật khẩu không đúng. Vui lòng thử lại."}), 401

    session.permanent = True
    session["user_key"] = key
    return jsonify({
        "user": {"username": row[0], "name": row[1]},
        "history": _get_user_history(key),
    })


@app.route("/api/auth/restore", methods=["POST"])
def api_auth_restore():
    data = request.get_json(silent=True) or {}
    raw_user = str(data.get("username", "")).strip()
    display_name = str(data.get("name", "")).strip() or raw_user
    password = str(data.get("password", "")).strip()
    history = data.get("history") if isinstance(data.get("history"), list) else []
    key = raw_user.lower()

    if len(raw_user) < 4 or len(password) < 4:
        return jsonify({"error": "Dữ liệu khôi phục không hợp lệ."}), 400

    conn = _db_conn()
    try:
        cur = conn.cursor()
        cur.execute(f"SELECT password_hash FROM users WHERE username_key = {_ph()}", (key,))
        row = cur.fetchone()
        if not row:
            cur.execute(
                f"INSERT INTO users (username_key, username, display_name, password_hash) VALUES ({_ph()}, {_ph()}, {_ph()}, {_ph()})",
                (key, raw_user, display_name, generate_password_hash(password)),
            )
            for item in reversed(history[:30]):
                if isinstance(item, dict) and item.get("path"):
                    cur.execute(
                        f"INSERT INTO calc_history (username_key, path, title, calc_time, params_json) VALUES ({_ph()}, {_ph()}, {_ph()}, {_ph()}, {_ph()})",
                        (
                            key,
                            str(item.get("path", "")),
                            str(item.get("title", "Phép tính BED")),
                            str(item.get("time", "")),
                            json.dumps(item.get("params") or {}, ensure_ascii=False),
                        ),
                    )
            conn.commit()
        elif not check_password_hash(row[0], password):
            return jsonify({"error": "Mật khẩu không khớp."}), 401
    finally:
        conn.close()

    session.permanent = True
    session["user_key"] = key
    return jsonify({"ok": True})


@app.route("/api/auth/logout", methods=["POST"])
def api_auth_logout():
    session.pop("user_key", None)
    return jsonify({"ok": True})


@app.route("/api/history", methods=["POST"])
def api_history_add():
    key = session.get("user_key")
    if not key:
        return jsonify({"ok": False}), 401
    data = request.get_json(silent=True) or {}
    path = str(data.get("path", "")).strip()
    title = str(data.get("title", "Phép tính BED")).strip()
    calc_time = str(data.get("time", "")).strip()
    params = data.get("params") if isinstance(data.get("params"), dict) else {}
    if not path:
        return jsonify({"ok": False}), 400
    conn = _db_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"INSERT INTO calc_history (username_key, path, title, calc_time, params_json) VALUES ({_ph()}, {_ph()}, {_ph()}, {_ph()}, {_ph()})",
            (key, path, title, calc_time, json.dumps(params, ensure_ascii=False)),
        )
        conn.commit()
    finally:
        conn.close()
    return jsonify({"ok": True})


@app.route("/api/history/sync", methods=["POST"])
def api_history_sync():
    key = session.get("user_key")
    if not key:
        return jsonify({"ok": False}), 401
    data = request.get_json(silent=True) or {}
    items = data.get("items") if isinstance(data.get("items"), list) else []
    conn = _db_conn()
    try:
        cur = conn.cursor()
        cur.execute(f"DELETE FROM calc_history WHERE username_key = {_ph()}", (key,))
        for item in reversed(items[:30]):
            if isinstance(item, dict) and item.get("path"):
                cur.execute(
                    f"INSERT INTO calc_history (username_key, path, title, calc_time, params_json) VALUES ({_ph()}, {_ph()}, {_ph()}, {_ph()}, {_ph()})",
                    (
                        key,
                        str(item.get("path", "")),
                        str(item.get("title", "Phép tính BED")),
                        str(item.get("time", "")),
                        json.dumps(item.get("params") or {}, ensure_ascii=False),
                    ),
                )
        conn.commit()
    finally:
        conn.close()
    return jsonify({"ok": True})


@app.route("/api/history/clear", methods=["POST"])
def api_history_clear():
    key = session.get("user_key")
    if not key:
        return jsonify({"ok": False}), 401
    conn = _db_conn()
    try:
        cur = conn.cursor()
        cur.execute(f"DELETE FROM calc_history WHERE username_key = {_ph()}", (key,))
        conn.commit()
    finally:
        conn.close()
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
