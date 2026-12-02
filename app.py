import time
import re
import json
import math
import html as html_module
import sqlite3
import configparser
import os
import sys
import threading
import subprocess
import collections
import socket
from datetime import datetime
from pathlib import Path
from flask import Flask, render_template, jsonify, request, send_file, Response
from bs4 import BeautifulSoup, NavigableString
import requests
import pikepdf

try:
    import sqlite_vec
    VEC_AVAILABLE = True
except ImportError:
    VEC_AVAILABLE = False
    print("[WARN] sqlite-vec not installed — semantic search will fall back to "
          "the slower brute-force cosine loop. Run: pip install sqlite-vec")

# A second copy must never start. On Windows two sockets can bind port 3000 at the same time, which leaves two
# servers running while server_pid.txt (and the shutdown button) only know about one of them.
if __name__ == '__main__':
    _probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    _probe.settimeout(1)
    try:
        _port_busy = _probe.connect_ex(('127.0.0.1', 3000)) == 0
    finally:
        _probe.close()
    if _port_busy:
        print("[ERROR] Port 3000 is already in use: the server is already running. Not starting a second copy.")
        sys.exit(1)

app = Flask(__name__)

# Hadith knowledge graph feature ("الحديث" button/modal) — self-contained
# blueprint over hadith-kg.db, replacing the old narrators.db-based
# "الرواة" panel. Kept in its own file (hadith_kg.py) rather than inline
# here, since it's a large, independent dataset/feature set. See
# hadith_kg.py's module docstring for why it imports helpers from this
# file at call time rather than at the top of that module.
from hadith_kg import hadith_kg_bp
app.register_blueprint(hadith_kg_bp)

# Quran Pedia feature ("القرآن" button/modal) — self-contained blueprint over
# quran.db (12 mushafs/qira'at, morphology, tafsir, asbab, e3rab, nasekh).
# Kept in its own file (quran_pedia_bp.py), same pattern as hadith_kg above.
from quran_pedia_bp import quran_pedia_bp
app.register_blueprint(quran_pedia_bp)

# الاستماع tab — recitations from Quranpedia's reciters-index.json plus local
# timings (build_timings.py). Independent of quran_audio_bp (Quran Foundation)
# below; needs no config values, only quran_pedia_bp's get_db, so it
# registers right after it.
from quran_listen_bp import quran_listen_bp
app.register_blueprint(quran_listen_bp)

# Dorar feature ("الدرر" button/modal) — self-contained blueprint proxying
# dorar.net's hadith search API. Ported from the standalone server.py that
# used to run this as its own process on port 8000; now a single route
# sharing this app's process/port, same pattern as the two blueprints above.
from dorar_bp import dorar_bp
app.register_blueprint(dorar_bp)

# Quran & Hadith Translations feature ("الترجمات" button/modal) —
# self-contained blueprint serving eng.html and its data/ directory as-is.
from eng_bp import eng_bp
app.register_blueprint(eng_bp)
from pdf_reader_bp import pdf_reader_bp
app.register_blueprint(pdf_reader_bp)

# Cross-referencing feature — read-only lookup blueprint over crosswalk.db
# (see crossref_remaining_plan.md, Step 2). Answers "does this slide/hadith/
# tafsir-entry/surah-about-section have any crosswalk rows", returning the
# matched substring text alongside each row so the frontend can locate it
# in the rendered DOM via a TreeWalker. Same self-contained-blueprint
# pattern as the four registrations above.
from crosswalk_bp import crosswalk_bp
app.register_blueprint(crosswalk_bp)

# Arabic-Arabic dictionaries feature ("المعاجم" button/modal) —
# self-contained blueprint over m3ajim.db (40 dictionaries, root/derivative
# search, لسان العرب word-index). Same self-contained-blueprint pattern as
# the blueprints above; m3ajim.db must sit next to m3ajim_bp.py, per
# M3AJIM_DB_PATH's os.path.dirname(__file__) resolution.
from m3ajim_bp import m3ajim_bp
app.register_blueprint(m3ajim_bp)

# Mailbox feature — Gmail (IMAP) inbox viewer: self-contained blueprint with
# its own mailbox.db (never touches library.db). Does nothing unless
# [mailbox] enabled = true in config.ini; when enabled it checks for new
# mail once shortly after launch. Same self-contained-blueprint pattern as
# the blueprints above; reads config.ini itself, so no circular import.
# See the mailbox_bp.py module docstring for the config keys.
from mailbox_bp import mailbox_bp
app.register_blueprint(mailbox_bp)

# Chat feature — model-first chat with optional read-only tools for the
# library and the mailbox. Self-contained blueprint with its own chat.db.
# Uses its OWN dedicated keys from config.ini: [chat] api_key for generation
# and [chat] embed_api_key for the semantic-search query embedding (blank =
# the Ask embedding key gemini_api_key_ask). Without api_key the module
# simply reports "not configured".
# Library helpers are taken from this file at call time via sys.modules.
from chat_bp import chat_bp
app.register_blueprint(chat_bp)

# Bookmarks feature (pin button on the left rail) -- self-contained blueprint
# with its own bookmarks.db (survives library rebuilds). See bookmarks_bp.py.
from bookmarks_bp import bookmarks_bp
app.register_blueprint(bookmarks_bp)

# OCR library search + scanned-PDF bridge -- standalone blueprint over ocr_library.db
# (settings in ocr_search_config.json). See the ocr_search_bp.py docstring.
from ocr_search_bp import ocr_search_bp
app.register_blueprint(ocr_search_bp)

# ═══════════════════════════════════════════════════════════════
# CONSOLE LOG CAPTURE (for the in-browser log panel — see /api/logs
# below and setupLogPanel() in app.js). Everything that would normally
# only be visible in the server's own console window (startup messages,
# [INFO]/[WARN] lines, Flask's request logs, tracebacks) gets mirrored
# into a small, size-capped in-memory buffer that the browser polls.
#
# Design notes:
# - Each captured line gets an increasing sequence number rather than
#   being addressed by buffer position, so /api/logs?since=N is safe
#   even though old lines fall off the deque's left side over a long
#   session — the client just asks "anything newer than N?" and never
#   needs to know how the buffer is actually storing things.
# - _LogTee still writes through to the real underlying stream, so if
#   the wrapper window is ever visible (it currently still is — see
#   start_server.bat, left untouched for now), console output continues
#   to look exactly as it always has. Nothing here changes what appears
#   on the actual terminal, only what's *additionally* captured.
# ═══════════════════════════════════════════════════════════════
_LOG_MAX_LINES = 2000  # fallback default; overridden after config is read (see LOG_MAX_LINES_CFG below)
_log_buffer = collections.deque(maxlen=_LOG_MAX_LINES)
_log_lock = threading.Lock()
_log_seq = 0

# Werkzeug's dev-server request logger (WSGIRequestHandler.log_request in
# werkzeug/serving.py) wraps the message in ANSI color codes for anything
# that isn't 2xx/304 — e.g. bold+magenta for 5xx — via its own _ansi_style
# helper, gated on a module-level _log_add_style flag that defaults to True
# and, on Windows specifically, only turns False if `colorama` fails to
# import (it's normally present, pulled in by Flask/Click). That's the
# actual reason a plain 200 access-log line (like the hk search line) comes
# through clean while a 502 line (like Dorar's) arrives wrapped in raw
# ESC-prefixed escape sequences (\x1b[1m\x1b[35m ... \x1b[0m) sitting right
# around the request part of the line — not a length/wrapping issue at all,
# and not something specific to Dorar's code; ANY non-2xx/304 request would
# show the same corruption once it reaches this capture. Strip those
# sequences before a line ever reaches the buffer (and therefore the
# browser's log panel), so status color only affects the real terminal,
# never what gets mirrored into the app.
_ANSI_ESCAPE_RE = re.compile(r'\x1b\[[0-9;]*m')

def _strip_ansi(text):
    return _ANSI_ESCAPE_RE.sub('', text)

def _append_log_line(line):
    global _log_seq
    with _log_lock:
        _log_seq += 1
        _log_buffer.append((_log_seq, line))

class _LogTee:
    """A stdout/stderr replacement that passes writes through to the real
    stream untouched, while also splitting them into lines and feeding
    each line into the shared log buffer above."""
    def __init__(self, real_stream):
        self._real = real_stream

    def write(self, text):
        self._real.write(text)
        if text and text.strip('\n'):
            for line in text.splitlines():
                if line == '':
                    continue
                # Werkzeug logs one line per HTTP request it handles,
                # including this panel's own polling requests to
                # /api/logs — without this filter, every poll would log
                # itself, get captured, and show up in the next poll,
                # which is itself a new request... an endless, useless
                # feedback loop. Every other request (and all real
                # [INFO]/[WARN]/print output) is unaffected.
                #
                # /api/embed/status and /api/import_toc_all/status are
                # polled the same way (every 1s) by the التمثيلات and bulk
                # TOC-import progress bars while a job is running, and
                # produce the exact same kind of noise for the exact same
                # reason — not a feedback loop like /api/logs, but still a
                # request/response pair carrying no information beyond
                # "still running," logged once per second for as long as
                # the job runs. Filtered here for the same reason.
                if any(p in line for p in ('/api/logs', '/api/embed/status', '/api/import_toc_all/status', '/api/crosswalk/build_status')):
                    continue
                # http.server's own idle-connection message (a browser opened a
                # socket and sent nothing before it timed out) -- harmless noise.
                # Matched on the exact format so genuine timeouts from embedding,
                # chat or fetch code (different wording) still reach the panel.
                if "] Request timed out: timeout('timed out')" in line:
                    continue
                # Strip Werkzeug's ANSI status-color codes (see
                # _strip_ansi above) — only affects non-2xx/304 lines,
                # which is exactly why this was invisible on ordinary
                # 200 requests and only ever showed up on errors.
                _append_log_line(_strip_ansi(line))

    def flush(self):
        self._real.flush()

    def isatty(self):
        return getattr(self._real, 'isatty', lambda: False)()

# ── Paths ──
BASE_DIR = Path(__file__).resolve().parent

# ── Config ──
config = configparser.ConfigParser()
config.read(BASE_DIR / 'config.ini', encoding='utf-8-sig')
BOOKS_DIR = (BASE_DIR / config.get('settings', 'books_dir', fallback='./books')).resolve()

GEMINI_KEY = config.get('settings', 'gemini_api_key', fallback='')
# 1. READ CHAT MODEL
GEMINI_MODEL = config.get('settings', 'gemini_model', fallback='gemini-2.5-flash')
GEMINI_FALLBACK_MODEL = config.get('settings', 'gemini_model_fallback', fallback='gemini-1.5-flash')

# 2. READ EMBEDDING MODEL
GEMINI_EMBED_MODEL = config.get('settings', 'gemini_embedding_model', fallback='gemini-embedding-2')

# 3. DEFINE SEPARATE URLS
GEMINI_GENERATE_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_EMBED_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_EMBED_MODEL}:batchEmbedContents"

# ── Optional additional Ask model (OpenAI-compatible chat endpoint) ──
# Disabled unless other_model_enabled = true. Every adjustable value for it
# lives together in the "OTHER AI MODEL" block at the bottom of config.ini;
# nothing about it is hardcoded here. Gemini's own settings are untouched.
OTHER_MODEL_ENABLED            = config.getboolean('settings', 'other_model_enabled',            fallback=False)
OTHER_MODEL_LABEL              = config.get       ('settings', 'other_model_label',              fallback='Other Model').strip() or 'Other Model'
OTHER_MODEL_URL                = config.get       ('settings', 'other_model_url',                fallback='').strip()
OTHER_MODEL_NAME               = config.get       ('settings', 'other_model_name',               fallback='').strip()
OTHER_MODEL_API_KEY            = config.get       ('settings', 'other_model_api_key',            fallback='').strip()
OTHER_MODEL_MAX_TOKENS         = config.getint    ('settings', 'other_model_max_tokens',         fallback=4000)
OTHER_MODEL_TEMPERATURE        = config.getfloat  ('settings', 'other_model_temperature',        fallback=0.3)
OTHER_MODEL_TIMEOUT            = config.getint    ('settings', 'other_model_timeout',            fallback=120)
OTHER_MODEL_ASK_TOP_K          = config.getint    ('settings', 'other_model_ask_top_k',          fallback=50)
OTHER_MODEL_PASSAGE_CHAR_CAP   = config.getint    ('settings', 'other_model_passage_char_cap',   fallback=2500)
OTHER_MODEL_NEIGHBOR_STITCHING = config.getboolean('settings', 'other_model_neighbor_stitching', fallback=False)

# ── Tunable parameters (all editable in config.ini) ──
ASK_PASSAGE_CHAR_CAP      = config.getint  ('settings', 'passage_char_cap',          fallback=2500)
NEIGHBOR_STITCHING        = config.getboolean('settings', 'neighbor_stitching',      fallback=True)
ASK_TOP_K_CFG             = config.getint  ('settings', 'ask_top_k',                 fallback=300)
# Two-stage semantic search: a compact 1-bit index (vec_embeddings_bin, built
# once by build_binary_index.py) picks a shortlist, then only that shortlist
# is re-ranked with the full float vectors. false = original behavior
# (single full-vector scan). If the compact index is missing or fails, the
# original path is used automatically.
BINARY_PREFILTER_ENABLED    = config.getboolean('settings', 'binary_prefilter_enabled',    fallback=False)
BINARY_PREFILTER_CANDIDATES = config.getint    ('settings', 'binary_prefilter_candidates', fallback=1000)
EMBED_BATCH_SIZE_CFG      = config.getint  ('settings', 'embed_batch_size',           fallback=100)
EMBED_MAX_CHARS_CFG       = config.getint  ('settings', 'embed_max_chars',            fallback=4000)
EMBED_BATCH_SLEEP_CFG     = config.getint  ('settings', 'embed_batch_sleep',          fallback=60)
EMBED_MAX_RETRIES_CFG     = config.getint  ('settings', 'embed_max_retries',          fallback=1)
EMBED_BASE_DELAY_CFG      = config.getint  ('settings', 'embed_base_delay',           fallback=2)
EMBED_TRANSIENT_TRIES_CFG = config.getint  ('settings', 'embed_transient_tries',      fallback=3)
EMBED_TRANSIENT_DELAY_CFG = config.getfloat('settings', 'embed_transient_delay',      fallback=1.5)
EMBED_REJECT_STREAK_LIMIT_CFG = config.getint('settings', 'embed_reject_streak_limit', fallback=10)
GEMINI_MAX_OUTPUT_TOKENS  = config.getint  ('settings', 'gemini_max_output_tokens',   fallback=65536)
GENERATION_TEMPERATURE    = config.getfloat('settings', 'generation_temperature',     fallback=0.3)
FETCH_TIMEOUT             = config.getint  ('settings', 'fetch_timeout',              fallback=30)
API_TIMEOUT               = config.getint  ('settings', 'api_timeout',               fallback=120)
# search_result_limit is optional: set it in config.ini under [settings]
# to cap how many rows the search SQL fetches. Left unset (absent from
# config), search is limitless — no hardcoded cap is applied. A very
# large sentinel stands in for "no LIMIT" since the query below always
# interpolates a numeric LIMIT value.
_SEARCH_RESULT_LIMIT_RAW  = config.get     ('settings', 'search_result_limit',        fallback='')
# SQLite's own LIMIT -1 already means "no limit", so -1 doubles as both
# our "unset in config" default and a value the SQL below can use as-is.
SEARCH_RESULT_LIMIT       = int(_SEARCH_RESULT_LIMIT_RAW) if _SEARCH_RESULT_LIMIT_RAW.strip() else -1
# Optional semantic (meaning-based) mode of the library search -- the "دلالي"
# checkbox in the sidebar search row. Both values live in config.ini; the
# defaults below apply only if a key is missing there. The feature is never
# used unless a search request itself carries "semantic": true.
SEARCH_SEMANTIC_ENABLED   = config.getboolean('settings', 'search_semantic_enabled',  fallback=True)
SEARCH_SEMANTIC_K         = max(1, config.getint('settings', 'search_semantic_k',     fallback=50))

# Related pages (A4): margin icon + drawer of the closest-in-meaning pages. All three
# values live in the "RELATED PAGES" block of config.ini; these defaults apply only if a key is missing.
RELATED_PAGES_ENABLED         = config.getboolean('settings', 'related_pages_enabled',         fallback=True)
RELATED_PER_BOOK_CAP          = max(1, config.getint('settings', 'related_pages_per_book_cap',   fallback=3))
RELATED_SAME_BOOK_SKIP        = max(0, config.getint('settings', 'related_pages_same_book_skip', fallback=2))
RELATED_MIN_SCORE             = min(1.0, max(0.0, config.getfloat('settings', 'related_pages_min_score', fallback=0.0)))
LOG_MAX_LINES_CFG         = config.getint  ('settings', 'log_max_lines',              fallback=2000)
_LOG_MAX_LINES = LOG_MAX_LINES_CFG  # now defined — update the buffer to use the real configured value
_log_buffer = collections.deque(_log_buffer, maxlen=_LOG_MAX_LINES)

# Quran Foundation recitation audio ("القرآن" surah playback feature) —
# read here (same config.ini/[settings] pattern as the keys above) and
# exported via os.environ so quran_audio_bp.py's own os.environ.get() calls
# pick them up unchanged; the blueprint never touches config.ini directly.
os.environ.setdefault('QF_CLIENT_ID', config.get('settings', 'qf_client_id', fallback=''))
os.environ.setdefault('QF_CLIENT_SECRET', config.get('settings', 'qf_client_secret', fallback=''))
os.environ.setdefault('QF_ENV', config.get('settings', 'qf_env', fallback='production'))

# Surah recitation audio ("القرآن" modal) — imported HERE, after the
# os.environ.setdefault calls above, not up near quran_pedia_bp. This
# blueprint reads QF_CLIENT_ID/SECRET as module-level constants at IMPORT
# time, so importing it before config.ini was parsed would freeze them as
# empty strings permanently — moving the import below the env vars it
# depends on fixes that.
from quran_audio_bp import quran_audio_bp
app.register_blueprint(quran_audio_bp)

# 4. READ MULTIPLE EMBEDDING API KEYS (comma-separated in config.ini)
# Supports: gemini_api_keys = key1,key2,key3
# Falls back to the single gemini_api_key if the multi-key field is absent.
_raw_keys = config.get('settings', 'gemini_api_keys', fallback='').strip()
if _raw_keys:
    GEMINI_EMBED_KEYS = [k.strip() for k in _raw_keys.split(',') if k.strip()]
elif GEMINI_KEY:
    GEMINI_EMBED_KEYS = [GEMINI_KEY]
else:
    GEMINI_EMBED_KEYS = []

# Optional dedicated key for Ask's query-time embeddings only (embed_query).
# If unset, falls back to the original behavior (GEMINI_EMBED_KEYS[0]).
GEMINI_ASK_EMBED_KEY = config.get('settings', 'gemini_api_key_ask', fallback='').strip()


# Agent definitions for the AI panel's model dropdown.
AI_AGENTS = {
    'gemini': {
        'name': 'Google Gemini',
        'enabled': bool(GEMINI_KEY and GEMINI_KEY != 'YOUR_GEMINI_API_KEY_HERE'),
    },
}

# Per-agent Ask retrieval settings (top_k / per-passage char cap / neighbor
# stitching). Gemini keeps using the original shared config.ini keys; the
# optional extra model has its own, so the two never share a value.
AGENT_ASK_SETTINGS = {
    'gemini': {
        'top_k': ASK_TOP_K_CFG,
        'passage_char_cap': ASK_PASSAGE_CHAR_CAP,
        'neighbor_stitching': NEIGHBOR_STITCHING,
    },
}

# Optional extra model: registered only when other_model_enabled = true in
# config.ini. The Ask panel's model dropdown is filled from AI_AGENTS via
# /api/ai_agents, so it appears in the UI automatically — no HTML edit.
if OTHER_MODEL_ENABLED:
    AI_AGENTS['other'] = {
        'name': OTHER_MODEL_LABEL,
        'enabled': bool(OTHER_MODEL_API_KEY and OTHER_MODEL_URL and OTHER_MODEL_NAME),
    }
    AGENT_ASK_SETTINGS['other'] = {
        'top_k': OTHER_MODEL_ASK_TOP_K,
        'passage_char_cap': OTHER_MODEL_PASSAGE_CHAR_CAP,
        'neighbor_stitching': OTHER_MODEL_NEIGHBOR_STITCHING,
    }

DB_PATH = (BASE_DIR / 'library.db').resolve()

# ═══════════════════════════════════════════════════════════════
#  CROSSWALK MASTER TOGGLE (cross-referencing feature — see
#  crossref_remaining_plan.md, Step 1). ON: reader/Quran/Hadith modules
#  cross-link via crosswalk.db + show translations. OFF: app behaves
#  exactly as before this feature existed, with zero added frontend
#  requests (the frontend checks this flag before doing ANY crosswalk
#  work — see app.js's crosswalkEnabled global).
#
# Persisted in a single unified JSON file rather than config.ini: these
# values change at runtime (button clicks, drags, navigation), and
# configparser round-tripping a hand-edited config.ini risks reformatting
# it / dropping comments. Loaded once at startup; kept in a module-level
# dict thereafter and re-saved (merge + write) on every change.
#
# UI_STATE_PATH used to be crosswalk_settings.json and held only the
# {'enabled': bool} crosswalk flag. It has been generalized into a single
# store for ALL client-side "last used / last chosen" state that was
# previously scattered across localStorage (last-read book + scroll
# position, focus-mode books, sidebar/curtain widths, curtain open state,
# last-picked tafsir/e3rab/asbab/nasekh books, last-picked translation) --
# localStorage is browser/profile-scoped and is lost under a different
# browser, private browsing, a wrapped desktop launcher with an ephemeral
# profile, or a cleared cache. A single server-side JSON file, like the
# app's other data (library.db, ask_history.db), survives all of that.
#
# One-time migration: if UI_STATE_PATH doesn't exist yet but the old
# crosswalk_settings.json does (upgrade from a previous version), seed the
# unified file from it so the user's existing الربط setting isn't lost.
UI_STATE_PATH = (BASE_DIR / 'ui_state.json').resolve()
_LEGACY_CROSSWALK_SETTINGS_PATH = (BASE_DIR / 'crosswalk_settings.json').resolve()

# Keys, defaults, and expected type for every value the unified store may
# hold. Used to validate on load (a corrupt/edited file can't inject a
# wrong-typed value) and to know what "missing" should default to.
_UI_STATE_DEFAULTS = {
    'crosswalk_enabled': False,
    'font': None,
    # reading_tabs replaces the old single-slot last_reading_session: a
    # list of per-tab snapshots (bookId, slideNumber, offset,
    # pdfPaneActive, pdfLastKnownPage, focusState), one per open tab,
    # plus which index was active. See tabs.js's tab object shape (the
    # in-memory version this mirrors) and app.js's saveTabsToServer/
    # restoreTabsFromServer. focusState is {pane, bookId, bookTitle} or
    # None -- folding focus mode into each tab's own snapshot (instead
    # of the old separate global last_focused_book_main/cat keys) is
    # what makes focus mode correctly per-tab across a reload, not just
    # within a live session.
    'reading_tabs': [],
    'active_tab_index': 0,
    # last_focused_book_main/cat are kept only as a migration source --
    # app.js's DOMContentLoaded handler falls back to the old
    # restoreFocusMode() (which reads these two keys) only when
    # reading_tabs comes back empty (i.e. a user's first load after this
    # feature ships, before reading_tabs has ever been written). No
    # longer written to going forward; a fresh reading_tabs entry's
    # focusState covers this now.
    'last_focused_book_main': None,
    'last_focused_book_cat': None,
    'sidebar_width': None,
    'cat_curtain_width': None,
    'cat_curtain_open': False,
    'ocr_curtain_width': None,          # OCR curtain (المقالات والكتب الممسوحة): own width, like cat_curtain_width
    'ocr_curtain_open': False,          # OCR curtain: remembered open state (global, not per-tab)
    'ocr_zoom': None,                   # scanned reader: last zoom/fit chosen via the toolbar buttons (global, float; None -> fit width)
    'sidebar_collapsed': False,
    'qp_last_book': {},                 # {'tafsir': id, 'e3rab': id, 'asbab': id, 'nasekh': id}
    'qp_last_translation': None,
    'book_sort_mode': None,             # 'default' | 'abjadi' | 'recent' (None -> default)
    'book_read_log': {},                # {book_id_as_str: epoch_ms} -- drives the
                                        # "الأحدث قراءة" sidebar ordering. Distinct from
                                        # reading_tabs (above), which holds full per-tab
                                        # reading state (scroll position, PDF pane, focus
                                        # mode) for currently-open tabs specifically, not
                                        # a simple last-read timestamp across the whole
                                        # library.
    'qp_recitation_volume': 100,        # 0-100, surah recitation player volume
    'qp_last_reciter': None,            # last-selected QF reciter id for recitation
    'qp_qiraat_volume': 100,            # 0-100, shared volume for القراءات divergence clips
    'ql_volume': 100,                   # 0-100, volume of the الاستماع tab's player
    'pdfreader_last': {},               # {'path','page','zoom'} -- standalone PDF reader drawer
    'pdfreader_history': [],            # [{'path','name','page','zoom','t'}] newest first, max 20 -- recent files of the PDF reader drawer
    'ql_last': {},                      # {'rec': recording id, 'surah': n} last listened in الاستماع
    'search_history': {},               # {search_box_id: [recent terms, newest first]} -- see search-history.js
    'chat_key_index': 0,                # position (0-based) of the API key the Chat module currently uses -- see chat_bp.py _chat_key_index()
}

# ── Arabic-aware collation ──
# Mirror of arSortKey() in app.js -- keep the two in sync. A plain
# sorted() on Arabic strings orders by codepoint, which scatters names for
# reasons unrelated to the word itself: the أل التعريف prefix, tashkeel and
# tatweel marks inside the string, and the orthographic variants a reader
# treats as one letter (أ/إ/آ vs ا, ى vs ي, ة vs ه). Used for the category
# list ordering so it agrees with the sidebar's أبجدي book ordering rather
# than each pane sorting by its own rules.
_AR_DIACRITICS_RE = re.compile(r'[\u064B-\u0652\u0670\u0640\u06D6-\u06ED]')
_AR_FOLD = (
    ('أ', 'ا'), ('إ', 'ا'), ('آ', 'ا'), ('ٱ', 'ا'),
    ('ى', 'ي'), ('ئ', 'ي'), ('ؤ', 'و'), ('ة', 'ه'),
)


def _ar_sort_key(text):
    t = _AR_DIACRITICS_RE.sub('', text or '')
    for src, dst in _AR_FOLD:
        t = t.replace(src, dst)
    t = ' '.join(t.split())
    # Strip a LEADING definite article only -- an interior "ال" belongs to
    # the word being sorted.
    if t.startswith('ال'):
        t = t[2:].lstrip()
    return t


_ui_state_lock = threading.Lock()


def _read_json_file(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


_READ_LOG_MAX = 300


def _sanitize_ui_value(key, value):
    """Shape guard for the two values that now mix library and scanned (reserved-range) ids.
    reading_tabs: type is 'library' | 'scanned'; a scanned tab keeps its PDF page (never a printed page) and a
    clamped zoom. Entries are never dropped, so active_tab_index keeps pointing at the same tab.
    book_read_log: digit keys with numeric timestamps, newest _READ_LOG_MAX kept."""
    if key == 'reading_tabs' and isinstance(value, list):
        out = []
        for t in value[:50]:
            if not isinstance(t, dict):
                out.append(t)
                continue
            t = dict(t)
            if t.get('type') == 'scanned':
                pg = t.get('ocrPdfPage')
                t['ocrPdfPage'] = pg if (isinstance(pg, int) and not isinstance(pg, bool) and pg >= 1) else None
                try:
                    z = float(t.get('ocrZoom', 1))
                except (TypeError, ValueError):
                    z = 1.0
                t['ocrZoom'] = min(4.0, max(0.5, z))
            else:
                t['type'] = 'library'
            out.append(t)
        return out
    if key == 'book_read_log' and isinstance(value, dict):
        items = [(str(k), v) for k, v in value.items()
                 if str(k).isdigit() and isinstance(v, (int, float)) and not isinstance(v, bool)]
        items.sort(key=lambda kv: kv[1], reverse=True)
        return dict(items[:_READ_LOG_MAX])
    return value


def load_ui_state():
    """Loads the unified UI-state file, validating every key against
    _UI_STATE_DEFAULTS (unknown keys are dropped, missing keys filled in,
    wrong-typed values reset to default) so a corrupt or hand-edited file
    can never crash a caller or inject something unexpected. Falls back to
    migrating the legacy crosswalk_settings.json's 'enabled' flag, then to
    all-defaults, if the unified file doesn't exist or fails to parse."""
    raw = None
    try:
        raw = _read_json_file(UI_STATE_PATH)
    except (FileNotFoundError, json.JSONDecodeError, ValueError, OSError):
        raw = None

    if raw is None:
        # No unified file yet -- try to migrate the old crosswalk-only file.
        legacy_enabled = False
        try:
            legacy = _read_json_file(_LEGACY_CROSSWALK_SETTINGS_PATH)
            legacy_enabled = bool(legacy.get('enabled', False))
        except (FileNotFoundError, json.JSONDecodeError, ValueError, OSError):
            legacy_enabled = False
        state = dict(_UI_STATE_DEFAULTS)
        state['crosswalk_enabled'] = legacy_enabled
        # Persist immediately so the migration only ever happens once.
        try:
            _write_ui_state_file(state)
        except OSError:
            pass  # non-fatal -- will just re-attempt migration next boot
        return state

    if not isinstance(raw, dict):
        return dict(_UI_STATE_DEFAULTS)

    state = dict(_UI_STATE_DEFAULTS)
    for key, default in _UI_STATE_DEFAULTS.items():
        if key not in raw:
            continue
        value = raw[key]
        if default is None:
            state[key] = value  # no fixed type -- any JSON value accepted
        elif isinstance(default, bool):
            state[key] = bool(value) if isinstance(value, bool) else default
        elif isinstance(default, dict):
            state[key] = value if isinstance(value, dict) else default
        elif isinstance(default, list):
            state[key] = value if isinstance(value, list) else default
        else:
            state[key] = value
    for _k in ('reading_tabs', 'book_read_log'):
        state[_k] = _sanitize_ui_value(_k, state[_k])
    return state


def _write_ui_state_file(state):
    tmp_path = UI_STATE_PATH.with_suffix('.json.tmp')
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False)
    os.replace(tmp_path, UI_STATE_PATH)  # atomic on POSIX and Windows


def save_ui_state(patch):
    """Merges `patch` (a dict of a subset of _UI_STATE_DEFAULTS keys) into
    the current on-disk state and writes the whole file back atomically.
    Thread-safe: guards the read-merge-write cycle against concurrent
    requests (e.g. a rapid drag emitting several width updates)."""
    global _ui_state
    with _ui_state_lock:
        for key in patch:
            if key not in _UI_STATE_DEFAULTS:
                continue  # ignore unknown keys rather than letting them in
            default = _UI_STATE_DEFAULTS[key]
            value = patch[key]
            # Same type-guard as _load_ui_state's normalization, so a
            # malformed POST body (e.g. reading_tabs sent as a dict by a
            # buggy client) can't corrupt the on-disk shape other code
            # assumes -- keep the existing value rather than accept junk.
            if isinstance(default, list) and not isinstance(value, list):
                continue
            if isinstance(default, dict) and not isinstance(value, dict):
                continue
            _ui_state[key] = _sanitize_ui_value(key, value)
        _write_ui_state_file(_ui_state)
        return dict(_ui_state)


_ui_state = load_ui_state()
_crosswalk_enabled = _ui_state['crosswalk_enabled']

# ═══════════════════════════════════════════════════════════════
#  PDF LINKS — per-book "الملف المصور" (scanned/printed PDF edition)
# ═══════════════════════════════════════════════════════════════
# Separate SQLite file (not JSON, and not a table inside library.db):
# a dedicated .db is easier to inspect/query directly than JSON, and
# keeping it apart from library.db means a library rescan/rebuild never
# risks touching admin-only linking data, mirroring why ui_state.json and
# ask_history.db are already their own files rather than living inside
# library.db.
#
# One row per (book_id, part_label): a single-volume book has exactly one
# row with part_label=NULL; a multi-part book has one row per part, since
# each part is imported as its own row in library.db's own `books` table
# (see books.part_label) and therefore needs its own linked PDF path.
#
# The path itself is a plain absolute filesystem path typed in by the
# user (not an uploaded/copied file, unlike link_db's metadata.db) --
# these PDFs already exist on disk and can be sizable, so there's no
# reason to duplicate them into each book's folder.
PDF_LINKS_DB_PATH = (BASE_DIR / 'pdf_links.db').resolve()


def _pdf_links_connect():
    # sqlite3.connect() directly, NOT db_connect(): db_connect is defined
    # much further down in this file, but init_pdf_links_db() runs at
    # import time right here, before db_connect exists yet -- calling it
    # this early raised NameError. A plain connect (with the same 30s
    # busy-timeout db_connect itself applies) avoids that ordering issue
    # entirely.
    return sqlite3.connect(PDF_LINKS_DB_PATH, timeout=30.0)


def init_pdf_links_db():
    conn = _pdf_links_connect()
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS pdf_links (
            book_id INTEGER NOT NULL,
            part_label TEXT,
            pdf_path TEXT NOT NULL,
            PRIMARY KEY (book_id, part_label)
        )
    """)
    conn.commit()
    conn.close()


init_pdf_links_db()


def get_pdf_link(book_id, part_label):
    """Returns the linked PDF path for this book/part, or None if unlinked.
    part_label should be passed exactly as stored on books.part_label
    (None for a single-volume book)."""
    conn = _pdf_links_connect()
    c = conn.cursor()
    c.execute(
        "SELECT pdf_path FROM pdf_links WHERE book_id=? AND part_label IS ?",
        (book_id, part_label)
    )
    row = c.fetchone()
    conn.close()
    return row[0] if row else None


def set_pdf_link(book_id, part_label, pdf_path):
    """Upsert, done manually rather than via SQL ON CONFLICT: SQLite (like
    standard SQL) never treats NULL as equal to NULL in conflict/uniqueness
    matching, so for single-volume books (part_label IS NULL, per
    get_pdf_link's docstring), an ON CONFLICT(book_id, part_label) clause
    silently never fires -- every re-link just INSERTs a fresh duplicate
    row instead of updating the existing one. get_pdf_link already had to
    special-case this with "part_label IS ?"; this does the same NULL-safe
    comparison for the write path."""
    conn = _pdf_links_connect()
    c = conn.cursor()
    c.execute(
        "SELECT 1 FROM pdf_links WHERE book_id=? AND part_label IS ?",
        (book_id, part_label)
    )
    if c.fetchone():
        c.execute(
            "UPDATE pdf_links SET pdf_path=? WHERE book_id=? AND part_label IS ?",
            (pdf_path, book_id, part_label)
        )
    else:
        c.execute(
            "INSERT INTO pdf_links (book_id, part_label, pdf_path) VALUES (?, ?, ?)",
            (book_id, part_label, pdf_path)
        )
    conn.commit()
    conn.close()


def delete_pdf_links_for_book(book_id):
    """Called wherever a book row is removed (library rescan detecting a
    deleted file, or a full clear_library()) so pdf_links.db never keeps
    a stale link pointing at a book_id that no longer exists."""
    conn = _pdf_links_connect()
    c = conn.cursor()
    c.execute("DELETE FROM pdf_links WHERE book_id=?", (book_id,))
    conn.commit()
    conn.close()


def clear_all_pdf_links():
    conn = _pdf_links_connect()
    c = conn.cursor()
    c.execute("DELETE FROM pdf_links")
    conn.commit()
    conn.close()


# library.db so history survives independently of library rebuilds/imports.
# Stores only question/answer/citations (book+page refs), never snippet
# bodies — those are re-fetched on demand from library.db when the user
# clicks "نسخ المقتطفات" on a saved block.
ASK_HISTORY_DB_PATH = (BASE_DIR / 'ask_history.db').resolve()
HTML_SUFFIXES = ('.html', '.htm')


# ═══════════════════════════════════════════════════════════════
#  ARABIC NORMALIZATION (SEARCH ONLY)
# ═══════════════════════════════════════════════════════════════

# Arabic-Indic (U+0660-0669) and Persian (U+06F0-06F9) digits -> Western, so a
# query typed with either digit form matches the Western digits in the stored text.
_DIGIT_MAP = {**{0x0660 + i: 0x30 + i for i in range(10)},
              **{0x06F0 + i: 0x30 + i for i in range(10)}}


def normalize_arabic(text):
    text = str(text).translate(_DIGIT_MAP)
    text = re.sub(r'[\u064B-\u065F\u0670\u0640]', '', text)
    text = re.sub(r'[\u0622\u0623\u0625]', '\u0627', text)
    text = text.replace('\u0649', '\u064A')
    text = re.sub(r'[\u200B-\u200F\u202A-\u202E\uFEFF]', '', text)
    text = re.sub(r'[:\.،؛؟!()\[\]«»]', '', text)
    return text.strip()


# ── Diacritic/letter-variant-tolerant highlighting (used by /api/search and
#    mirrored in app.js for on-page highlighting after navigation) ──
_TASHKEEL_CLASS = r'[\u064B-\u065F\u0670\u0640]*'
_ALEF_CLASS = '[اأإآ]'
_YAA_CLASS = '[يى]'


def _char_class(ch):
    if ch == 'ا':
        return _ALEF_CLASS
    if ch == 'ي':
        return _YAA_CLASS
    if ch in '0123456789' or ord(ch) in _DIGIT_MAP:
        n = (_DIGIT_MAP.get(ord(ch), ord(ch))) - 0x30
        return '[%d%s%s]' % (n, chr(0x0660 + n), chr(0x06F0 + n))
    return re.escape(ch)


def build_word_regex_source(word):
    return _TASHKEEL_CLASS.join(_char_class(ch) for ch in word)


def build_highlight_regex(norm_words):
    patterns = [build_word_regex_source(w) for w in norm_words if w]
    if not patterns:
        return None
    try:
        return re.compile('(?:' + '|'.join(patterns) + ')')
    except re.error:
        return None


def build_phrase_highlight_regex(norm_words):
    """Like build_highlight_regex, but requires the words to occur in the
    given order, one after another (only whitespace between them) — used
    for exact "phrase in quotes" searches so the highlight mirrors what
    was actually matched, rather than marking any of the words wherever
    they happen to appear individually."""
    patterns = [build_word_regex_source(w) for w in norm_words if w]
    if not patterns:
        return None
    try:
        return re.compile(r'\s+'.join(patterns))
    except re.error:
        return None


def make_highlighted_snippet(text, regex, window=90, max_len=220):
    if not text:
        return ''
    if regex is None:
        snippet = text[:max_len]
        return html_module.escape(snippet) + ('…' if len(text) > max_len else '')

    m = regex.search(text)
    if not m:
        snippet = text[:max_len]
        return html_module.escape(snippet) + ('…' if len(text) > max_len else '')

    start = max(0, m.start() - window)
    end = min(len(text), m.end() + window)
    chunk = text[start:end]

    out, pos = [], 0
    for mm in regex.finditer(chunk):
        out.append(html_module.escape(chunk[pos:mm.start()]))
        out.append('<mark>' + html_module.escape(chunk[mm.start():mm.end()]) + '</mark>')
        pos = mm.end()
    out.append(html_module.escape(chunk[pos:]))

    prefix = '…' if start > 0 else ''
    suffix = '…' if end < len(text) else ''
    return prefix + ''.join(out) + suffix


# ═══════════════════════════════════════════════════════════════
#  DATABASE
# ═══════════════════════════════════════════════════════════════

def init_ask_history_db():
    """Creates ask_history.db if missing. One row per saved Q&A block.
    `citations` is a JSON array, one object per cited passage; never the snippet text itself:
      library page : {source: 'library', book_id, slide_number, title, label, ref_id}
      scanned page : {source: 'ocr', book_id (reserved id), db_book_id, pdf_page, printed_page,
                      printed_suspect, title, label, ref_id}     (no slide_number: PDF page and printed
                      page are separate fields)
    Rows saved before scanned documents existed have no `source`: they are library citations
    (get_ask_history fills it in)."""
    conn = sqlite3.connect(ASK_HISTORY_DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    c = conn.cursor()
    c.executescript("""
        CREATE TABLE IF NOT EXISTS ask_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            created_at TEXT NOT NULL,
            citations TEXT NOT NULL DEFAULT '[]'
        );
    """)
    conn.commit()
    conn.close()


def save_ask_history(question, answer, citations):
    conn = sqlite3.connect(ASK_HISTORY_DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO ask_history (question, answer, created_at, citations) VALUES (?,?,?,?)",
        (question, answer, datetime.utcnow().isoformat(), json.dumps(citations, ensure_ascii=False))
    )
    conn.commit()
    new_id = c.lastrowid
    conn.close()
    return new_id


def init_db():
    conn = db_connect()
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    c = conn.cursor()
    c.executescript("""
        CREATE TABLE IF NOT EXISTS books (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            filename TEXT NOT NULL,
            path TEXT NOT NULL UNIQUE,
            slide_count INTEGER DEFAULT 0,
            mtime REAL,
            size INTEGER,
            shamela_id TEXT,
            folder TEXT,
            part_label TEXT,
            sort_num INTEGER DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS slides (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            book_id INTEGER NOT NULL,
            slide_number INTEGER NOT NULL,
            html_content TEXT NOT NULL,
            plain_text TEXT
        );
        CREATE TABLE IF NOT EXISTS headings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            book_id INTEGER NOT NULL,
            slide_id INTEGER NOT NULL,
            level INTEGER NOT NULL,
            text TEXT NOT NULL,
            anchor_id TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL DEFAULT 'inline'
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS search_index USING fts5(
            normalized_text,
            book_id UNINDEXED,
            slide_id UNINDEXED,
            heading_text UNINDEXED,
            source UNINDEXED
        );
        CREATE TABLE IF NOT EXISTS embeddings (
            slide_id INTEGER PRIMARY KEY,
            book_id INTEGER NOT NULL,
            vector TEXT NOT NULL,
            model TEXT
        );
        -- One row per book whose local TOC import completed OK. Needed because
        -- a book whose TOC entries all duplicate inline headings ends up with
        -- zero source='imported' heading rows and would otherwise look
        -- "never imported" to the non-forced bulk run.
        CREATE TABLE IF NOT EXISTS toc_imported_books (
            book_id INTEGER PRIMARY KEY,
            imported_at TEXT,
            matched INTEGER,
            total INTEGER
        );
        CREATE TABLE IF NOT EXISTS toc_import_dismissed (
            book_id INTEGER PRIMARY KEY,
            dismissed_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_slides_book ON slides(book_id);
        CREATE INDEX IF NOT EXISTS idx_slides_book_num ON slides(book_id, slide_number);
        CREATE INDEX IF NOT EXISTS idx_headings_book ON headings(book_id);
        CREATE INDEX IF NOT EXISTS idx_headings_slide ON headings(slide_id);
        CREATE INDEX IF NOT EXISTS idx_embeddings_book ON embeddings(book_id);
    """)
    conn.commit()
    migrate_db(conn)
    ensure_search_scope_index(conn)
    conn.close()


def ensure_search_scope_index(conn):
    """search_index (FTS5) declares book_id AND source UNINDEXED — those
    columns are stored but never part of the FTS text index, so a scoped
    query ('AND s.book_id IN (...)') or a source filter ('AND s.source =
    'body'') can't use them to prune rows; it still runs the
    full-library MATCH first and then filters row-by-row. This table
    mirrors (slide_id, book_id, source) with real B-tree indexes so
    scoped searches can join against it instead of relying on the
    UNINDEXED columns.

    A single slide can have more than one search_index row (e.g. an
    'inline' heading row and a 'body' row sharing the same slide_id), so
    the key here is the composite (slide_id, source) — not slide_id
    alone.

    Populated/kept in sync wherever search_index rows are inserted (see
    index_slide_for_search / migrate_db's FTS5 rebuild)."""
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS search_index_scope (
            slide_id INTEGER NOT NULL,
            book_id INTEGER NOT NULL,
            source TEXT NOT NULL,
            PRIMARY KEY (slide_id, source)
        )
    """)
    c.execute("CREATE INDEX IF NOT EXISTS idx_search_scope_book ON search_index_scope(book_id)")

    # ── Migration for installs that already had the old, source-less
    # table (PRIMARY KEY slide_id only) from before this fix. Detected
    # by checking whether 'source' is present in the table's columns —
    # CREATE TABLE IF NOT EXISTS above is a no-op on an existing table,
    # so an old install still has the two-column shape at this point.
    # SQLite can't ALTER a PRIMARY KEY, so this rebuilds the table under
    # a temp name and swaps it in — same pattern as the search_index
    # FTS5 rebuild in migrate_db(). This must run *before* the
    # (source, book_id) index below, since that index can't be created
    # against a table that doesn't have a source column yet. ──
    c.execute("PRAGMA table_info(search_index_scope)")
    scope_cols = {row[1] for row in c.fetchall()}
    if 'source' not in scope_cols:
        # Drop the old index by name first — RENAME TABLE carries the
        # index along with the renamed table, so 'idx_search_scope_book'
        # would still be taken (attached to *_old) when we try to
        # recreate it below, and CREATE INDEX IF NOT EXISTS would then
        # silently no-op instead of creating it on the new table.
        c.execute("DROP INDEX IF EXISTS idx_search_scope_book")
        c.execute("ALTER TABLE search_index_scope RENAME TO search_index_scope_old")
        c.execute("""
            CREATE TABLE search_index_scope (
                slide_id INTEGER NOT NULL,
                book_id INTEGER NOT NULL,
                source TEXT NOT NULL,
                PRIMARY KEY (slide_id, source)
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS idx_search_scope_book ON search_index_scope(book_id)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_search_scope_source_book ON search_index_scope(source, book_id)")
        # Old rows only ever had one entry per slide_id and carried no
        # source of their own, so recover (slide_id, book_id, source)
        # straight from search_index — the authoritative source for
        # every row that should exist here.
        c.execute("""
            INSERT OR IGNORE INTO search_index_scope (slide_id, book_id, source)
            SELECT DISTINCT slide_id, book_id, source FROM search_index
        """)
        c.execute("DROP TABLE search_index_scope_old")
        conn.commit()

    # Safe to create now — either the table was freshly created above
    # with a source column, or the migration branch just rebuilt it
    # with one.
    c.execute("CREATE INDEX IF NOT EXISTS idx_search_scope_source_book ON search_index_scope(source, book_id)")

    # One-time backfill for existing rows only — guarded by a cheap
    # existence check so this doesn't re-scan the whole search_index
    # table on every startup once the backfill has already happened.
    # (An earlier version ran the INSERT OR IGNORE ... SELECT ... every
    # single launch regardless — a real, avoidable cost on a large
    # library, since it re-read every search_index row just to find
    # nothing new to insert.)
    c.execute("SELECT 1 FROM search_index_scope LIMIT 1")
    if c.fetchone() is None:
        c.execute("""
            INSERT OR IGNORE INTO search_index_scope (slide_id, book_id, source)
            SELECT DISTINCT slide_id, book_id, source FROM search_index
        """)
        conn.commit()


def _backfill_has_db_column(c):
    """One-time migration backfill for books.has_db (see migrate_db).
    Uses books.path (stored relative to BOOKS_DIR, so it's directly
    resolvable) rather than books.folder, which only stores the folder's
    bare name and isn't enough on its own to relocate it on disk."""
    c.execute("SELECT id, path FROM books")
    rows = c.fetchall()
    folder_has_db_cache = {}
    for book_id, path_str in rows:
        folder_abs = (BOOKS_DIR / path_str).resolve().parent
        key = str(folder_abs)
        if key not in folder_has_db_cache:
            folder_has_db_cache[key] = bool(find_shamela_db(folder_abs))
        c.execute("UPDATE books SET has_db=? WHERE id=?", (int(folder_has_db_cache[key]), book_id))


def migrate_db(conn):
    """Bring an existing library.db (created by an older version of this
    file) up to the current schema without losing data."""
    c = conn.cursor()
    c.execute("PRAGMA table_info(books)")
    book_cols = {row[1] for row in c.fetchall()}
    if 'part_label' not in book_cols:
        c.execute("ALTER TABLE books ADD COLUMN part_label TEXT")
    if 'sort_num' not in book_cols:
        c.execute("ALTER TABLE books ADD COLUMN sort_num INTEGER DEFAULT 0")
    if 'author' not in book_cols:
        c.execute("ALTER TABLE books ADD COLUMN author TEXT")
    if 'category' not in book_cols:
        # Harmless, idempotent migration guard — books.category is written
        # by import_toc_for_book_local()/link_toc and read by
        # /api/categories/tree, but was never created by this migration.
        # Your live DB already has this column via a separate one-time
        # script, so this ALTER is a no-op there; kept so a fresh/other
        # DB doesn't hit sqlite3.OperationalError on first UPDATE. (Bug 1)
        c.execute("ALTER TABLE books ADD COLUMN category TEXT")
    if 'has_db' not in book_cols:
        # Computed once per book during scan_library() (see
        # _folder_has_db_cache below) and read as-is by /api/books.
        # Previously /api/books called find_shamela_db() live — disk
        # globbing plus a fresh SQLite open/query/close per book, every
        # single page load. Storing the result here at scan time turns
        # that into a plain column read.
        c.execute("ALTER TABLE books ADD COLUMN has_db INTEGER DEFAULT 0")
        # This column doesn't get its real values until the next
        # scan_library() run — which only happens when the user clicks
        # "تحديث المكتبة", not automatically at startup. Left as bare
        # ALTER-with-default, every existing book would show "no linked
        # database" until that next manual refresh — a visible
        # regression for anyone who doesn't happen to refresh right
        # away. So: backfill it once, right here, at migration time.
        # migrate_db() only runs once per process anyway (called from
        # init_db() at startup), so this executes once per app launch —
        # not once per book-list request like the code it replaces —
        # and reuses the same per-folder caching so multi-volume books
        # sharing one folder are only checked once each.
        _backfill_has_db_column(c)

    if 'embedded_count' not in book_cols:
        # Same pattern as has_db above: /api/books used to compute this
        # live on every request via a full LEFT JOIN + GROUP BY across
        # the entire slides/embeddings tables (600k+ rows) — a heavy,
        # library-wide aggregate recomputed from scratch on every single
        # page load. Storing it as a plain column, kept up to date only
        # at the moments it can actually change (a book's slides being
        # re-imported, or new embeddings being written — see
        # scan_library() and the embed job loop), turns /api/books back
        # into a cheap column read. books.slide_count already serves as
        # the "total slides" side of this pair, so only the embedded
        # side needed a new column.
        c.execute("ALTER TABLE books ADD COLUMN embedded_count INTEGER DEFAULT 0")
        c.execute("""
            UPDATE books SET embedded_count = (
                SELECT COUNT(*) FROM embeddings WHERE embeddings.book_id = books.id
            )
        """)
        conn.commit()

    c.execute("PRAGMA table_info(search_index)")
    si_cols = {row[1] for row in c.fetchall()}
    if 'source' not in si_cols:
        # FTS5 virtual tables can't reliably gain a column via ALTER TABLE
        # across all SQLite builds, so rebuild it instead.
        c.execute("ALTER TABLE search_index RENAME TO search_index_old")
        c.execute("""
            CREATE VIRTUAL TABLE search_index USING fts5(
                normalized_text,
                book_id UNINDEXED,
                slide_id UNINDEXED,
                heading_text UNINDEXED,
                source UNINDEXED
            )
        """)
        c.execute("""
            INSERT INTO search_index (normalized_text, book_id, slide_id, heading_text, source)
            SELECT normalized_text, book_id, slide_id, heading_text,
                   CASE WHEN heading_text != '' THEN 'inline' ELSE 'body' END
            FROM search_index_old
        """)
        c.execute("DROP TABLE search_index_old")

    conn.commit()


def clear_library():
    conn = get_vec_conn() if VEC_AVAILABLE else db_connect()
    c = conn.cursor()
    c.execute("DELETE FROM headings")
    c.execute("DELETE FROM toc_imported_books")
    c.execute("DELETE FROM slides")
    c.execute("DELETE FROM books")
    c.execute("DELETE FROM search_index")
    c.execute("DELETE FROM search_index_scope")
    c.execute("DELETE FROM embeddings")
    if VEC_AVAILABLE:
        c.execute("DELETE FROM vec_embeddings")
        _vec_bin_delete(c)
    conn.commit()
    clear_all_pdf_links()
    conn.close()


# ═══════════════════════════════════════════════════════════════
#  HTML PARSING  (unchanged from the original reading/rendering pipeline —
#  this controls what the reader displays, which we were asked not to alter)
# ═══════════════════════════════════════════════════════════════

_P_OPEN_RE = re.compile(r'<p\b[^>]*>', re.IGNORECASE)
_P_CLOSE_RE = re.compile(r'</p\s*>', re.IGNORECASE)


def fix_legacy_paragraph_breaks(raw_html):
    raw_html = _P_OPEN_RE.sub('', raw_html)
    raw_html = _P_CLOSE_RE.sub('<br>', raw_html)
    return raw_html


# ═══════════════════════════════════════════════════════════════
#  INFO-CARD <p> SEPARATOR FIX  (targeted — book-info-card markup only)
# ═══════════════════════════════════════════════════════════════
# The book-info card at the top of a Shamela .htm file (title/author/
# publisher/edition/etc.) uses a different, older convention than the
# rest of the book: each field is separated by a bare, *unclosed* <p>
# tag acting like a <br> — e.g.
#   <span class='title'>الكتاب:</span> ...<p><span class='title'>المؤلف:</span> ...
# fix_legacy_paragraph_breaks() (above) assumes <p>...</p> is a closed
# pair and deletes every <p> opening tag outright while turning each
# </p> into <br>. That's correct for ordinary matn/footnote paragraphs
# (which Shamela does close), but here there is no closing </p> at all,
# so the separator is simply lost and adjacent fields fuse together,
# e.g. "...للبيهقي" + "المؤلف:..." -> "...للبيهقيالمؤلف:...".
#
# This fix is intentionally scoped to the info-card fragment only (never
# touching matn/footnote text elsewhere) and runs BEFORE
# fix_legacy_paragraph_breaks, converting the card's bare <p> separators
# into <br> first so the later, shared function has nothing left to
# mishandle there.
#
# Detection: the info card is always the first '.PageText' div in the
# file, and is reliably distinguished from every subsequent content
# slide by containing <span class='title'> field labels and by NOT
# containing a '.PageHead' block (every real content page does).
# Detection: the info card is always the first '.PageText' div in the
# file, and is reliably distinguished from every subsequent content
# slide by containing <span class='title'> field labels and by NOT
# containing a '.PageHead' block (every real content page does).
#
# Implemented structurally (find first/second PageText div boundaries)
# rather than as a single regex with a lookahead: a lookahead checked
# right after the first <div> isn't bounded to that capture group, so
# it would see 'PageHead' anywhere later in the whole file (which does
# appear, in every subsequent slide) and fail to match at all.
_PAGETEXT_OPEN_RE = re.compile(r"<div\s+class=['\"]PageText['\"]>", re.IGNORECASE)
_PAGEHEAD_RE = re.compile(r"class=['\"]PageHead['\"]", re.IGNORECASE)
_INFO_CARD_HAS_TITLE_SPAN_RE = re.compile(r"<span\s+class=['\"]title['\"]", re.IGNORECASE)
_BARE_P_RE = re.compile(r'<p\b[^>]*>', re.IGNORECASE)


def fix_info_card_paragraph_breaks(raw_html):
    """Convert the info card's bare <p> field-separators into <br> before
    fix_legacy_paragraph_breaks() runs and deletes them. Only the first
    PageText block — and only when it looks like an info card (title
    spans present, no PageHead) — is touched; every other <p> in the
    file is left untouched for fix_legacy_paragraph_breaks() to handle
    as before."""
    first_open = _PAGETEXT_OPEN_RE.search(raw_html)
    if not first_open:
        return raw_html

    second_open = _PAGETEXT_OPEN_RE.search(raw_html, first_open.end())
    segment_end = second_open.start() if second_open else len(raw_html)
    segment = raw_html[first_open.end():segment_end]

    if _PAGEHEAD_RE.search(segment) or not _INFO_CARD_HAS_TITLE_SPAN_RE.search(segment):
        return raw_html

    fixed_segment = _BARE_P_RE.sub('<br>', segment)
    return raw_html[:first_open.end()] + fixed_segment + raw_html[segment_end:]


KNOWN_SLIDE_SELECTORS = [
    'div.PageText', 'div.pagetext',
    'div.slide', 'div.page', 'div.Page', 'div.bk', 'div.nass', 'div.mtn',
    '.slide', '.page', '.chapter', 'section', 'article',
]


def find_slide_containers(body):
    for selector in KNOWN_SLIDE_SELECTORS:
        containers = body.select(selector)
        if len(containers) > 1:
            total_text = sum(len(c.get_text(strip=True)) for c in containers)
            if total_text > 200:
                return containers

    body_text_len = len(body.get_text(strip=True)) or 1
    class_groups = {}
    for div in body.find_all('div'):
        classes = div.get('class')
        if not classes:
            continue
        key = ' '.join(classes)
        class_groups.setdefault(key, []).append(div)

    best_containers, best_coverage = None, 0
    for els in class_groups.values():
        if len(els) < 2:
            continue
        total_text = sum(len(e.get_text(strip=True)) for e in els)
        coverage = total_text / body_text_len
        if coverage > best_coverage:
            best_coverage = coverage
            best_containers = els

    if best_containers and best_coverage > 0.5:
        return best_containers
    return None


_HEADING_TAG_RE = re.compile(r'^h[1-6]$')


def extract_headings(container, slide_idx):
    results = []
    for hi, h in enumerate(container.find_all(_HEADING_TAG_RE)):
        if not h.get('id'):
            h['id'] = f"anchor-{slide_idx}-h{hi}"
        text = h.get_text(strip=True)
        if text:
            results.append((int(h.name[1]), text, h['id']))
    for mi, m in enumerate(container.find_all(attrs={'data-type': 'title'})):
        if not m.get('id'):
            m['id'] = f"anchor-{slide_idx}-t{mi}"
        text = m.get_text(strip=True)
        if text:
            results.append((2, text, m['id']))
    return results


def process_containers(containers):
    slides = []
    for idx, container in enumerate(containers, 1):
        headings = extract_headings(container, idx)
        html = str(container)
        text = container.get_text(separator=' ', strip=True)
        slides.append({'number': idx, 'html': html, 'text': text, 'headings': headings})
    return slides


def parse_book(filepath):
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        raw_html = f.read()

    raw_html = fix_info_card_paragraph_breaks(raw_html)
    raw_html = fix_legacy_paragraph_breaks(raw_html)
    soup = BeautifulSoup(raw_html, 'lxml')

    title = ''
    if soup.title:
        title = soup.title.get_text(strip=True)
    if not title:
        h1 = soup.find('h1')
        if h1:
            title = h1.get_text(strip=True)
    if not title:
        title = filepath.stem

    for tag in soup.find_all(['script', 'style']):
        tag.decompose()

    body = soup.find('body') or soup
    slides = []
    containers = find_slide_containers(body)
    if containers:
        slides = process_containers(containers)

    if not slides:
        direct_children = [c for c in body.children
                           if not isinstance(c, NavigableString)
                           and getattr(c, 'name', None) in ('div', 'section', 'article')
                           and len(c.get_text(strip=True)) > 100]
        if direct_children:
            slides = process_containers(direct_children)

    if not slides:
        headings = extract_headings(body, 1)
        slides = [{
            'number': 1,
            'html': str(body),
            'text': body.get_text(separator=' ', strip=True),
            'headings': headings,
        }]

    unique_slides = []
    seen_hashes = set()
    for slide in slides:
        text_key = slide['text'].replace(' ', '').replace('\n', '')[:300]
        if text_key not in seen_hashes and len(slide['text'].strip()) > 20:
            seen_hashes.add(text_key)
            unique_slides.append(slide)

    for i, slide in enumerate(unique_slides, 1):
        slide['number'] = i

    return {'title': title, 'slides': unique_slides}


# ═══════════════════════════════════════════════════════════════
#  PART NAME DETECTION  (ported verbatim from Mistral's implementation,
#  per explicit instruction — used by the TOC import pipeline below)
# ═══════════════════════════════════════════════════════════════

def normalize_part(part):
    """Normalize part name for comparison (remove Arabic prefixes, leading zeros)."""
    if not part:
        return None
    # Remove Arabic prefixes (e.g., "الجزء", "ج")
    part = re.sub(r'[\u0627\u0644\u062c\u0632\u0621\u062c]', '', str(part))
    # Remove leading zeros
    part = part.lstrip('0')
    return part or '0'  # Handle empty string


def detect_local_part_name(book_id):
    """Detect which part this local file represents.
    Returns part name string (e.g., '1', '2', '001', 'المقدمة', 'الكتاب') or None."""
    conn = db_connect()
    c = conn.cursor()
    c.execute("SELECT filename, path FROM books WHERE id=?", (book_id,))
    row = c.fetchone()
    conn.close()
    if not row:
        return None

    filename, path = row

    # Try filename pattern: 001.htm -> part "1" or "001"
    m = re.match(r'^(\d+)\.(?:htm|html)$', filename, re.I)
    if m:
        part_num = m.group(1)
        # Normalize to string without leading zeros for matching
        return part_num

    # Try filename without extension for non-numeric parts (e.g., المقدمة.htm -> المقدمة)
    m = re.match(r'^([^.]+)\.(?:htm|html)$', filename, re.I)
    if m:
        part_name = m.group(1)
        # If it's a known part name (like المقدمة, الكتاب, etc.), use it as-is
        # Otherwise try to extract numeric part from it
        if part_name.isdigit():
            return part_name
        # Check if it contains a number
        num_match = re.search(r'(\d+)', part_name)
        if num_match:
            return num_match.group(1)
        # Return the filename without extension as the part identifier
        return part_name

    # Try PartName span in first slide
    conn = db_connect()
    c = conn.cursor()
    c.execute("SELECT html_content FROM slides WHERE book_id=? ORDER BY slide_number LIMIT 3", (book_id,))
    for (html,) in c.fetchall():
        # Look for جـ N or الجزء N or ج 1 or جزء 1
        pm = re.search(r'ج[ـ]?\s*(\d+)', html)
        if pm:
            conn.close()
            return pm.group(1)
        pm = re.search(r'الجزء\s*(?:ال)?\s*(\d+)', html)
        if pm:
            conn.close()
            return pm.group(1)
    conn.close()

    return None


def compute_sort_num(label):
    """Used only for ordering books nicely in the tree (display concern) —
    not part of the TOC-matching pipeline."""
    if label and str(label).isdigit():
        return int(label)
    return 0


# ═══════════════════════════════════════════════════════════════
#  LIBRARY SCANNER
# ═══════════════════════════════════════════════════════════════

def scan_library():
    """Scan the books directory for new/changed/removed HTML files.
    Purely local — no API calls, no embedding generation whatsoever.
    Embeddings are handled separately by _run_embedding_job()."""
    if not BOOKS_DIR.exists():
        return {'total': 0, 'added': 0, 'updated': 0, 'removed': 0,
                'unchanged': 0, 'errors': 0, 'missing_dir': True}

    conn = get_vec_conn() if VEC_AVAILABLE else db_connect()
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    c = conn.cursor()

    # books.path is stored RELATIVE to BOOKS_DIR (see get_book_folder /
    # get_book_id_by_path below for the read-side counterpart) so that
    # renaming or moving the parent folder — or moving the whole app to
    # another machine — never invalidates the stored value. Only
    # books.path itself is relative; `filepath` below stays the real,
    # absolute path on disk for every filesystem operation (stat, open,
    # parse_book, etc.) — nothing else changes.
    c.execute("SELECT id, path, mtime, size, folder FROM books")
    existing = {row[1]: {'id': row[0], 'mtime': row[2], 'size': row[3], 'folder': row[4]} for row in c.fetchall()}

    html_files = [p for p in BOOKS_DIR.rglob('*')
                  if p.is_file() and p.suffix.lower() in HTML_SUFFIXES]

    seen_paths = set()
    stats = {'added': 0, 'updated': 0, 'removed': 0, 'unchanged': 0, 'errors': 0}
    # Multiple books/volumes commonly share one folder (a multi-part
    # book's .htm files all sit next to the same metadata.db), so cache
    # the has_db result per folder within this scan instead of re-running
    # find_shamela_db()'s disk globbing + SQLite validation once per book.
    folder_has_db_cache = {}

    def _folder_has_db(folder_abs_path):
        key = str(folder_abs_path)
        if key not in folder_has_db_cache:
            folder_has_db_cache[key] = bool(find_shamela_db(folder_abs_path))
        return folder_has_db_cache[key]

    for filepath in html_files:
        path_str = filepath.relative_to(BOOKS_DIR).as_posix()  # was: str(filepath)
        seen_paths.add(path_str)
        try:
            st = filepath.stat()
            mtime, size = st.st_mtime, st.st_size
            prev = existing.get(path_str)
            folder = str(filepath.parent.name)

            if prev and prev['mtime'] == mtime and prev['size'] == size:
                stats['unchanged'] += 1
                continue

            data = parse_book(filepath)
            has_db_val = int(_folder_has_db(filepath.parent))

            if prev:
                book_id = prev['id']
                c.execute("DELETE FROM headings WHERE book_id=?", (book_id,))
                c.execute("DELETE FROM toc_imported_books WHERE book_id=?", (book_id,))
                c.execute("DELETE FROM slides WHERE book_id=?", (book_id,))
                c.execute("DELETE FROM search_index WHERE book_id=?", (book_id,))
                c.execute("DELETE FROM search_index_scope WHERE book_id=?", (book_id,))
                # Slides are about to be re-inserted with new AUTOINCREMENT
                # ids, so any existing embeddings/vec_embeddings rows for
                # this book point at slide ids that are about to stop
                # existing — clean them up now rather than leaving them as
                # orphans. The embedding run will re-embed this book's
                # slides from scratch afterward.
                c.execute("DELETE FROM embeddings WHERE book_id=?", (book_id,))
                if VEC_AVAILABLE:
                    c.execute("DELETE FROM vec_embeddings WHERE book_id=?", (book_id,))
                    _vec_bin_delete(c, book_id)
                c.execute(
                    "UPDATE books SET title=?, filename=?, slide_count=?, mtime=?, size=?, folder=?, has_db=?, embedded_count=0 WHERE id=?",
                    (data['title'], filepath.name, len(data['slides']), mtime, size, folder, has_db_val, book_id)
                )
                stats['updated'] += 1
            else:
                c.execute(
                    "INSERT INTO books (title, filename, path, slide_count, mtime, size, folder, has_db) VALUES (?,?,?,?,?,?,?,?)",
                    (data['title'], filepath.name, path_str, len(data['slides']), mtime, size, folder, has_db_val)
                )
                book_id = c.lastrowid
                stats['added'] += 1

            heading_rows = []
            search_rows = []
            for slide in data['slides']:
                c.execute(
                    "INSERT INTO slides (book_id, slide_number, html_content, plain_text) VALUES (?,?,?,?)",
                    (book_id, slide['number'], slide['html'], slide['text'])
                )
                slide_id = c.lastrowid

                for level, htext, anchor in slide.get('headings', []):
                    heading_rows.append((book_id, slide_id, level, htext, anchor))
                    norm = normalize_arabic(htext)
                    if norm:
                        search_rows.append((norm, book_id, slide_id, htext, 'inline'))

                if slide['text']:
                    norm_body = normalize_arabic(slide['text'])
                    if norm_body:
                        search_rows.append((norm_body, book_id, slide_id, '', 'body'))

            if heading_rows:
                c.executemany(
                    "INSERT INTO headings (book_id, slide_id, level, text, anchor_id, source) VALUES (?,?,?,?,?,'inline')",
                    heading_rows
                )
            if search_rows:
                c.executemany(
                    "INSERT INTO search_index (normalized_text, book_id, slide_id, heading_text, source) VALUES (?,?,?,?,?)",
                    search_rows
                )
                c.executemany(
                    "INSERT OR IGNORE INTO search_index_scope (slide_id, book_id, source) VALUES (?,?,?)",
                    [(row[2], row[1], row[4]) for row in search_rows]
                )

            m = re.match(r'^(\d+)\.(?:htm|html)$', filepath.name, re.I)
            part_label = m.group(1) if m else None
            sort_num = compute_sort_num(part_label)
            c.execute("UPDATE books SET part_label=?, sort_num=? WHERE id=?", (part_label, sort_num, book_id))

        except Exception as e:
            print(f"Error parsing {filepath}: {e}")
            stats['errors'] += 1

    removed_paths = set(existing.keys()) - seen_paths
    removed_folders = set()
    for path_str in removed_paths:
        book_id = existing[path_str]['id']
        removed_folders.add(existing[path_str].get('folder'))
        c.execute("DELETE FROM headings WHERE book_id=?", (book_id,))
        c.execute("DELETE FROM toc_imported_books WHERE book_id=?", (book_id,))
        c.execute("DELETE FROM slides WHERE book_id=?", (book_id,))
        c.execute("DELETE FROM search_index WHERE book_id=?", (book_id,))
        c.execute("DELETE FROM search_index_scope WHERE book_id=?", (book_id,))
        c.execute("DELETE FROM embeddings WHERE book_id=?", (book_id,))
        if VEC_AVAILABLE:
            c.execute("DELETE FROM vec_embeddings WHERE book_id=?", (book_id,))
            _vec_bin_delete(c, book_id)
        c.execute("DELETE FROM books WHERE id=?", (book_id,))
        delete_pdf_links_for_book(book_id)
        stats['removed'] += 1

    # toc/{folder}.html is shared by every part of a multi-part book (see
    # import_toc_for_book_local), so it's only safe to delete once NO book
    # row references that folder anymore — deleting a single part's HTML
    # file must not take out the TOC file the remaining parts still need.
    stats['toc_files_removed'] = 0
    for folder_name in removed_folders:
        if not folder_name:
            continue
        c.execute("SELECT COUNT(*) FROM books WHERE folder=?", (folder_name,))
        remaining = c.fetchone()[0]
        if remaining == 0:
            toc_path = find_local_toc_file(folder_name)
            if toc_path:
                try:
                    toc_path.unlink()
                    stats['toc_files_removed'] += 1
                    print(f"[INFO] Removed orphaned TOC file: {toc_path}")
                except OSError as e:
                    print(f"[WARN] Failed to remove orphaned TOC file {toc_path}: {e}")

    conn.commit()
    conn.close()

    stats['total'] = len(html_files)
    stats['missing_dir'] = False
    return stats


# ═══════════════════════════════════════════════════════════════
#  SHAMELA .DB DETECTION & VALIDATION  (ported verbatim from Mistral)
# ═══════════════════════════════════════════════════════════════

def validate_shamela_db(db_path):
    try:
        conn = sqlite3.connect(str(db_path))
        c = conn.cursor()
        c.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {row[0].lower() for row in c.fetchall()}
        if not {'page', 'title'}.issubset(tables):
            return False, "Missing tables (page, title)"
        c.execute("PRAGMA table_info(page)")
        page_cols = {row[1].lower() for row in c.fetchall()}
        if not {'id', 'part', 'page'}.issubset(page_cols):
            return False, "Missing columns in page table"
        c.execute("PRAGMA table_info(title)")
        title_cols = {row[1].lower() for row in c.fetchall()}
        if not {'id', 'page', 'parent'}.issubset(title_cols):
            return False, "Missing columns in title table"
        conn.close()
        return True, None
    except Exception as e:
        return False, str(e)


def find_shamela_db(folder_path):
    """Find a valid Shamela .db file in the given folder.
    Tries common names like 2864.db, metadata.db, or any .db file."""
    if not folder_path or not folder_path.exists():
        return None

    # Try specific patterns first
    common_names = ['metadata.db', 'shamela.db', 'toc.db']
    for name in common_names:
        db_path = folder_path / name
        if db_path.exists():
            is_valid, _ = validate_shamela_db(db_path)
            if is_valid:
                return db_path

    # Try any .db file
    for db_path in folder_path.glob("*.db"):
        is_valid, _ = validate_shamela_db(db_path)
        if is_valid:
            return db_path
    return None


def get_book_folder(book_id):
    """Return the real, absolute folder Path on disk for this book.
    books.path is stored relative to BOOKS_DIR (see scan_library), so it
    is reconstructed here — this is the one place that matters, since
    every caller (find_shamela_db, mkdir, .save()) treats the result as
    a real filesystem path."""
    conn = db_connect()
    c = conn.cursor()
    c.execute("SELECT path FROM books WHERE id=?", (book_id,))
    row = c.fetchone()
    conn.close()
    if row:
        return (BOOKS_DIR / row[0]).resolve().parent
    return None


def get_book_id_by_path(filepath):
    """Look up a book by its real, absolute filesystem path — converts
    to the same BOOKS_DIR-relative form used in the path column before
    querying."""
    try:
        rel = Path(filepath).resolve().relative_to(BOOKS_DIR).as_posix()
    except ValueError:
        return None  # filepath isn't under BOOKS_DIR at all
    conn = db_connect()
    c = conn.cursor()
    c.execute("SELECT id FROM books WHERE path=?", (rel,))
    row = c.fetchone()
    conn.close()
    return row[0] if row else None


def is_single_volume_book(book_id):
    """Determine if a book is single-volume by consulting its Shamela .db
    directly, rather than where the local file happens to sit on disk.

    Rule: count the DISTINCT non-null/non-empty values in the .db's
    page.part column. More than one distinct value -> multi-part (the
    publisher's own db distinguishes parts, and the user's local files are
    split to mirror those same part boundaries 1:1). Zero or one distinct
    value -> single-volume.

    This replaces the old folder-location heuristic (subfolder = multi-part,
    flat in books/ = single-volume), which broke for books whose .db
    legitimately has only one part value but happens to live in a
    subfolder for organizational reasons, or vice versa. The .db is the
    authoritative source for this because it was generated by Shamela's own
    export tool, which already knows the book's true structure.

    Falls back to single-volume (True) if no .db can be found/read at all,
    matching the previous function's safe-default behavior.
    """
    book_folder = get_book_folder(book_id)
    if not book_folder:
        return True  # Default to single-volume if we can't determine

    db_path = find_shamela_db(book_folder)
    if not db_path:
        return True  # No .db to consult — safest default, as before

    return is_single_volume_db(db_path)


def is_single_volume_db(db_path):
    """Check if .db file represents a single-volume book (all parts are NULL)."""
    try:
        conn = sqlite3.connect(str(db_path))
        c = conn.cursor()
        c.execute("SELECT DISTINCT part FROM page WHERE part IS NOT NULL AND part != ''")
        parts = [row[0] for row in c.fetchall()]
        conn.close()

        # If no non-NULL/empty parts found, it's single-volume
        if not parts:
            return True
        return False
    except Exception:
        # Bug 5 fix: previously returned False (misleading "multi-part")
        # on any read/connect failure, contradicting this function's own
        # documented safe default. Matches is_single_volume_book's
        # documented fallback of True for a genuinely corrupt/unreadable
        # .db file.
        return True


# ═══════════════════════════════════════════════════════════════
#  SHAMELA.WS FETCHING  (ported verbatim from Mistral)
# ═══════════════════════════════════════════════════════════════

PAGE_TOLERANCE = 2

SHAMELA_TOC_SELECTOR = "div.s-nav-head + ul > li"
SHAMELA_BOOK_ID_RE = re.compile(r'(?:shamela\.ws/book/)?(\d+)(?:/(\d+))?')
SHAMELA_PAGE_HREF_RE = re.compile(r'/book/\d+/(\d+)')

# Matches both single and double quotes for class attribute
LOCAL_PAGENUMBER_SPAN_RE = re.compile(r"<span\s+class\s*=\s*['\"]PageNumber['\"]>\s*\(\s*ص\s*:\s*(\d+)\s*\)\s*</span>", re.IGNORECASE)


def extract_shamela_book_id(raw):
    raw = (raw or '').strip()
    match = SHAMELA_BOOK_ID_RE.search(raw)
    if match:
        return (match.group(1), match.group(2))
    return (None, None)


def fetch_shamela_toc(shamela_id):
    book_id, part_id = extract_shamela_book_id(shamela_id)
    if not book_id:
        return []

    url = f"https://shamela.ws/book/{book_id}"
    try:
        resp = requests.get(url, headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept-Language': 'ar,en;q=0.8',
        }, timeout=FETCH_TIMEOUT)
        resp.raise_for_status()
    except requests.RequestException as e:
        print(f"[ERROR] Failed to fetch {url}: {e}")
        return []

    soup = BeautifulSoup(resp.text, 'lxml')
    top_items = soup.select(SHAMELA_TOC_SELECTOR)
    entries = []

    def walk(items, level):
        for li in items:
            link = li.find('a', href=True)
            if not link:
                continue
            href = link.get('href', '')
            page_match = SHAMELA_PAGE_HREF_RE.search(href)
            if not page_match:
                continue
            text = link.get_text(strip=True)
            if text:
                entries.append({
                    'level': level,
                    'text': text,
                    'abs_page': int(page_match.group(1))
                })
            sub_ul = li.find('ul', recursive=False)
            if sub_ul:
                walk(sub_ul.find_all('li', recursive=False), level + 1)

    if top_items:
        walk(top_items, 1)
    else:
        for link in soup.find_all('a', href=True):
            href = link['href']
            if f'/book/{book_id}/' not in href:
                continue
            page_match = SHAMELA_PAGE_HREF_RE.search(href)
            text = link.get_text(strip=True)
            if page_match and text:
                entries.append({
                    'level': 1,
                    'text': text,
                    'abs_page': int(page_match.group(1))
                })

    return entries


# ═══════════════════════════════════════════════════════════════
#  SYNTHETIC ANCHOR INJECTION  (ported verbatim from Mistral)
# ═══════════════════════════════════════════════════════════════

def inject_synthetic_anchor(html_content, heading_text, anchor_id):
    if not html_content or not heading_text:
        return html_content
    try:
        soup = BeautifulSoup(f'<div id="temp-wrapper">{html_content}</div>', 'lxml')
        wrapper = soup.find('div', id='temp-wrapper')
        norm_heading = normalize_arabic(heading_text)
        if not norm_heading:
            return html_content

        injected = False

        # First, try to find exact or partial match in text nodes
        for text_node in wrapper.find_all(string=True):
            if text_node.parent.name in ('script', 'style'):
                continue
            node_text = str(text_node).strip()
            if not node_text:
                continue
            norm_node = normalize_arabic(node_text)
            # Check if heading is contained in this node (exact or as substring)
            if norm_heading in norm_node or norm_node in norm_heading:
                span = soup.new_tag('span', id=anchor_id, style='display:none')
                text_node.parent.insert_before(span)
                injected = True
                break

        if not injected:
            # Try in element text content
            for elem in wrapper.find_all(['p', 'span', 'div', 'font', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6']):
                if elem.name in ('script', 'style'):
                    continue
                elem_text = elem.get_text(strip=True)
                if not elem_text:
                    continue
                norm_elem = normalize_arabic(elem_text)
                if norm_heading in norm_elem or norm_elem in norm_heading:
                    span = soup.new_tag('span', id=anchor_id, style='display:none')
                    elem.insert_before(span)
                    injected = True
                    break

        if not injected:
            # Try partial matching with word boundaries
            heading_words = norm_heading.split()
            if len(heading_words) > 0:
                for text_node in wrapper.find_all(string=True):
                    if text_node.parent.name in ('script', 'style'):
                        continue
                    node_text = str(text_node).strip()
                    if not node_text:
                        continue
                    norm_node = normalize_arabic(node_text)
                    node_words = norm_node.split()
                    # Check if first few words match
                    for i in range(min(3, len(heading_words))):
                        if heading_words[i] in node_words:
                            span = soup.new_tag('span', id=anchor_id, style='display:none')
                            text_node.parent.insert_before(span)
                            injected = True
                            break
                    if injected:
                        break

        if not injected:
            # Fallback: insert at the beginning of PageText or after PageHead
            page_text = wrapper.find('div', class_='PageText')
            if page_text:
                page_head = page_text.find('div', class_='PageHead')
                if page_head:
                    span = soup.new_tag('span', id=anchor_id, style='display:none')
                    page_head.insert_after(span)
                else:
                    span = soup.new_tag('span', id=anchor_id, style='display:none')
                    page_text.insert(0, span)
            else:
                span = soup.new_tag('span', id=anchor_id, style='display:none')
                wrapper.insert(0, span)

        return ''.join(str(child) for child in wrapper.children)
    except Exception as e:
        print(f"[WARN] Failed to inject anchor for '{heading_text[:40]}...': {e}")
        return html_content


# ═══════════════════════════════════════════════════════════════
#  LOCAL TOC IMPORT  (new, additive — reads a Shamela book-page HTML file
#  saved to disk instead of live-fetching shamela.ws. Produces the exact
#  same entry shape as fetch_shamela_toc() — {'level','text','abs_page'} —
#  so it can be fed into the same downstream matching logic without any
#  duplication or divergence from the already-verified Shamela-import path.)
# ═══════════════════════════════════════════════════════════════

TOC_DIR = (BASE_DIR / 'toc').resolve()

# The TOC tree on a saved Shamela book page lives under a "betaka-index"
# block as nested <ul><li> elements. Each heading <li> carries a
# data-id="<title.id>" attribute on its expand-button <a>, and a sibling
# <a href="https://shamela.ws/book/<book_id>/<abs_page>">heading text</a>
# whose trailing path segment is the heading's absolute page id — the same
# value found in title.page / page.id in the .db. Nesting depth in the
# HTML mirrors title.parent, but we don't even need to rely on that: the
# data-id is title.id itself, an exact, unambiguous join key.
LOCAL_TOC_PAGE_HREF_RE = re.compile(r'/book/\d+/(\d+)')


def find_local_toc_file(book_title):
    """Look up toc/{book_title}.html (or .htm) for the given book title."""
    if not book_title:
        return None
    for suffix in ('.html', '.htm'):
        candidate = TOC_DIR / f"{book_title}{suffix}"
        if candidate.exists():
            return candidate
    return None


def parse_local_toc_html(filepath):
    """Parse a locally saved Shamela book-page HTML file into the same
    entry list shape fetch_shamela_toc() returns: [{'level','text',
    'abs_page'}, ...], in document order (top-to-bottom, depth-first —
    matching the book's natural reading order, exactly like the live
    fetch's recursive walk)."""
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            raw_html = f.read()
    except Exception as e:
        print(f"[ERROR] Failed to read local TOC file {filepath}: {e}")
        return []

    soup = BeautifulSoup(raw_html, 'lxml')
    index_block = soup.find('div', class_='betaka-index')
    if not index_block:
        return []

    top_ul = index_block.find('ul', recursive=False)
    if not top_ul:
        return []

    entries = []

    def walk(ul, level):
        for li in ul.find_all('li', recursive=False):
            # A heading <li> has its own direct <a href="...{abs_page}">
            # text link (there may also be a [+] expand-button <a>
            # alongside it — that one has no usable page href, so the
            # regex match below naturally skips it).
            heading_link = None
            for a in li.find_all('a', href=True, recursive=False):
                if LOCAL_TOC_PAGE_HREF_RE.search(a['href']):
                    heading_link = a
                    break
            if heading_link:
                page_match = LOCAL_TOC_PAGE_HREF_RE.search(heading_link['href'])
                text = heading_link.get_text(strip=True)
                if text and page_match:
                    entries.append({
                        'level': level,
                        'text': text,
                        'abs_page': int(page_match.group(1)),
                    })
            sub_ul = li.find('ul', recursive=False)
            if sub_ul:
                walk(sub_ul, level + 1)

    walk(top_ul, 1)
    return entries


def parse_local_toc_author(filepath):
    """Extract the author name from the book-info card in a locally saved
    Shamela book-page HTML file. The card lives in the <div> immediately
    following the <h3>بطاقة الكتاب وفهرس الموضوعات</h3> heading, as a set
    of "label: value" lines separated by <br> tags (not a labelled
    span/PageText structure — confirmed against an actual saved file).

    Example of the relevant lines inside that div:
        الكتاب: الكلم الطيب
        المؤلف: تقي الدين أبو العباس ... ابن تيمية الحراني الحنبلي الدمشقي (ت ٧٢٨هـ)
        تحقيق: ...

    Returns None if the file, the info div, or the المؤلف line itself can't
    be found, so callers can leave author untouched rather than overwrite
    existing data with a false negative."""
    if not filepath:
        return None
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            raw_html = f.read()
    except Exception as e:
        print(f"[WARN] Failed to read TOC file for author extraction {filepath}: {e}")
        return None

    soup = BeautifulSoup(raw_html, 'lxml')
    h3 = soup.find('h3', string=re.compile('بطاقة الكتاب'))
    info_div = h3.find_next('div') if h3 else None
    if not info_div:
        return None

    for line in info_div.get_text('\n').split('\n'):
        line = line.strip()
        if line.startswith('المؤلف:') or line.startswith('المؤلف :'):
            author = line.split(':', 1)[1].strip()
            # Drop a trailing death-date parenthetical, e.g. "(ت ٧٢٨هـ)".
            author = re.sub(r'\(ت[^)]*\)\s*$', '', author).strip()
            return author or None

    return None


# Matches Shamela's own category breadcrumb link, e.g.:
#   <a href="https://shamela.ws/category/26">التراجم والطبقات</a>
# Verified against all 425 files under toc/ before adding this: every
# single file has exactly one occurrence of this pattern on the page (no
# zeros, no duplicates/ambiguity), and the 25 distinct labels seen are
# all legitimate Shamela subject-category names matching the ones the
# one-time migration already assigned -- so, unlike an untested regex,
# a first-match search here is confirmed safe rather than assumed safe.
# (The book-info card that parse_local_toc_author reads from was also
# checked as a possible source, since it would have been a more
# structurally precise match consistent with parse_local_toc_author's
# own approach -- but it has no category/التصنيف line at all in any of
# the 425 files, so this whole-page link is the only source available.)
LOCAL_TOC_CATEGORY_RE = re.compile(r'category/\d+"[^>]*>([^<]+)')


def parse_local_toc_category(filepath):
    """Extract Shamela's own subject-category breadcrumb label from a
    locally saved Shamela book-page HTML file (see LOCAL_TOC_CATEGORY_RE
    above). Same file already read for parse_local_toc_author -- this is
    a second, independent extraction from a different part of the page.

    Returns None if the file or the category/<id> pattern can't be
    found, so callers can leave category untouched rather than overwrite
    existing data with a false negative."""
    if not filepath:
        return None
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            raw_html = f.read()
    except Exception as e:
        print(f"[WARN] Failed to read TOC file for category extraction {filepath}: {e}")
        return None

    match = LOCAL_TOC_CATEGORY_RE.search(raw_html)
    return match.group(1).strip() if match else None


# ═══════════════════════════════════════════════════════════════
#  TOC IMPORT (PER-PART, DB-BASED)  (ported verbatim from Mistral —
#  the only addition is mirroring inserted headings into search_index,
#  tagged source='imported', so they stay searchable; this never changes
#  *which* slide a heading is matched/placed on)
# ═══════════════════════════════════════════════════════════════

# ── Import matching helpers ──
# Added to (1) tell apart slides that share one printed page number and
# (2) avoid re-adding a heading the slide already carries as an inline
# heading. Both are no-ops for books without those situations, which then
# follow exactly the original matching path.

def _page_occurrence_map(page_rows):
    """page.id -> (rank, count) among .db rows sharing the same (part,
    printed page). page_rows must be ordered by id, as both importers do."""
    groups = {}
    for page_id, part, seq_page, _number in page_rows:
        groups.setdefault((str(part) if part else None, seq_page), []).append(page_id)
    occ = {}
    for ids in groups.values():
        for rank, pid in enumerate(ids):
            occ[pid] = (rank, len(ids))
    return occ


def _group_slides_by_page(slides_with_page):
    """printed page -> [slides in slide_number order]."""
    groups = {}
    for sl in slides_with_page:
        groups.setdefault(sl['page'], []).append(sl)
    return groups


def _pick_slide_for_page(page, entry, page_lookup, page_slides, page_occurrence):
    """Slide for an exact printed-page hit. When several .db rows share the
    printed page AND the local file has the same number of slides for it,
    the entry's n-th row maps to the n-th slide. Otherwise this is the
    original page_lookup result (the last slide carrying that number)."""
    rc = page_occurrence.get(entry.get('abs_page_id'))
    if rc and rc[1] > 1:
        group = page_slides.get(page)
        if group and len(group) == rc[1]:
            return group[rc[0]]
    return page_lookup[page]


def _heading_dup_key(text):
    t = normalize_arabic(text)
    t = re.sub(r'[0-9]+', '', t)               # footnote markers like (1)
    t = re.sub(r'[{}\u2018\u2019\u201C\u201D"\'\-\u2013\u2014]', '', t)
    # Whitespace is dropped entirely: inline text read with get_text(strip=True)
    # loses the spaces around footnote markers ("باب(1)قول"), TOC text keeps them.
    return re.sub(r'\s+', '', t)


def _load_inline_heading_keys(c, book_id):
    """slide_id -> [dup keys] of the book's inline (source-HTML) headings."""
    keys = {}
    c.execute("SELECT slide_id, text FROM headings WHERE book_id=? AND source='inline'", (book_id,))
    for slide_id, text in c.fetchall():
        k = _heading_dup_key(text)
        if k:
            keys.setdefault(slide_id, []).append(k)
    return keys


def _dup_of_inline(inline_keys, slide_id, text):
    """True if the slide already has an inline heading for this TOC text:
    equal, or (for longer texts) one contained in the other -- inline
    spans are sometimes cut short of the full title."""
    k = _heading_dup_key(text)
    if not k:
        return False
    for ik in inline_keys.get(slide_id, ()):
        if ik == k:
            return True
        if min(len(ik), len(k)) >= 12 and (ik in k or k in ik):
            return True
    return False


def import_toc_for_book(book_id, shamela_id):
    """Import TOC for a single part or single-volume book using local .db as page map.

    Flow:
    1. Determine if single-volume or multi-part book
    2. Find .db in parent folder
    3. Fetch Shamela TOC (whole book)
    4. Build mapping from absolute page numbers to (part, sequential_page) from .db
    5. For single-volume: import ALL TOC entries
       For multi-part: filter TOC entries to only those belonging to THIS part
    6. Map sequential page numbers to local slide page numbers
    7. Match each entry to local slides by printed page number
    8. Insert headings for this part only
    """
    # ── Step 1: Determine book type and local part ──
    book_folder = get_book_folder(book_id)
    if not book_folder:
        return {'status': 'error', 'message': 'تعذر تحديد مجلد الكتاب'}

    # Check if this is a single-volume book (standalone in books/ folder)
    is_single_volume = is_single_volume_book(book_id)

    if is_single_volume:
        # For single-volume books, we don't need a part number
        local_part = None
        print(f"[INFO] Book {book_id} detected as single-volume")
    else:
        # For multi-part books, detect the part from filename or content
        local_part = detect_local_part_name(book_id)
        if not local_part:
            return {'status': 'error', 'message': 'تعذر تحديد رقم الجزء من اسم الملف'}
        print(f"[INFO] Local file detected as part: '{local_part}'")

    # ── Step 2: Find .db ──
    db_path = find_shamela_db(book_folder)
    if not db_path:
        return {
            'status': 'error',
            'message': 'لم يتم العثور على قاعدة بيانات Shamela في مجلد الكتاب. '
                      'يرجى وضع ملف .db في نفس المجلد أو الضغط على "ربط قاعدة بيانات".'
        }

    is_valid, error = validate_shamela_db(db_path)
    if not is_valid:
        return {'status': 'error', 'message': f'قاعدة البيانات غير صالحة: {error}'}

    # ── Step 3: Build comprehensive mapping from .db ──
    s_conn = sqlite3.connect(str(db_path))
    s_c = s_conn.cursor()

    # Get all page entries: id, part, page (sequential), number
    s_c.execute("SELECT id, part, page, number FROM page WHERE page IS NOT NULL ORDER BY id")
    page_rows = s_c.fetchall()

    # Get all title entries: id, page (ref to page.id), parent
    s_c.execute("SELECT id, page, parent FROM title ORDER BY id")
    title_rows = s_c.fetchall()

    s_conn.close()

    # Build mapping: absolute_page_id -> (part, sequential_page)
    abs_page_map = {}
    for page_id, part, seq_page, number in page_rows:
        abs_page_map[page_id] = (str(part) if part else None, seq_page)

    # Build title info: title_id -> (page_id, parent_id)
    title_info = {}
    for title_id, page_id, parent_id in title_rows:
        title_info[title_id] = (page_id, parent_id)

    print(f"[INFO] .db has {len(abs_page_map)} pages and {len(title_info)} titles")

    # ── Step 4: Fetch Shamela TOC ──
    book_id_input, _ = extract_shamela_book_id(shamela_id)
    if not book_id_input:
        return {'status': 'error', 'message': 'معرف الشاملة غير صالح'}

    toc_entries = fetch_shamela_toc(book_id_input)
    if not toc_entries:
        return {'status': 'error', 'message': 'لم يتم العثور على فهرس في الشاملة'}

    print(f"[INFO] Shamela TOC has {len(toc_entries)} entries")

    # ── Step 5: Filter TOC entries ──
    # For single-volume: import ALL entries
    # For multi-part: filter to THIS part only
    part_entries = []
    unmatched_pages = []

    for entry in toc_entries:
        abs_page_id = entry['abs_page']

        if abs_page_id not in abs_page_map:
            unmatched_pages.append(entry)
            continue

        db_part, seq_page = abs_page_map[abs_page_id]

        if is_single_volume:
            # Single-volume: import ALL entries (no part filtering)
            part_entries.append({
                'level': entry['level'],
                'text': entry['text'],
                'abs_page_id': abs_page_id,
                'seq_page': seq_page,
            })
        else:
            # Multi-part: filter to THIS part only
            # Use normalize_part for consistent comparison
            db_part_norm = normalize_part(db_part)
            local_part_norm = normalize_part(local_part)

            if db_part_norm == local_part_norm:
                part_entries.append({
                    'level': entry['level'],
                    'text': entry['text'],
                    'abs_page_id': abs_page_id,
                    'seq_page': seq_page,
                })

    if is_single_volume:
        print(f"[INFO] Single-volume: importing all {len(part_entries)} TOC entries")
    else:
        print(f"[INFO] Filtered to {len(part_entries)} entries for part '{local_part}'")

    if not part_entries:
        if is_single_volume:
            return {
                'status': 'error',
                'message': 'لا توجد عناوين في الفهرس. قد يكون ترقيم الصفحات مختلفاً.'
            }
        else:
            return {
                'status': 'error',
                'message': f'لا توجد عناوين للجزء {local_part} في الفهرس. '
                          f'تأكد من رقم الجزء في اسم الملف أو محتوى الكتاب.'
            }

    # ── Step 6: Get local slides with page numbers ──
    conn = db_connect()
    c = conn.cursor()
    c.execute("SELECT id, slide_number, html_content FROM slides WHERE book_id=? ORDER BY slide_number", (book_id,))
    slides = []
    for sid, snum, html in c.fetchall():
        m = LOCAL_PAGENUMBER_SPAN_RE.search(html[:800])
        page_num = int(m.group(1)) if m else None
        slides.append({'id': sid, 'num': snum, 'page': page_num, 'html': html})
    conn.close()

    slides_with_page = [s for s in slides if s['page'] is not None]
    page_lookup = {s['page']: s for s in slides_with_page}
    page_slides = _group_slides_by_page(slides_with_page)
    page_occurrence = _page_occurrence_map(page_rows)

    print(f"[INFO] Local file has {len(slides)} slides, {len(slides_with_page)} with page numbers")
    if slides_with_page:
        print(f"[INFO] Local page range: {slides_with_page[0]['page']} - {slides_with_page[-1]['page']}")

    # ── Step 7: Match and insert ──
    conn = db_connect()
    c = conn.cursor()

    # Clear old imported headings for THIS part only
    c.execute("DELETE FROM headings WHERE book_id=? AND source='imported'", (book_id,))
    c.execute("DELETE FROM search_index WHERE book_id=? AND source='imported'", (book_id,))
    inline_keys = _load_inline_heading_keys(c, book_id)

    stats = {'inserted': 0, 'exact': 0, 'synthetic': 0, 'unmatched': 0, 'dup_inline': 0}

    def _index_for_search(slide_id, text):
        norm = normalize_arabic(text)
        if norm:
            c.execute(
                "INSERT INTO search_index (normalized_text, book_id, slide_id, heading_text, source) VALUES (?,?,?,?,'imported')",
                (norm, book_id, slide_id, text)
            )
            c.execute(
                "INSERT OR IGNORE INTO search_index_scope (slide_id, book_id, source) VALUES (?,?,'imported')",
                (slide_id, book_id)
            )

    for entry in part_entries:
        # The seq_page from .db is the sequential page number within the part
        # This should match the page numbers in the local HTM file
        target_seq_page = entry['seq_page']

        if target_seq_page is None:
            stats['unmatched'] += 1
            continue

        matched = False

        # Try exact match first
        if target_seq_page in page_lookup:
            target_slide = _pick_slide_for_page(target_seq_page, entry, page_lookup, page_slides, page_occurrence)
            if _dup_of_inline(inline_keys, target_slide['id'], entry['text']):
                # Slide already carries this heading inline; counted as matched
                stats['dup_inline'] += 1
            else:
                c.execute(
                    "INSERT INTO headings (book_id, slide_id, level, text, anchor_id, source) VALUES (?,?,?,?,?,'imported')",
                    (book_id, target_slide['id'], entry['level'], entry['text'], '')
                )
                _index_for_search(target_slide['id'], entry['text'])
            stats['inserted'] += 1
            stats['exact'] += 1
            matched = True
        else:
            # Try with tolerance
            for delta in range(-PAGE_TOLERANCE, PAGE_TOLERANCE + 1):
                pg = target_seq_page + delta
                if pg in page_lookup:
                    if _dup_of_inline(inline_keys, page_lookup[pg]['id'], entry['text']):
                        stats['dup_inline'] += 1
                    else:
                        c.execute(
                            "INSERT INTO headings (book_id, slide_id, level, text, anchor_id, source) VALUES (?,?,?,?,?,'imported')",
                            (book_id, page_lookup[pg]['id'], entry['level'], entry['text'], '')
                        )
                        _index_for_search(page_lookup[pg]['id'], entry['text'])
                    stats['inserted'] += 1
                    stats['exact'] += 1
                    matched = True
                    break

        if not matched:
            # Nearest slide fallback
            best = None
            best_diff = float('inf')
            for s in slides_with_page:
                diff = abs(s['page'] - target_seq_page) if s['page'] else 999
                if diff < best_diff:
                    best_diff = diff
                    best = s

            if best and best_diff <= 5:
                aid = f"synth-{best['id']}-{stats['synthetic']}"
                new_html = inject_synthetic_anchor(best['html'], entry['text'], aid)
                if new_html != best['html']:
                    c.execute("UPDATE slides SET html_content=? WHERE id=?", (new_html, best['id']))
                c.execute(
                    "INSERT INTO headings (book_id, slide_id, level, text, anchor_id, source) VALUES (?,?,?,?,?,'imported')",
                    (book_id, best['id'], entry['level'], entry['text'], aid)
                )
                _index_for_search(best['id'], entry['text'])
                stats['inserted'] += 1
                stats['synthetic'] += 1
            else:
                stats['unmatched'] += 1

    if stats['dup_inline']:
        print(f"[INFO] {stats['dup_inline']} TOC entries already present as inline headings (not re-added)")
    c.execute("UPDATE books SET shamela_id=? WHERE id=?", (str(book_id_input), book_id))
    conn.commit()
    conn.close()

    return {
        'status': 'ok',
        'source': 'db',
        'matched': stats['inserted'],
        'exact': stats['exact'],
        'synthetic': stats['synthetic'],
        'unmatched': stats['unmatched'] + len(unmatched_pages),
        'total': len(toc_entries),
        'part': local_part,
        'part_entries': len(part_entries),
    }


# ═══════════════════════════════════════════════════════════════
#  TOC IMPORT — LOCAL HTML SOURCE (new, additive)
#
#  Identical in every respect to import_toc_for_book() above — same book-
#  type detection, same .db page-map, same part filtering, same page-
#  matching/tolerance/synthetic-anchor logic, same headings/search_index
#  writes — except step 4 reads toc/{book_title}.html from disk via
#  parse_local_toc_html() instead of live-fetching shamela.ws via
#  fetch_shamela_toc(). Kept as a fully separate function (rather than
#  refactored to share code with import_toc_for_book) specifically so the
#  existing, already-verified Shamela-import path is never touched.
# ═══════════════════════════════════════════════════════════════

def import_toc_for_book_local(book_id):
    """Import TOC for a single part or single-volume book from a locally
    saved Shamela book-page HTML file (toc/{book_title}.html), using the
    local .db as the page map — same algorithm as import_toc_for_book(),
    different TOC source."""
    # ── Step 1: Determine book type and local part ──
    book_folder = get_book_folder(book_id)
    if not book_folder:
        return {'status': 'error', 'message': 'تعذر تحديد مجلد الكتاب'}

    is_single_volume = is_single_volume_book(book_id)

    if is_single_volume:
        local_part = None
        print(f"[INFO] Book {book_id} detected as single-volume (local TOC)")
    else:
        local_part = detect_local_part_name(book_id)
        if not local_part:
            return {'status': 'error', 'message': 'تعذر تحديد رقم الجزء من اسم الملف'}
        print(f"[INFO] Local file detected as part: '{local_part}' (local TOC)")

    # ── Step 2: Find .db ──
    db_path = find_shamela_db(book_folder)
    if not db_path:
        return {
            'status': 'error',
            'message': 'لم يتم العثور على قاعدة بيانات Shamela في مجلد الكتاب. '
                      'يرجى وضع ملف .db في نفس المجلد أو الضغط على "ربط قاعدة بيانات".'
        }

    is_valid, error = validate_shamela_db(db_path)
    if not is_valid:
        return {'status': 'error', 'message': f'قاعدة البيانات غير صالحة: {error}'}

    # ── Step 3: Build comprehensive mapping from .db ──
    s_conn = sqlite3.connect(str(db_path))
    s_c = s_conn.cursor()
    s_c.execute("SELECT id, part, page, number FROM page WHERE page IS NOT NULL ORDER BY id")
    page_rows = s_c.fetchall()
    s_conn.close()

    abs_page_map = {}
    for page_id, part, seq_page, number in page_rows:
        abs_page_map[page_id] = (str(part) if part else None, seq_page)

    print(f"[INFO] .db has {len(abs_page_map)} pages (local TOC)")

    # ── Step 4: Read the locally saved TOC HTML ──
    conn = db_connect()
    c = conn.cursor()
    # Use books.folder (the subfolder/book name) rather than books.title
    # (the part filename stem like "الكتاب") as the TOC file lookup key.
    # books.folder is shared across all parts of the same multi-part book,
    # so one single toc/{folder}.html file serves every part — no need to
    # maintain one copy per part.
    c.execute("SELECT folder FROM books WHERE id=?", (book_id,))
    row = c.fetchone()
    conn.close()
    if not row:
        return {'status': 'error', 'message': 'تعذر تحديد مجلد الكتاب'}
    book_folder_name = row[0]

    toc_path = find_local_toc_file(book_folder_name)
    if not toc_path:
        return {
            'status': 'error',
            'message': f'لم يتم العثور على ملف الفهرس المحلي. ضع الملف في مجلد '
                      f'"toc" بجانب app.py باسم "{book_folder_name}.html".'
        }

    # ── Author + category extraction (best-effort, independent of
    # TOC-tree parsing below) — same file, different parts of the page.
    # Applied to every part sharing this folder, since one
    # toc/{folder}.html file covers the whole multi-part book, same as
    # the TOC entries themselves. This is the single function both the
    # per-book and bulk-import routes call, so both paths get category
    # assignment automatically going forward — no separate migration
    # step needed for future books. ──
    author = parse_local_toc_author(toc_path)
    category = parse_local_toc_category(toc_path)
    if author or category:
        conn = db_connect()
        if author:
            conn.execute("UPDATE books SET author=? WHERE folder=?", (author, book_folder_name))
        if category:
            conn.execute("UPDATE books SET category=? WHERE folder=?", (category, book_folder_name))
        conn.commit()
        conn.close()

    toc_entries = parse_local_toc_html(toc_path)
    if not toc_entries:
        return {'status': 'error', 'message': 'لم يتم العثور على فهرس صالح داخل ملف الـHTML المحلي.'}

    print(f"[INFO] Local TOC file has {len(toc_entries)} entries")

    # ── Step 5: Filter TOC entries ──
    part_entries = []
    unmatched_pages = []

    for entry in toc_entries:
        abs_page_id = entry['abs_page']

        if abs_page_id not in abs_page_map:
            unmatched_pages.append(entry)
            continue

        db_part, seq_page = abs_page_map[abs_page_id]

        if is_single_volume:
            part_entries.append({
                'level': entry['level'],
                'text': entry['text'],
                'abs_page_id': abs_page_id,
                'seq_page': seq_page,
            })
        else:
            db_part_norm = normalize_part(db_part)
            local_part_norm = normalize_part(local_part)
            if db_part_norm == local_part_norm:
                part_entries.append({
                    'level': entry['level'],
                    'text': entry['text'],
                    'abs_page_id': abs_page_id,
                    'seq_page': seq_page,
                })

    if is_single_volume:
        print(f"[INFO] Single-volume: importing all {len(part_entries)} TOC entries (local)")
    else:
        print(f"[INFO] Filtered to {len(part_entries)} entries for part '{local_part}' (local)")

    if not part_entries:
        if is_single_volume:
            return {
                'status': 'error',
                'message': 'لا توجد عناوين في الفهرس المحلي. قد يكون ترقيم الصفحات مختلفاً.'
            }
        else:
            return {
                'status': 'error',
                'message': f'لا توجد عناوين للجزء {local_part} في الفهرس المحلي. '
                          f'تأكد من رقم الجزء في اسم الملف أو محتوى الكتاب.'
            }

    # ── Step 6: Get local slides with page numbers ──
    conn = db_connect()
    c = conn.cursor()
    c.execute("SELECT id, slide_number, html_content FROM slides WHERE book_id=? ORDER BY slide_number", (book_id,))
    slides = []
    for sid, snum, html in c.fetchall():
        m = LOCAL_PAGENUMBER_SPAN_RE.search(html[:800])
        page_num = int(m.group(1)) if m else None
        slides.append({'id': sid, 'num': snum, 'page': page_num, 'html': html})
    conn.close()

    slides_with_page = [s for s in slides if s['page'] is not None]
    page_lookup = {s['page']: s for s in slides_with_page}
    page_slides = _group_slides_by_page(slides_with_page)
    page_occurrence = _page_occurrence_map(page_rows)

    print(f"[INFO] Local file has {len(slides)} slides, {len(slides_with_page)} with page numbers")
    if slides_with_page:
        print(f"[INFO] Local page range: {slides_with_page[0]['page']} - {slides_with_page[-1]['page']}")

    # ── Step 7: Match and insert ──
    conn = db_connect()
    c = conn.cursor()

    c.execute("DELETE FROM headings WHERE book_id=? AND source='imported'", (book_id,))
    c.execute("DELETE FROM search_index WHERE book_id=? AND source='imported'", (book_id,))
    inline_keys = _load_inline_heading_keys(c, book_id)

    stats = {'inserted': 0, 'exact': 0, 'synthetic': 0, 'unmatched': 0, 'dup_inline': 0}

    def _index_for_search(slide_id, text):
        norm = normalize_arabic(text)
        if norm:
            c.execute(
                "INSERT INTO search_index (normalized_text, book_id, slide_id, heading_text, source) VALUES (?,?,?,?,'imported')",
                (norm, book_id, slide_id, text)
            )
            c.execute(
                "INSERT OR IGNORE INTO search_index_scope (slide_id, book_id, source) VALUES (?,?,'imported')",
                (slide_id, book_id)
            )

    for entry in part_entries:
        target_seq_page = entry['seq_page']

        if target_seq_page is None:
            stats['unmatched'] += 1
            continue

        matched = False

        if target_seq_page in page_lookup:
            target_slide = _pick_slide_for_page(target_seq_page, entry, page_lookup, page_slides, page_occurrence)
            if _dup_of_inline(inline_keys, target_slide['id'], entry['text']):
                # Slide already carries this heading inline; counted as matched
                stats['dup_inline'] += 1
            else:
                c.execute(
                    "INSERT INTO headings (book_id, slide_id, level, text, anchor_id, source) VALUES (?,?,?,?,?,'imported')",
                    (book_id, target_slide['id'], entry['level'], entry['text'], '')
                )
                _index_for_search(target_slide['id'], entry['text'])
            stats['inserted'] += 1
            stats['exact'] += 1
            matched = True
        else:
            for delta in range(-PAGE_TOLERANCE, PAGE_TOLERANCE + 1):
                pg = target_seq_page + delta
                if pg in page_lookup:
                    if _dup_of_inline(inline_keys, page_lookup[pg]['id'], entry['text']):
                        stats['dup_inline'] += 1
                    else:
                        c.execute(
                            "INSERT INTO headings (book_id, slide_id, level, text, anchor_id, source) VALUES (?,?,?,?,?,'imported')",
                            (book_id, page_lookup[pg]['id'], entry['level'], entry['text'], '')
                        )
                        _index_for_search(page_lookup[pg]['id'], entry['text'])
                    stats['inserted'] += 1
                    stats['exact'] += 1
                    matched = True
                    break

        if not matched:
            best = None
            best_diff = float('inf')
            for s in slides_with_page:
                diff = abs(s['page'] - target_seq_page) if s['page'] else 999
                if diff < best_diff:
                    best_diff = diff
                    best = s

            if best and best_diff <= 5:
                aid = f"synth-{best['id']}-{stats['synthetic']}"
                new_html = inject_synthetic_anchor(best['html'], entry['text'], aid)
                if new_html != best['html']:
                    c.execute("UPDATE slides SET html_content=? WHERE id=?", (new_html, best['id']))
                c.execute(
                    "INSERT INTO headings (book_id, slide_id, level, text, anchor_id, source) VALUES (?,?,?,?,?,'imported')",
                    (book_id, best['id'], entry['level'], entry['text'], aid)
                )
                _index_for_search(best['id'], entry['text'])
                stats['inserted'] += 1
                stats['synthetic'] += 1
            else:
                stats['unmatched'] += 1

    if stats['dup_inline']:
        print(f"[INFO] {stats['dup_inline']} TOC entries already present as inline headings (not re-added)")
    c.execute(
        "INSERT OR REPLACE INTO toc_imported_books (book_id, imported_at, matched, total) VALUES (?,?,?,?)",
        (book_id, datetime.now().isoformat(timespec='seconds'), stats['inserted'], len(toc_entries))
    )
    conn.commit()
    conn.close()

    return {
        'status': 'ok',
        'source': 'local',
        'matched': stats['inserted'],
        'exact': stats['exact'],
        'synthetic': stats['synthetic'],
        'unmatched': stats['unmatched'] + len(unmatched_pages),
        'total': len(toc_entries),
        'part': local_part,
        'part_entries': len(part_entries),
    }


# ═══════════════════════════════════════════════════════════════
#  UNIVERSAL LOCAL TOC IMPORT (library-wide sweep, background job)
# ═══════════════════════════════════════════════════════════════
# Runs import_toc_for_book_local() across every book, in a background
# thread so the request that starts it returns immediately — the
# frontend polls _toc_import_job's state instead of blocking on one
# long request. Each book's import is already one all-or-nothing DB
# transaction (see import_toc_for_book_local above), so the loop only
# ever checks the stop flag *between* books: stopping mid-run can never
# leave a single book half-imported, only leave later books untouched.
#
# Default behavior skips any book that already has headings with
# source='imported' — treating "already has an imported TOC" as done.
# Passing force=True instead redoes every book regardless (the same
# per-book override the individual button already gives you, just
# applied library-wide).

def db_connect(path=None, timeout=30.0):
    """sqlite3.connect() wrapper that raises the default 5-second
    busy-timeout to 30 seconds on every connection to library.db.

    Several long write operations (scan, embeddings, TOC import, index
    rebuild) each open their own independent connection to the same file
    with zero coordination between them. SQLite only allows one writer at
    a time; the write lock below (_library_write_lock) is the primary
    defense that stops two of these from running at once, but it can't
    close every gap — e.g. the brief window right as two requests
    check-and-acquire it, or a small, unrelated write elsewhere in the app
    that isn't one of the seven locked operations. Without a generous
    timeout, any such overlap would surface as a hard "database is
    locked" crash instead of the requester just waiting a moment for the
    other side's short commit to finish."""
    return sqlite3.connect(path or DB_PATH, timeout=timeout)


# ═══════════════════════════════════════════════════════════════
#  LIBRARY WRITE LOCK — prevents overlapping long write operations
# ═══════════════════════════════════════════════════════════════
# Covers every button that writes to library.db and can run long enough to
# plausibly overlap with another: تحديث المكتبة (scan_library), ⚡ تمثيلات
# (_run_embedding_job), إعادة بناء الفهرس (rebuild_index), and all
# four TOC-import entry points — استيراد الفهرس من الشاملة (import_toc),
# استيراد الفهرس محليًّا (import_toc_local), 📎 ربط ملف الفهرس (link_toc,
# which itself calls import_toc_for_book_local), and 📑 استيراد الفهارس /
# import_toc_all (bulk, backgrounded — see _run_toc_import_all).
# 📎 ربط قاعدة البيانات (link_db) is deliberately NOT included: it only
# saves an uploaded file to disk and validates it, no library.db write.
#
# Non-blocking by design: a second operation doesn't wait in line, it's
# turned away immediately (409) with a message naming whichever one is
# already running, so the frontend can disable the whole button group
# instead of letting the user queue up conflicting writes.
_library_write_lock = threading.Lock()
_library_write_state = {'label': None}


def acquire_library_write_lock(label):
    acquired = _library_write_lock.acquire(blocking=False)
    if acquired:
        _library_write_state['label'] = label
    return acquired


def release_library_write_lock():
    _library_write_state['label'] = None
    try:
        _library_write_lock.release()
    except RuntimeError:
        pass  # defensive: never crash a route just because release() was called twice


def get_dismissed_toc_failures():
    """Book IDs the user has told the bulk-TOC-import report to stop
    surfacing as a failure (⁠"لا تُظهر مجددًا"). Persisted in library.db so
    the dismissal survives server restarts, not just this run's report."""
    conn = db_connect()
    c = conn.cursor()
    c.execute("SELECT book_id FROM toc_import_dismissed")
    ids = set(row[0] for row in c.fetchall())
    conn.close()
    return ids


def dismiss_toc_failures(book_ids):
    """Add one or more book IDs to the dismissed set. INSERT OR IGNORE so
    re-dismissing an already-dismissed book is a harmless no-op."""
    if not book_ids:
        return
    conn = db_connect()
    c = conn.cursor()
    now = datetime.utcnow().isoformat()
    c.executemany(
        "INSERT OR IGNORE INTO toc_import_dismissed (book_id, dismissed_at) VALUES (?, ?)",
        [(bid, now) for bid in book_ids]
    )
    conn.commit()
    conn.close()


def reset_dismissed_toc_failures():
    """Clears the whole dismissed set — the report's "إعادة إظهار الكل" undo."""
    conn = db_connect()
    c = conn.cursor()
    c.execute("DELETE FROM toc_import_dismissed")
    conn.commit()
    conn.close()


_toc_import_lock = threading.Lock()
_toc_import_job = {
    'running': False,
    'stop_requested': False,
    'stopped_early': False,
    'total_books': 0,
    'processed': 0,
    'current_book_title': None,
    'imported': [],
    'skipped': [],
    'failed': [],
}


def _run_toc_import_all(force):
    # The write lock was already acquired by import_toc_all_start() before
    # this thread was even started (see the comment there) — this
    # try/finally is what guarantees it actually gets released once the
    # whole run is done, however it ends (normal completion, stop_requested,
    # or an unexpected exception anywhere below).
    try:
        conn = db_connect()
        c = conn.cursor()
        c.execute("SELECT id, title FROM books ORDER BY sort_num, id")
        all_books = c.fetchall()
        conn.close()

        # Snapshot once per run — a book dismissed mid-run via the report
        # modal on an earlier job still shows accurately for this run since
        # it's re-read fresh each time _run_toc_import_all starts.
        dismissed_ids = get_dismissed_toc_failures()

        with _toc_import_lock:
            _toc_import_job['running'] = True
            _toc_import_job['stop_requested'] = False
            _toc_import_job['stopped_early'] = False
            _toc_import_job['total_books'] = len(all_books)
            _toc_import_job['processed'] = 0
            _toc_import_job['current_book_title'] = None
            _toc_import_job['imported'] = []
            _toc_import_job['skipped'] = []
            _toc_import_job['failed'] = []

        for book_id, title in all_books:
            with _toc_import_lock:
                if _toc_import_job['stop_requested']:
                    _toc_import_job['stopped_early'] = True
                    break
                _toc_import_job['current_book_title'] = title

            if not force:
                conn = db_connect()
                c = conn.cursor()
                c.execute(
                    "SELECT 1 FROM headings WHERE book_id=? AND source='imported' LIMIT 1",
                    (book_id,)
                )
                already_imported = c.fetchone() is not None
                if not already_imported:
                    # Completed earlier, but every entry duplicated an inline
                    # heading so no imported rows exist (see toc_imported_books).
                    c.execute("SELECT 1 FROM toc_imported_books WHERE book_id=? LIMIT 1", (book_id,))
                    already_imported = c.fetchone() is not None
                conn.close()
                if already_imported:
                    with _toc_import_lock:
                        _toc_import_job['skipped'].append({'id': book_id, 'title': title})
                        _toc_import_job['processed'] += 1
                    continue

            try:
                result = import_toc_for_book_local(book_id)
            except Exception as e:
                result = {'status': 'error', 'message': f'خطأ غير متوقع: {e}'}

            with _toc_import_lock:
                if result.get('status') == 'ok':
                    _toc_import_job['imported'].append({
                        'id': book_id, 'title': title,
                        'matched': result.get('matched', 0), 'total': result.get('total', 0),
                    })
                else:
                    _toc_import_job['failed'].append({
                        'id': book_id, 'title': title,
                        'message': result.get('message', 'خطأ غير معروف'),
                        # Still attempted every run (the underlying issue may
                        # get fixed), but flagged so the report can hide it
                        # by default instead of nagging about a known case.
                        'dismissed': book_id in dismissed_ids,
                    })
                _toc_import_job['processed'] += 1

        with _toc_import_lock:
            _toc_import_job['running'] = False
            _toc_import_job['current_book_title'] = None
    finally:
        release_library_write_lock()


# ═══════════════════════════════════════════════════════════════
#  RE-EXTRACT INLINE HEADINGS  (slides are never touched)
# ═══════════════════════════════════════════════════════════════
# Rebuilds every source='inline' heading — plus its search_index and
# search_index_scope rows — from the HTML ALREADY STORED in
# slides.html_content, using the same extract_headings() scan_library() uses.
#
# Why this exists: Refresh only re-parses a file whose mtime/size changed,
# and a re-parse deletes and re-creates that book's slides under new ids
# (wiping its embeddings and invalidating the crosswalk). This does the
# inline-heading half of that job WITHOUT writing to `slides` at all, so
# slide ids stay the same and nothing downstream has to be redone.
#
# The stored html_content already carries the heading anchor ids
# (process_containers() serialises each container *after* extract_headings()
# has stamped them), so the anchors rebuilt here are the ones that really
# exist in the stored slides. Synthetic anchors from earlier TOC imports are
# hidden <span>s — never heading tags — so they can't be mistaken for inline
# headings.
#
# Two phases, so that a stop or an error can never leave a half-rewritten
# library: (1) read-only scan of every book, no writes; (2) one transaction
# that swaps the inline rows of the affected books. dry_run=True stops after
# phase 1 and only reports. Run this BEFORE the bulk TOC import (force=True):
# the import's de-duplication reads these rows, and its freshly inserted
# imported headings then sort after them again.

_INLINE_HINT_RE = re.compile(r'<h[1-6][\s>/]|data-type\s*=\s*["\']?title', re.I)

_inline_reextract_lock = threading.Lock()
_INLINE_REEXTRACT_LIST_CAP = 500   # rows kept in the status report per list


def _inline_reextract_fresh_state():
    return {
        'running': False,
        'stop_requested': False,
        'stopped_early': False,
        'phase': None,              # 'scanning' | 'applying' | 'done'
        'dry_run': True,
        'force': False,
        'total_books': 0,
        'processed': 0,
        'current_book_title': None,
        'changed_total': 0,         # books whose inline rows differ
        'changed_books': [],        # [{id,title,old,new}] (capped)
        'unanchored_total': 0,      # headings lacking an id in the stored html
        'unanchored_books': [],     # [{id,title,count}] (capped)
        'failed': [],               # [{id,title,message}]
        'headings_old': 0,
        'headings_new': 0,
        'books_applied': 0,
        'applied': False,
        'slides_fingerprint_before': None,
        'slides_fingerprint_after': None,
        'error': None,
    }


_inline_reextract_job = _inline_reextract_fresh_state()


def _inline_headings_from_stored_html(html, slide_number):
    """-> (headings, unanchored).
    headings: [(level, text, anchor_id)], exactly what scan_library() would
    have produced for this slide. unanchored: how many of them had NO id in
    the stored html (extract_headings had to invent one that the stored slide
    doesn't contain) — expected to be 0 for every book."""
    if not html or not _INLINE_HINT_RE.search(html):
        return [], 0
    soup = BeautifulSoup(html, 'lxml')
    container = soup.body or soup
    unanchored = sum(1 for h in container.find_all(_HEADING_TAG_RE)
                     if not h.get('id') and h.get_text(strip=True))
    unanchored += sum(1 for m in container.find_all(attrs={'data-type': 'title'})
                      if not m.get('id') and m.get_text(strip=True))
    return extract_headings(container, slide_number), unanchored


def _compute_inline_for_book(conn, book_id):
    """Read-only. -> (new_rows, old_rows, unanchored); rows are
    (slide_id, level, text, anchor_id) tuples."""
    new_rows, unanchored = [], 0
    cur = conn.cursor()
    cur.execute(
        "SELECT id, slide_number, html_content FROM slides "
        "WHERE book_id=? ORDER BY slide_number, id", (book_id,))
    for slide_id, number, html in cur:
        heads, un = _inline_headings_from_stored_html(html, number)
        unanchored += un
        for level, text, anchor in heads:
            new_rows.append((slide_id, level, text, anchor))
    cur2 = conn.cursor()
    cur2.execute(
        "SELECT slide_id, level, text, anchor_id FROM headings "
        "WHERE book_id=? AND source='inline' ORDER BY id", (book_id,))
    old_rows = [tuple(r) for r in cur2.fetchall()]
    return new_rows, old_rows, unanchored


def _apply_inline_rows(conn, per_book_rows):
    """One transaction: replace the inline headings / search rows / scope rows
    of the given books. per_book_rows: {book_id: [(slide_id, level, text,
    anchor_id), ...]}. Rolls back completely on any error."""
    c = conn.cursor()
    try:
        c.execute("BEGIN")
        c.execute("CREATE TEMP TABLE IF NOT EXISTS _reextract_books (book_id INTEGER PRIMARY KEY)")
        c.execute("DELETE FROM _reextract_books")
        c.executemany("INSERT INTO _reextract_books (book_id) VALUES (?)",
                      [(b,) for b in per_book_rows])
        # Single statements (not one per book): search_index is an FTS5 table,
        # so each DELETE below is one full scan however many books it covers.
        c.execute("DELETE FROM headings WHERE source='inline' "
                  "AND book_id IN (SELECT book_id FROM _reextract_books)")
        c.execute("DELETE FROM search_index WHERE source='inline' "
                  "AND book_id IN (SELECT book_id FROM _reextract_books)")
        c.execute("DELETE FROM search_index_scope WHERE source='inline' "
                  "AND book_id IN (SELECT book_id FROM _reextract_books)")

        heading_rows, search_rows, scope_rows = [], [], []
        for book_id, rows in per_book_rows.items():
            for slide_id, level, text, anchor in rows:
                heading_rows.append((book_id, slide_id, level, text, anchor))
                norm = normalize_arabic(text)
                if norm:
                    search_rows.append((norm, book_id, slide_id, text, 'inline'))
                    scope_rows.append((slide_id, book_id, 'inline'))
        if heading_rows:
            c.executemany(
                "INSERT INTO headings (book_id, slide_id, level, text, anchor_id, source) "
                "VALUES (?,?,?,?,?,'inline')", heading_rows)
        if search_rows:
            c.executemany(
                "INSERT INTO search_index (normalized_text, book_id, slide_id, heading_text, source) "
                "VALUES (?,?,?,?,?)", search_rows)
            c.executemany(
                "INSERT OR IGNORE INTO search_index_scope (slide_id, book_id, source) VALUES (?,?,?)",
                scope_rows)
        c.execute("DROP TABLE IF EXISTS _reextract_books")
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def _run_inline_reextract(dry_run, force):
    # The write lock was acquired by inline_reextract_start() before this
    # thread started; the finally below is what guarantees its release.
    job = _inline_reextract_job
    conn = None
    try:
        conn = db_connect()
        c = conn.cursor()
        c.execute("SELECT id, title FROM books ORDER BY sort_num, id")
        books = c.fetchall()
        fp_before = _slides_fingerprint(c)

        with _inline_reextract_lock:
            job.clear()
            job.update(_inline_reextract_fresh_state())
            job.update({'running': True, 'phase': 'scanning', 'dry_run': dry_run,
                        'force': force, 'total_books': len(books),
                        'slides_fingerprint_before': list(fp_before)})

        pending = {}   # book_id -> new_rows, only for books that will be rewritten
        failures = 0
        for book_id, title in books:
            with _inline_reextract_lock:
                if job['stop_requested']:
                    job['stopped_early'] = True
                    break
                job['current_book_title'] = title
            try:
                new_rows, old_rows, unanchored = _compute_inline_for_book(conn, book_id)
            except Exception as e:
                failures += 1
                with _inline_reextract_lock:
                    job['failed'].append({'id': book_id, 'title': title, 'message': str(e)})
                    job['processed'] += 1
                continue

            changed = sorted(new_rows) != sorted(old_rows)
            if changed or force:
                pending[book_id] = new_rows
            with _inline_reextract_lock:
                job['headings_old'] += len(old_rows)
                job['headings_new'] += len(new_rows)
                if changed:
                    job['changed_total'] += 1
                    if len(job['changed_books']) < _INLINE_REEXTRACT_LIST_CAP:
                        job['changed_books'].append({'id': book_id, 'title': title,
                                                     'old': len(old_rows), 'new': len(new_rows)})
                if unanchored:
                    job['unanchored_total'] += unanchored
                    if len(job['unanchored_books']) < _INLINE_REEXTRACT_LIST_CAP:
                        job['unanchored_books'].append({'id': book_id, 'title': title,
                                                        'count': unanchored})
                job['processed'] += 1

        with _inline_reextract_lock:
            stopped = job['stopped_early']
        if dry_run or stopped:
            return
        if failures:
            with _inline_reextract_lock:
                job['error'] = ('تعذّر استخلاص بعض الكتب، فلم يُكتب شيء. '
                                'راجع قائمة الأخطاء ثم أعد المحاولة.')
            return
        if not pending:
            with _inline_reextract_lock:
                job['applied'] = True
            return

        with _inline_reextract_lock:
            job['phase'] = 'applying'
            job['current_book_title'] = None
        _apply_inline_rows(conn, pending)
        fp_after = _slides_fingerprint(conn.cursor())
        with _inline_reextract_lock:
            job['applied'] = True
            job['books_applied'] = len(pending)
            job['slides_fingerprint_after'] = list(fp_after)
    except Exception as e:
        with _inline_reextract_lock:
            job['error'] = f'{type(e).__name__}: {e}'
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        with _inline_reextract_lock:
            job['running'] = False
            job['phase'] = 'done'
            job['current_book_title'] = None
        release_library_write_lock()


# ═══════════════════════════════════════════════════════════════
#  EMBEDDINGS  (semantic retrieval for /api/ask)
# ═══════════════════════════════════════════════════════════════
# A single embedding provider is chosen once, at startup, and used both to
# index the library's content AND to embed incoming questions — mixing
# providers would make cosine similarity meaningless, since each model's
# vectors live in a different space. Gemini is preferred when available
# (it's normally the user's primary configured agent). If it isn't
# configured, /api/ask transparently falls back to the existing keyword
# (FTS) retrieval — nothing breaks.

EMBEDDING_PROVIDER = 'gemini' if (AI_AGENTS['gemini']['enabled'] or GEMINI_EMBED_KEYS) else None

EMBED_BATCH_SIZE = EMBED_BATCH_SIZE_CFG
EMBED_MAX_CHARS  = EMBED_MAX_CHARS_CFG

# ── Ask retrieval tuning ──
# All values below come from config.ini — edit there, no code change needed.
ASK_TOP_K = ASK_TOP_K_CFG


def embed_texts_gemini(texts, api_key):
    """
    Sends a batch embedding request to Gemini. 
    Handles 429 (Too Many Requests) with exponential backoff retries.
    Returns None if retries are exhausted to trip the circuit breaker.
    """
    requests_payload = [
        {"model": f"models/{GEMINI_EMBED_MODEL}", "content": {"parts": [{"text": t}]}}
        for t in texts
    ]
    
    max_retries = EMBED_MAX_RETRIES_CFG
    base_delay = EMBED_BASE_DELAY_CFG

    for attempt in range(max_retries):
        try:
            resp = requests.post(
                f"{GEMINI_EMBED_URL}?key={api_key}",
                json={"requests": requests_payload},
                headers={"Content-Type": "application/json"},
                timeout=API_TIMEOUT  # Don't let a single hang freeze the server
            )

            # If rate-limited, wait and retry up to max_retries
            if resp.status_code == 429:
                delay = base_delay * (2 ** attempt)
                print(f"[WARN] Gemini embedding rate-limited (429). Attempt {attempt + 1}/{max_retries}. Retrying in {delay}s...")
                time.sleep(delay)
                continue

            resp.raise_for_status()
            data = resp.json()
            return [e['values'] for e in data.get('embeddings', [])]

        except Exception as e:
            print(f"[WARN] Exception during Gemini embedding attempt {attempt + 1}: {e}")
            # If it's the last attempt, don't retry, let it fall through to return None
            if attempt < max_retries - 1:
                time.sleep(base_delay * (2 ** attempt))
                
    # If we got here, all attempts failed. 
    # Returning None safely activates your existing circuit breaker downstream.
    return None


def embed_texts(texts, api_key):
    """Embed a batch of texts using the configured provider and a specific
    api_key. Returns a list of vectors or None on failure."""
    if not texts:
        return []
    if EMBEDDING_PROVIDER == 'gemini':
        return embed_texts_gemini(texts, api_key)
    return None


def embed_query(text):
    """Embed a single query for semantic retrieval at ask-time.
    Uses the dedicated Ask key (gemini_api_key_ask) if configured, otherwise
    falls back to the primary (first) configured key — key rotation is only
    for the bulk embedding run, not individual question embeddings."""
    key = GEMINI_ASK_EMBED_KEY or (GEMINI_EMBED_KEYS[0] if GEMINI_EMBED_KEYS else GEMINI_KEY)
    result = embed_texts([text], key)
    return result[0] if result else None


# ── Per-key consecutive-failure threshold ──
# If a key fails this many batches in a row, it's considered daily-exhausted
# and the rotation moves to the next key. Set to 1 deliberately: on the
# Gemini free tier, a 429 here reliably means the day's quota for that key
# is used up (not a transient hiccup), so there's no benefit to retrying
# the same key again — better to rotate immediately to the next one.
KEY_EXHAUST_THRESHOLD = 1


def get_vec_conn():
    """A sqlite3 connection with the sqlite-vec extension loaded — needed
    anywhere vec_embeddings is read from or written to. A plain
    db_connect() can still be used everywhere else in the app
    that never touches vec_embeddings (search, TOC, books, etc.)."""
    conn = db_connect()
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def _vec_bin_delete(c, book_id=None):
    """Remove rows from the compact 1-bit index (vec_embeddings_bin) —
    all rows, or just one book's. Silently does nothing if that table
    hasn't been built yet (build_binary_index.py)."""
    try:
        if book_id is None:
            c.execute("DELETE FROM vec_embeddings_bin")
        else:
            c.execute("DELETE FROM vec_embeddings_bin WHERE book_id=?", (book_id,))
    except sqlite3.OperationalError:
        pass


def _vec_knn_exact(c, blob, k, book_ids):
    """Original behavior: exact nearest-neighbor scan over every full vector
    (restricted to book_ids when given). Returns [(slide_id, distance), ...]."""
    if book_ids:
        ph = ','.join('?' * len(book_ids))
        c.execute(f"""
            SELECT rowid, distance FROM vec_embeddings
            WHERE embedding MATCH ? AND k = ? AND book_id IN ({ph})
            ORDER BY distance
        """, [blob, k] + list(book_ids))
    else:
        c.execute("""
            SELECT rowid, distance FROM vec_embeddings
            WHERE embedding MATCH ? AND k = ?
            ORDER BY distance
        """, (blob, k))
    return c.fetchall()


def _vec_knn_binary(c, blob, k, book_ids):
    """Two-stage search: shortlist via the 1-bit index, then re-rank only
    the shortlist with the full float vectors (exact cosine distance).
    Raises sqlite3.OperationalError if the compact index is unusable."""
    n = max(BINARY_PREFILTER_CANDIDATES, k)
    if book_ids:
        ph = ','.join('?' * len(book_ids))
        c.execute(f"""
            SELECT rowid, distance FROM vec_embeddings_bin
            WHERE embedding MATCH vec_quantize_binary(?) AND k = ? AND book_id IN ({ph})
            ORDER BY distance
        """, [blob, n] + list(book_ids))
    else:
        c.execute("""
            SELECT rowid, distance FROM vec_embeddings_bin
            WHERE embedding MATCH vec_quantize_binary(?) AND k = ?
            ORDER BY distance
        """, (blob, n))
    cand = c.fetchall()
    # With a book_id filter some sqlite-vec versions return up to k rows per
    # book, so rank and trim to the shortlist size ourselves.
    cand.sort(key=lambda r: r[1])
    cand_ids = [r[0] for r in cand[:n]]
    if not cand_ids:
        raise sqlite3.OperationalError("vec_embeddings_bin returned no candidates")
    scored = []
    for i in range(0, len(cand_ids), 500):  # stay well under SQLite's variable limit
        chunk = cand_ids[i:i + 500]
        ph = ','.join('?' * len(chunk))
        c.execute(
            f"SELECT rowid, vec_distance_cosine(embedding, ?) FROM vec_embeddings WHERE rowid IN ({ph})",
            [blob] + chunk)
        scored.extend(c.fetchall())
    scored.sort(key=lambda r: r[1])
    return scored[:k]


_bin_fallback_warned = False


def vec_knn(c, q_vec, k, book_ids=None):
    """Nearest slides to q_vec: [(slide_id, distance), ...] nearest-first.
    Used by both Ask and the sidebar semantic search. Uses the 1-bit
    shortlist when binary_prefilter_enabled is true, and falls back to the
    original exact scan if that index is missing or errors. Raises
    sqlite3.OperationalError only if the original path itself fails."""
    global _bin_fallback_warned
    blob = sqlite_vec.serialize_float32(q_vec)
    if BINARY_PREFILTER_ENABLED:
        try:
            return _vec_knn_binary(c, blob, k, book_ids)
        except sqlite3.OperationalError as e:
            if not _bin_fallback_warned:
                _bin_fallback_warned = True
                print(f"[WARN] binary prefilter unavailable ({e}) — using the exact "
                      f"full-vector search. Run build_binary_index.py to build the compact index.")
    return _vec_knn_exact(c, blob, k, book_ids)


_embed_job_lock = threading.Lock()
_embed_job = {
    'running': False,
    # 'idle' | 'running' | 'paused' | 'cancelled' | 'done' | 'partial' | 'error'
    'status': 'idle',
    'message': None,
    'total_missing': 0,
    'processed': 0,      # how many of this run's missing slides have been handled (embedded + skipped)
    'embedded': 0,        # embedded so far *this run*
    'skipped': 0,
    'keys_exhausted': 0,
    'rejected': 0,        # slides Google refused this run (isolated by splitting a refused batch)
    'is_rebuild': False,
    'before_count': 0,
    'paused_at': None,
    # Internal (stripped from /api/embed/status, leading underscore) — key
    # rotation position carried across a pause/resume so resuming doesn't
    # re-burn through an already-exhausted key from scratch. Reset to 0
    # only when a run finishes cleanly (not paused) — see the completion
    # block below.
    '_key_index': 0,
    '_consecutive_failures': 0,
    # Key indexes already marked exhausted, carried across a pause/resume like
    # _key_index. Reset together with it (see _embed_reset_run_state).
    '_exhausted': set(),
    # Remaining slide ids after a pause + the slides-table fingerprint taken
    # then, so a resume can skip the full library survey when nothing changed.
    '_saved_ids': None,
    '_saved_fp': None,
}


# ── Embedding job helpers: interruptible waits, failure classification ──
# Slides Google refused (HTTP 400, isolated by splitting a rejected batch).
# In-memory only: skipped for the rest of the server session so they are not
# re-isolated on every run; cleared by a cancel (a fresh start) or a restart.
_embed_excluded_ids = set()

# How many SQLite VM steps pass between pause/cancel checks while the survey
# query runs (small enough to react within a fraction of a second).
_EMBED_SURVEY_CHECK_OPS = 20000


def _embed_stop_requested():
    """True once /api/embed/pause or /api/embed/cancel has been clicked."""
    with _embed_job_lock:
        return bool(_embed_job.get('_pause_requested'))


def _embed_sleep(seconds):
    """Sleep in 0.25s slices; returns True as soon as a pause/cancel arrives."""
    end = time.monotonic() + seconds
    while True:
        if _embed_stop_requested():
            return True
        left = end - time.monotonic()
        if left <= 0:
            return False
        time.sleep(min(0.25, left))


def _embed_reset_run_state(also_excluded=False):
    """Back to a fresh-run state (key rotation, exhausted keys, saved work
    list). Caller must hold _embed_job_lock."""
    _embed_job['_key_index'] = 0
    _embed_job['_consecutive_failures'] = 0
    _embed_job['_exhausted'] = set()
    _embed_job['_saved_ids'] = None
    _embed_job['_saved_fp'] = None
    if also_excluded:
        _embed_excluded_ids.clear()


def _next_live_key(current, exhausted, n):
    """Index of the next key after `current` (wrapping) that is not in
    `exhausted`, or None if every key is exhausted."""
    for step in range(1, n + 1):
        idx = (current + step) % n
        if idx not in exhausted:
            return idx
    return None


def _slides_fingerprint(c):
    """(slide count, highest slide id). slides.id is AUTOINCREMENT, so any
    insert raises the max id and any delete lowers the count: the fingerprint
    changes exactly when the set of slide ids changes (e.g. a book was
    re-processed, which deletes and re-creates its slides under new ids)."""
    c.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM slides")
    row = c.fetchone()
    return (row[0], row[1])


def _fetch_slide_texts(c, slide_ids):
    """[(id, book_id, text), ...] for the given ids, in the same order, text
    cut to EMBED_MAX_CHARS. Ids that no longer exist (or whose text became
    empty) are simply left out."""
    found = {}
    for k in range(0, len(slide_ids), 500):
        chunk = slide_ids[k:k + 500]
        c.execute(
            "SELECT id, book_id, plain_text FROM slides WHERE id IN (%s)" % ','.join('?' * len(chunk)),
            chunk
        )
        for row in c.fetchall():
            found[row[0]] = row
    out = []
    for sid in slide_ids:
        row = found.get(sid)
        if row and row[2]:
            out.append((row[0], row[1], row[2][:EMBED_MAX_CHARS]))
    return out


def embed_batch_classified(texts, api_key):
    """One batch embedding request for the bulk job, keeping the KIND of any
    failure (embed_texts_gemini collapses everything into None). Returns
    (vectors, kind, detail), where kind is:
      None          success
      'quota'       HTTP 429 (after embed_max_retries attempts)  -> key exhausted
      'auth'        HTTP 401/403, or 400 "API key not valid"     -> key exhausted
      'bad_request' other HTTP 400 / 413: this batch is refused whatever the key
      'transient'   timeout, connection error, 5xx, malformed reply (after
                    embed_transient_tries attempts, embed_transient_delay apart)
      'fatal'       any other HTTP status (e.g. 404: wrong model name)
      'stopped'     a pause/cancel arrived while waiting
    `detail` is a short description with the API key removed (requests puts the
    key-bearing URL into its exception messages)."""
    if EMBEDDING_PROVIDER != 'gemini':
        return None, 'fatal', 'مزود التمثيلات الدلالية غير مدعوم.'

    payload = [
        {"model": f"models/{GEMINI_EMBED_MODEL}", "content": {"parts": [{"text": t}]}}
        for t in texts
    ]

    def clean(msg):
        return str(msg).replace(api_key, '***')

    quota_attempts = 0
    transient_attempts = 0
    while True:
        if _embed_stop_requested():
            return None, 'stopped', ''
        kind, detail = None, ''
        try:
            resp = requests.post(
                f"{GEMINI_EMBED_URL}?key={api_key}",
                json={"requests": payload},
                headers={"Content-Type": "application/json"},
                timeout=API_TIMEOUT
            )
        except Exception as e:
            kind, detail = 'transient', clean(e)
        else:
            sc = resp.status_code
            body = clean((resp.text or '')[:300])
            if sc == 200:
                try:
                    vectors = [e['values'] for e in resp.json().get('embeddings', [])]
                except Exception as e:
                    kind, detail = 'transient', 'استجابة غير صالحة: ' + clean(e)
                else:
                    if len(vectors) == len(texts):
                        return vectors, None, ''
                    kind = 'transient'
                    detail = f'عدد التمثيلات المُعادة ({len(vectors)}) لا يطابق المُرسَل ({len(texts)})'
            elif sc == 429:
                kind, detail = 'quota', f'HTTP 429: {body}'
            elif sc in (401, 403):
                kind, detail = 'auth', f'HTTP {sc}: {body}'
            elif sc == 400:
                low = body.lower()
                kind = 'auth' if ('api key' in low or 'api_key_invalid' in low) else 'bad_request'
                detail = f'HTTP 400: {body}'
            elif sc == 413:
                kind, detail = 'bad_request', f'HTTP 413: {body}'
            elif sc == 408 or sc >= 500:
                kind, detail = 'transient', f'HTTP {sc}: {body}'
            else:
                kind, detail = 'fatal', f'HTTP {sc}: {body}'

        if kind == 'quota':
            quota_attempts += 1
            if quota_attempts < max(1, EMBED_MAX_RETRIES_CFG):
                delay = EMBED_BASE_DELAY_CFG * (2 ** (quota_attempts - 1))
                print(f"[WARN] Gemini embedding rate-limited (429). Attempt {quota_attempts}/{EMBED_MAX_RETRIES_CFG}. Retrying in {delay}s...")
                if _embed_sleep(delay):
                    return None, 'stopped', ''
                continue
            return None, 'quota', detail
        if kind == 'transient':
            transient_attempts += 1
            if transient_attempts < max(1, EMBED_TRANSIENT_TRIES_CFG):
                print(f"[WARN] Gemini embedding transient error ({detail[:120]}). "
                      f"Try {transient_attempts}/{EMBED_TRANSIENT_TRIES_CFG}, retrying in {EMBED_TRANSIENT_DELAY_CFG}s...")
                if _embed_sleep(EMBED_TRANSIENT_DELAY_CFG):
                    return None, 'stopped', ''
                continue
            return None, 'transient', detail
        return None, kind, detail


def _run_embedding_job():
    """Backgrounded version of the embedding generation run — started by
    /api/embed/start, polled via /api/embed/status, and interruptible via
    /api/embed/pause (see the ⚡ تمثيلات button's pause/resume behavior in
    app.js). Resumption after a pause is "free": the missing-embeddings
    query below always re-derives its work list from what's NOT yet in the
    embeddings table, so a paused run and a fresh /api/embed/start call
    behave identically — already-embedded slides (including ones embedded
    right before the pause landed) are simply skipped again, meaning
    progress always resumes exactly where it left off with no separate
    checkpoint bookkeeping needed.

    One optimization on top of that: when a pause lands, the remaining slide
    ids are kept in memory with a (slide count, highest id) fingerprint of the
    slides table. A resume reuses them — skipping the full library survey —
    only if the fingerprint is unchanged (nothing added or removed in
    between); otherwise it falls back to the survey described above.

    The library write lock is acquired by the /api/embed/start route
    before this function's thread is started, and is released here in the
    finally block — whether the run finishes normally, is paused, or hits
    an error. While paused, the lock is free, so other library operations
    are usable again; resuming re-acquires it exactly like a fresh start.
    """
    try:
        _run_embedding_job_body()
    except Exception as e:
        # Safety net: an unexpected error must not leave the job stuck on
        # 'running' (the UI would wait forever).
        import traceback
        traceback.print_exc()
        with _embed_job_lock:
            _embed_job['_pause_requested'] = False
            _embed_job['_cancel_requested'] = False
            _embed_job.update(running=False, status='error',
                               message='خطأ غير متوقع أثناء بناء التمثيلات الدلالية: ' + str(e))
    finally:
        release_library_write_lock()


def _run_embedding_job_body():
    if EMBEDDING_PROVIDER is None:
        with _embed_job_lock:
            _embed_job.update(running=False, status='error',
                               message='لا يوجد مزود تمثيلات دلالية مضبوط. أضف مفتاح API في config.ini.')
        return

    keys = list(GEMINI_EMBED_KEYS)
    if not keys:
        with _embed_job_lock:
            _embed_job.update(running=False, status='error',
                               message='لا توجد مفاتيح API مضبوطة للتمثيلات الدلالية.')
        return

    conn = get_vec_conn()
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    c = conn.cursor()

    # ── Survey: which slides still need an embedding ──
    # Interruptible: the progress handler lets SQLite abort the running query
    # as soon as pause/cancel is requested (on a big library this survey
    # alone can take a long while). It collects slide IDS only; each batch's
    # text is fetched right before it is sent. On a resume after a pause the
    # saved id list is reused (no survey at all) provided the slides table
    # is unchanged since the pause (same count + highest id).
    conn.set_progress_handler(lambda: 1 if _embed_stop_requested() else 0, _EMBED_SURVEY_CHECK_OPS)
    survey_interrupted = False
    excluded_hit = 0
    try:
        fingerprint = _slides_fingerprint(c)
        total_slides = fingerprint[0]
        c.execute("SELECT COUNT(*) FROM embeddings")
        before_count = c.fetchone()[0]

        with _embed_job_lock:
            saved_ids = _embed_job.get('_saved_ids')
            saved_fp = _embed_job.get('_saved_fp')
        if saved_ids is not None and saved_fp == fingerprint:
            all_ids = list(saved_ids)
            print(f"[INFO] Resuming with the saved work list ({len(all_ids)} slides) — library survey skipped.")
        else:
            c.execute("""
                SELECT s.id FROM slides s
                LEFT JOIN embeddings e ON e.slide_id = s.id
                WHERE e.slide_id IS NULL AND s.plain_text IS NOT NULL AND s.plain_text != ''
                ORDER BY s.book_id, s.id
            """)
            all_ids = [row[0] for row in c.fetchall()]
        ids = [sid for sid in all_ids if sid not in _embed_excluded_ids]
        excluded_hit = len(all_ids) - len(ids)
    except sqlite3.OperationalError as e:
        if not ('interrupted' in str(e).lower() and _embed_stop_requested()):
            raise
        survey_interrupted = True
    finally:
        try:
            conn.set_progress_handler(None, 0)
        except Exception:
            pass

    if survey_interrupted:
        conn.close()
        with _embed_job_lock:
            cancelled = bool(_embed_job.get('_cancel_requested'))
            _embed_job['_pause_requested'] = False
            _embed_job['_cancel_requested'] = False
            if cancelled:
                _embed_reset_run_state(also_excluded=True)
                _embed_job.update(
                    running=False, status='cancelled', embedded=0, skipped=0, processed=0,
                    total_missing=0, keys_exhausted=0, rejected=0, paused_at=None,
                )
            else:
                # Nothing was surveyed yet, so there is no work list to keep:
                # a resume simply does the survey again. Key state is untouched.
                _embed_job['_saved_ids'] = None
                _embed_job['_saved_fp'] = None
                _embed_job.update(
                    running=False, status='paused', embedded=0, skipped=0, processed=0,
                    total_missing=0, rejected=0, paused_at=datetime.utcnow().isoformat(),
                )
        return

    is_rebuild = (total_slides > 0 and before_count < total_slides * 0.5)
    if is_rebuild:
        print(f"[WARN] Embedding coverage is {before_count}/{total_slides} — "
              f"this run will rebuild most embeddings from scratch.")

    if not ids:
        conn.close()
        done_msg = 'جميع الصفحات لديها تمثيلات دلالية بالفعل. لا شيء يحتاج معالجة.'
        if excluded_hit:
            done_msg += f'\n(عدا {excluded_hit} صفحة رفضها Google خلال هذه الجلسة وتم تخطيها.)'
        with _embed_job_lock:
            _embed_job['_pause_requested'] = False
            _embed_job['_cancel_requested'] = False
            _embed_reset_run_state()
            _embed_job.update(
                running=False, status='done', embedded=0, skipped=0, total_missing=0,
                processed=0, keys_exhausted=0, rejected=0, is_rebuild=is_rebuild,
                before_count=before_count, message=done_msg, paused_at=None,
            )
        return

    print(f"[INFO] Embedding run: {len(ids)} slides missing embeddings across library.")

    # ── Key rotation state ──
    # Carried over from the job dict rather than reset, so resuming after a
    # pause picks up on the same key — and keeps every already-exhausted key
    # marked as exhausted — instead of burning through them again from key #1.
    # A fresh run (or one after a cancel / terminal state) starts from the
    # reset defaults.
    with _embed_job_lock:
        key_index = _embed_job['_key_index']
        consecutive_failures = _embed_job['_consecutive_failures']
        exhausted = set(_embed_job['_exhausted'])
    key_index = min(key_index, len(keys) - 1)  # defensive: key count may have changed in config.ini
    exhausted = {k for k in exhausted if k < len(keys)}  # likewise
    keys_exhausted = len(exhausted)
    all_keys_dead = False
    if key_index in exhausted:
        nxt = _next_live_key(key_index, exhausted, len(keys))
        if nxt is None:
            all_keys_dead = True
        else:
            key_index = nxt

    stored = 0
    skipped = 0          # slides still unprocessed when the run stops early
    rejected = 0         # slides Google refused this run (isolated by splitting)
    paused = False
    fatal_error = None   # message for a run that must end as an error
    transient_failed = set()   # keys that failed transiently since the last success
    bad_streak = []            # slide ids refused back-to-back, no successful batch between
    batch_done = set()         # ids of the current batch already handled when it was interrupted

    vec_synced = 0
    vec_sync_error = None

    with _embed_job_lock:
        _embed_job.update(
            running=True, status='running', message=None, total_missing=len(ids),
            processed=0, embedded=0, skipped=0, rejected=0, keys_exhausted=keys_exhausted,
            is_rebuild=is_rebuild, before_count=before_count, paused_at=None,
        )

    i = 0  # position in ids — only advances once a whole batch is handled
    while i < len(ids):
        # Pause/cancel is also checked before every sub-request, inside every
        # retry wait and between split steps (see embed_batch_classified); the
        # request already in flight to Google is the one thing that can't be
        # interrupted.
        if _embed_stop_requested():
            paused = True
            break

        if all_keys_dead:
            break

        batch_done = set()
        stack = [ids[i:i + EMBED_BATCH_SIZE]]  # sub-batches still to do; a refused batch is split in halves
        aborted = False
        while stack:
            if _embed_stop_requested():
                paused = True
                aborted = True
                break
            sub = stack.pop()
            rows = _fetch_slide_texts(c, sub)
            if not rows:
                batch_done.update(sub)  # all deleted/emptied since the survey
                continue

            current_key = keys[key_index]
            vectors, kind, detail = embed_batch_classified([r[2] for r in rows], current_key)

            if kind is None:
                consecutive_failures = 0
                transient_failed.clear()
                bad_streak = []
                batch_ids = [r[0] for r in rows]
                batch_book_ids = [r[1] for r in rows]
                db_rows = [(sid, bid, json.dumps(vec), EMBEDDING_PROVIDER)
                           for sid, bid, vec in zip(batch_ids, batch_book_ids, vectors)]
                c.executemany(
                    "INSERT OR REPLACE INTO embeddings (slide_id, book_id, vector, model) VALUES (?,?,?,?)",
                    db_rows
                )
                # Keep vec_embeddings (the fast, binary lookup table used by
                # retrieve_via_embeddings) in sync as embeddings are written,
                # rather than needing a separate rebuild step afterwards. Silently
                # skipped if the table doesn't exist yet (e.g. the one-time
                # migration script hasn't been run) — embeddings itself is always
                # the source of truth, so nothing is lost, and running the
                # migration script later will pick these rows up too.
                if VEC_AVAILABLE:
                    try:
                        c.executemany(
                            "INSERT OR REPLACE INTO vec_embeddings(rowid, embedding, book_id) VALUES (?, ?, ?)",
                            [(sid, sqlite_vec.serialize_float32(vec), bid)
                             for sid, bid, vec in zip(batch_ids, batch_book_ids, vectors)]
                        )
                        vec_synced += len(db_rows)
                    except sqlite3.OperationalError as e:
                        vec_sync_error = str(e)  # reported once in the final summary below
                    # Compact 1-bit index (see build_binary_index.py): kept in sync the
                    # same way; skipped silently if it hasn't been built yet.
                    try:
                        c.executemany(
                            "INSERT OR REPLACE INTO vec_embeddings_bin(rowid, embedding, book_id) "
                            "VALUES (?, vec_quantize_binary(?), ?)",
                            [(sid, sqlite_vec.serialize_float32(vec), bid)
                             for sid, bid, vec in zip(batch_ids, batch_book_ids, vectors)]
                        )
                    except sqlite3.OperationalError:
                        pass
                conn.commit()
                stored += len(db_rows)
                batch_done.update(sub)

                # Refresh the per-book embedded_count cache (see migrate_db) for
                # just the book(s) touched by this batch — a cheap, book-scoped
                # COUNT via idx_embeddings_book, not the old library-wide
                # GROUP BY that /api/books used to run on every page load.
                for touched_book_id in set(batch_book_ids):
                    c.execute(
                        "UPDATE books SET embedded_count = (SELECT COUNT(*) FROM embeddings WHERE book_id=?) WHERE id=?",
                        (touched_book_id, touched_book_id)
                    )
                conn.commit()

                with _embed_job_lock:
                    _embed_job['embedded'] = stored
                    _embed_job['processed'] = min(i + len(batch_done), len(ids))
                    _embed_job['keys_exhausted'] = keys_exhausted
                    _embed_job['rejected'] = rejected
                continue

            if kind == 'stopped':
                stack.append(sub)
                paused = True
                aborted = True
                break

            if kind == 'bad_request':
                # Google refuses this batch whatever the key. Split it to
                # isolate the offending slide(s): the rest is embedded normally.
                if len(rows) == 1:
                    bad_id = rows[0][0]
                    _embed_excluded_ids.add(bad_id)
                    rejected += 1
                    bad_streak.append(bad_id)
                    batch_done.update(sub)
                    print(f"[WARN] Google refused slide {bad_id} ({detail[:160]}) — skipping it for this session.")
                    if len(bad_streak) >= max(1, EMBED_REJECT_STREAK_LIMIT_CFG):
                        # So many refusals with no success in between: the request
                        # itself is the problem, not particular slides. Un-skip them.
                        for sid in bad_streak:
                            _embed_excluded_ids.discard(sid)
                            batch_done.discard(sid)
                        rejected -= len(bad_streak)
                        fatal_error = (f'رفض Google {len(bad_streak)} صفحات متتالية دون أي دفعة ناجحة بينها، '
                                       f'ما يدل على مشكلة في الطلب نفسه وليس في صفحات بعينها. التفاصيل: {detail}')
                        aborted = True
                        break
                    continue
                mid = len(sub) // 2
                stack.append(sub[mid:])
                stack.append(sub[:mid])  # popped first, so the first half is tried first
                continue

            if kind in ('quota', 'auth'):
                consecutive_failures += 1
                print(f"[WARN] Batch {i // EMBED_BATCH_SIZE + 1} failed with key #{key_index + 1} "
                      f"({kind}; consecutive failures: {consecutive_failures}/{KEY_EXHAUST_THRESHOLD})")
                stack.append(sub)  # retry this same work with the current or new key
                if consecutive_failures >= KEY_EXHAUST_THRESHOLD:
                    exhausted.add(key_index)
                    keys_exhausted = len(exhausted)
                    consecutive_failures = 0
                    print(f"[WARN] Key #{key_index + 1} considered exhausted ({kind}).")
                    nxt = _next_live_key(key_index, exhausted, len(keys))
                    if nxt is None:
                        print("[WARN] All embedding keys exhausted — stopping run.")
                        all_keys_dead = True
                        aborted = True
                        break
                    key_index = nxt
                    print(f"[INFO] Rotating to key #{key_index + 1}.")
                continue

            if kind == 'transient':
                # Not the key's fault (timeout / connection / server error): it
                # is NOT marked exhausted, the run just moves on to the next key
                # in case the problem clears up while it rotates.
                transient_failed.add(key_index)
                print(f"[WARN] Batch {i // EMBED_BATCH_SIZE + 1}: key #{key_index + 1} failed transiently "
                      f"after {EMBED_TRANSIENT_TRIES_CFG} tries ({detail[:160]}).")
                stack.append(sub)
                untried = [k for k in range(len(keys)) if k not in exhausted and k not in transient_failed]
                if not untried:
                    fatal_error = ('تعذّر الاتصال بخدمة التمثيلات الدلالية عبر جميع المفاتيح المتاحة '
                                   f'(انتهاء مهلة أو خطأ في الاتصال أو في الخادم). التفاصيل: {detail}')
                    aborted = True
                    break
                for step in range(1, len(keys) + 1):
                    cand = (key_index + step) % len(keys)
                    if cand in untried:
                        key_index = cand
                        break
                consecutive_failures = 0
                print(f"[INFO] Rotating to key #{key_index + 1} (previous key not marked exhausted).")
                continue

            # 'fatal': an unexpected HTTP status (e.g. 404 for a wrong model name)
            fatal_error = detail or 'خطأ غير متوقع من خدمة التمثيلات الدلالية.'
            stack.append(sub)
            aborted = True
            break

        if aborted:
            break

        i += EMBED_BATCH_SIZE  # only advance once the whole batch is handled
        batch_done = set()
        with _embed_job_lock:
            _embed_job['processed'] = min(i, len(ids))

        # Pacing between batches to respect free-tier TPM limits — slept in
        # small slices so a pause/cancel lands within a fraction of a second
        # instead of waiting out the whole embed_batch_sleep.
        if _embed_sleep(EMBED_BATCH_SLEEP_CFG):
            paused = True
            break

    # Whatever was not handled when the loop ended (pause, cancel, dead keys,
    # fatal error). For a run that finished on its own this is empty.
    remaining = [sid for sid in ids[i:] if sid not in batch_done]
    if paused or all_keys_dead or fatal_error:
        skipped = len(remaining)
    fingerprint_now = _slides_fingerprint(c) if paused else None

    conn.commit()
    conn.close()

    if not VEC_AVAILABLE:
        print("[WARN] sqlite-vec not installed — new embeddings were NOT synced to "
              "vec_embeddings. Semantic search will use the slower brute-force fallback "
              "until this is installed and migrate_embeddings_to_vec.py is (re-)run.")
    elif vec_sync_error:
        print(f"[WARN] vec_embeddings sync failed partway through this run: {vec_sync_error} "
              f"— {vec_synced}/{stored} new embeddings made it in. Run migrate_embeddings_to_vec.py "
              f"to sync the rest (it also picks up anything already in the `embeddings` table).")
    elif stored > 0:
        print(f"[INFO] vec_embeddings sync: {vec_synced}/{stored} new embeddings synced successfully.")
    if rejected:
        print(f"[INFO] {rejected} slide(s) refused by Google were skipped this run.")

    with _embed_job_lock:
        # A cancel rides on the pause machinery (it sets _pause_requested too),
        # but ends as a terminal 'cancelled' instead of a resumable 'paused'.
        # Only honored when the loop actually stopped early (paused is True);
        # a run that finished on its own just reports its normal result.
        cancelled = bool(_embed_job.get('_cancel_requested')) and paused
        _embed_job['_pause_requested'] = False
        _embed_job['_cancel_requested'] = False
        common = dict(
            embedded=stored, skipped=skipped, processed=len(ids) - len(remaining),
            keys_exhausted=keys_exhausted, rejected=rejected, paused_at=None,
        )
        if cancelled:
            # Already-stored embeddings stay in the table (nothing is rolled
            # back). A cancel is final: the next start is a fresh run, so key
            # rotation, exhausted keys, the saved work list and the skipped
            # (refused) slides are all reset.
            _embed_reset_run_state(also_excluded=True)
            _embed_job.update(running=False, status='cancelled', **common)
        elif paused:
            # Keep the exact key-rotation state (position, failure count and
            # every exhausted key) plus the remaining work list, so the next
            # /api/embed/start resumes where this left off without redoing
            # the library survey (if the slides table is unchanged by then).
            _embed_job['_key_index'] = key_index
            _embed_job['_consecutive_failures'] = consecutive_failures
            _embed_job['_exhausted'] = set(exhausted)
            _embed_job['_saved_ids'] = remaining
            _embed_job['_saved_fp'] = fingerprint_now
            common['paused_at'] = datetime.utcnow().isoformat()
            _embed_job.update(running=False, status='paused', **common)
        else:
            # Run reached a genuine terminal state (finished, every key
            # exhausted, or an error) rather than a pause — next time this job
            # starts it's a new attempt, so everything starts fresh.
            _embed_reset_run_state()
            if fatal_error:
                _embed_job.update(
                    running=False, status='error',
                    message=fatal_error + f'\nتم بناء {stored} تمثيلاً قبل التوقف.',
                    **common
                )
            else:
                _embed_job.update(
                    running=False,
                    status='done' if not all_keys_dead else 'partial',
                    **common
                )


def cosine_similarity(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ═══════════════════════════════════════════════════════════════
#  SQLITE-VEC SEMANTIC SEARCH
#
#  Replaces the brute-force Python cosine-similarity loop (which was
#  scanning all ~200K+ vectors on every single AI question, loaded fresh
#  from SQLite/JSON each time) with sqlite-vec — a SQLite extension that
#  stores vectors as compact binary and does the similarity search inside
#  SQLite itself, in C. Unlike the earlier FAISS-based approach, there is
#  no separate "load the whole index into RAM" step at all: SQLite reads
#  only the pages a given query actually touches, the same way it already
#  does for every other table in this app (slides, headings, etc.), so
#  memory use no longer scales with total library size, and there's no
#  multi-second index-load cost on first use each session.
# ═══════════════════════════════════════════════════════════════

def retrieve_via_embeddings(question, top_k=ASK_TOP_K, book_ids=None,
                            passage_char_cap=None, neighbor_stitching=None, q_vec=None):
    """Semantic retrieval: embed the question, then search via the
    vec_embeddings virtual table (sqlite-vec) for the top_k most similar
    slides. Falls back to the original brute-force cosine loop if
    sqlite-vec isn't installed or vec_embeddings hasn't been created yet
    (e.g. before migrate_embeddings_to_vec.py has been run). Returns None
    (not []) if embeddings aren't usable at all, so the caller knows to
    fall back to keyword search instead of concluding 'no relevant
    passages exist'.

    book_ids: optional list/set of book IDs to scope retrieval to (from the
    Ask panel's multi-book picker). None/empty means library-wide, unchanged
    from the original behavior. When scoped, filtering happens inside the
    vec MATCH query itself via vec_embeddings' book_id partition key column
    (added by migrate_embeddings_to_vec.py) — this is an exact pre-filter,
    not an approximation: only the selected books' vectors are ever ranked,
    so scoped results can never be starved by unrelated library-wide
    matches, no matter how narrow the scope or how large the library.

    passage_char_cap / neighbor_stitching: per-agent overrides (see
    AGENT_ASK_SETTINGS). None means the original config.ini values."""
    if passage_char_cap is None:
        passage_char_cap = ASK_PASSAGE_CHAR_CAP
    if neighbor_stitching is None:
        neighbor_stitching = NEIGHBOR_STITCHING
    if EMBEDDING_PROVIDER is None:
        return None

    # q_vec: an already-computed query embedding (Ask over library + scanned documents embeds the question
    # once when both indexes share a model and dimension); None = embed it here, as before.
    if q_vec is None:
        q_vec = embed_query(question)
    if not q_vec:
        return None

    if VEC_AVAILABLE:
        try:
            conn = get_vec_conn()
            c = conn.cursor()
            matched = vec_knn(c, q_vec, top_k, book_ids)  # [(slide_id, distance), ...] ranked nearest-first
        except sqlite3.OperationalError as e:
            print(f"[WARN] vec_embeddings query failed, falling back: {e}")
            matched = None  # vec_embeddings doesn't exist yet, or lacks book_id — see migrate_embeddings_to_vec.py
            conn.close()
        else:
            matched_slide_ids = [row[0] for row in matched]
            if not matched_slide_ids:
                conn.close()
                return [], []

            # Defensive cap: the query above already asks for k=top_k nearest
            # neighbors, but some sqlite-vec versions/configurations can
            # still return more rows than that. Without this, the IN (...)
            # clause below gets one placeholder per row and can blow past
            # SQLite's SQL variable limit ("too many SQL variables") on a
            # large library. Trimming here — before the placeholders are
            # built — keeps this query safe no matter what MATCH returns.
            matched_slide_ids = matched_slide_ids[:top_k]

            # distance is sqlite-vec's L2 distance (lower = more similar), not
            # a 0-1 score. Converted to a rough 0-1 similarity for display
            # purposes only — not used for ranking, since `matched` above is
            # already correctly distance-ordered.
            distance_by_id = {row[0]: row[1] for row in matched}

            placeholders = ','.join('?' * len(matched_slide_ids))
            c.execute(f"""
                SELECT sl.id, sl.book_id, b.title, b.part_label, sl.slide_number, sl.plain_text,
                       (SELECT text FROM headings h WHERE h.slide_id = sl.id ORDER BY h.id LIMIT 1) AS heading
                FROM slides sl
                JOIN books b ON sl.book_id = b.id
                WHERE sl.id IN ({placeholders})
            """, matched_slide_ids)
            info_by_id = {row[0]: row[1:] for row in c.fetchall()}

            # ── Batch-fetch neighbor slides (prev/next by slide_number within same book) ──
            # Build a lookup: (book_id, slide_number) → plain_text for all
            # neighbors needed, in a single query.
            neighbor_keys = set()
            for sid in matched_slide_ids:
                if sid not in info_by_id:
                    continue
                book_id, _title, _pl, slide_number, _pt, _h = info_by_id[sid]
                neighbor_keys.add((book_id, slide_number - 1))
                neighbor_keys.add((book_id, slide_number + 1))

            neighbor_text = {}  # (book_id, slide_number) → plain_text
            if neighbor_keys:
                # SQLite doesn't support tuple-IN, so use OR-expanded WHERE.
                or_clauses = ' OR '.join(
                    '(book_id = ? AND slide_number = ?)' for _ in neighbor_keys
                )
                nb_params = [v for pair in neighbor_keys for v in pair]
                c.execute(
                    f"SELECT book_id, slide_number, plain_text FROM slides WHERE {or_clauses}",
                    nb_params
                )
                for nb_book_id, nb_slide_num, nb_text in c.fetchall():
                    neighbor_text[(nb_book_id, nb_slide_num)] = nb_text or ''

            conn.close()

            # Preserve vec_embeddings' distance-ranked order (info_by_id
            # lookup doesn't guarantee order, so rebuild in ranked sequence).
            passages = []
            refs = []
            for sid in matched_slide_ids:
                if sid not in info_by_id:
                    continue
                if len(passages) >= top_k:
                    break
                book_id, title, part_label, slide_number, plain_text, heading = info_by_id[sid]
                label = heading if heading else f"صفحة {slide_number}"
                if part_label:
                    title = f"{title} - ج{part_label}"
                similarity = 1.0 / (1.0 + max(distance_by_id.get(sid, 0.0), 0.0))

                # ── Neighbor stitching ──
                # Matched page gets priority up to the full cap; whatever
                # budget remains is split evenly between prev and next.
                cap = passage_char_cap
                matched_text = (plain_text or '')[:cap]
                parts = [f"[المصدر: {title} - {label} (تشابه: {similarity:.2f})]{{{{R{len(refs)+1}}}}}"]
                if neighbor_stitching:
                    leftover = cap - len(matched_text)
                    neighbor_budget = leftover // 2
                    prev_text = neighbor_text.get((book_id, slide_number - 1), '')
                    next_text = neighbor_text.get((book_id, slide_number + 1), '')
                    if prev_text and neighbor_budget > 0:
                        parts.append(f"--- (سياق من الصفحة السابقة) ---\n{prev_text[-neighbor_budget:]}")
                parts.append(matched_text)
                if neighbor_stitching:
                    if next_text and neighbor_budget > 0:
                        parts.append(f"--- (تتمة من الصفحة التالية) ---\n{next_text[:neighbor_budget]}")

                passages.append('\n'.join(parts))
                refs.append({'book_id': book_id, 'slide_number': slide_number, 'title': title, 'label': label, 'ref_id': f'R{len(refs)+1}'})
            return passages, refs

    # ── Fallback: brute-force cosine loop (sqlite-vec unavailable/not migrated yet) ──
    print("[INFO] vec_embeddings unavailable — using brute-force cosine fallback "
          "(slower). Run migrate_embeddings_to_vec.py to build it.")
    conn = db_connect()
    c = conn.cursor()
    book_filter = ""
    params = []
    if book_ids:
        book_placeholders = ','.join('?' * len(book_ids))
        book_filter = f" WHERE e.book_id IN ({book_placeholders})"
        params = list(book_ids)
    c.execute(f"""
        SELECT e.slide_id, e.book_id, e.vector, b.title, b.part_label, sl.slide_number, sl.plain_text,
               (SELECT text FROM headings h WHERE h.slide_id = e.slide_id ORDER BY h.id LIMIT 1) AS heading
        FROM embeddings e
        JOIN books b ON e.book_id = b.id
        JOIN slides sl ON e.slide_id = sl.id
        {book_filter}
    """, params)
    rows = c.fetchall()

    if not rows:
        conn.close()
        return None

    scored = []
    for slide_id, book_id, vector_json, title, part_label, slide_number, plain_text, heading in rows:
        try:
            vec = json.loads(vector_json)
        except (TypeError, ValueError):
            continue
        scored.append((cosine_similarity(q_vec, vec), book_id, title, part_label, slide_number, plain_text, heading))

    scored.sort(key=lambda x: x[0], reverse=True)

    # ── Batch-fetch neighbor slides for top_k results ──
    neighbor_keys = set()
    for score, book_id, title, part_label, slide_number, plain_text, heading in scored[:top_k]:
        neighbor_keys.add((book_id, slide_number - 1))
        neighbor_keys.add((book_id, slide_number + 1))

    neighbor_text = {}
    if neighbor_keys:
        or_clauses = ' OR '.join(
            '(book_id = ? AND slide_number = ?)' for _ in neighbor_keys
        )
        nb_params = [v for pair in neighbor_keys for v in pair]
        c.execute(
            f"SELECT book_id, slide_number, plain_text FROM slides WHERE {or_clauses}",
            nb_params
        )
        for nb_book_id, nb_slide_num, nb_text in c.fetchall():
            neighbor_text[(nb_book_id, nb_slide_num)] = nb_text or ''

    conn.close()

    passages = []
    refs = []
    for score, book_id, title, part_label, slide_number, plain_text, heading in scored[:top_k]:
        label = heading if heading else f"صفحة {slide_number}"
        if part_label:
            title = f"{title} - ج{part_label}"
        # score here is cosine similarity itself (already 0-1-ish), unlike
        # the vec_embeddings branch above which has to derive one from an
        # L2 distance — shown as-is.

        # ── Neighbor stitching ──
        cap = passage_char_cap
        matched_text = (plain_text or '')[:cap]
        parts = [f"[المصدر: {title} - {label} (تشابه: {score:.2f})]{{{{R{len(refs)+1}}}}}"]
        if neighbor_stitching:
            leftover = cap - len(matched_text)
            neighbor_budget = leftover // 2
            prev_text = neighbor_text.get((book_id, slide_number - 1), '')
            next_text = neighbor_text.get((book_id, slide_number + 1), '')
            if prev_text and neighbor_budget > 0:
                parts.append(f"--- (سياق من الصفحة السابقة) ---\n{prev_text[-neighbor_budget:]}")
        parts.append(matched_text)
        if neighbor_stitching:
            if next_text and neighbor_budget > 0:
                parts.append(f"--- (تتمة من الصفحة التالية) ---\n{next_text[:neighbor_budget]}")

        passages.append('\n'.join(parts))
        refs.append({'book_id': book_id, 'slide_number': slide_number, 'title': title, 'label': label, 'ref_id': f'R{len(refs)+1}'})
    return passages, refs


def retrieve_via_fts(question, top_k=ASK_TOP_K, book_ids=None,
                     passage_char_cap=None, neighbor_stitching=None):
    """Keyword-search fallback for context retrieval, used when no
    embedding provider is configured or the embedding call itself fails.

    book_ids: optional list/set of book IDs to scope the search to (mirrors
    /api/search's existing scope filter, just applied here for Ask).

    passage_char_cap / neighbor_stitching: per-agent overrides (see
    AGENT_ASK_SETTINGS). None means the original config.ini values."""
    if passage_char_cap is None:
        passage_char_cap = ASK_PASSAGE_CHAR_CAP
    if neighbor_stitching is None:
        neighbor_stitching = NEIGHBOR_STITCHING
    norm_q = normalize_arabic(question)
    match_expr = build_fts_match(norm_q, prefix=False)
    if not match_expr:
        return [], []

    book_filter = ""
    book_params = []
    if book_ids:
        book_placeholders = ','.join('?' * len(book_ids))
        book_filter = f" AND s.book_id IN ({book_placeholders})"
        book_params = list(book_ids)

    conn = db_connect()
    c = conn.cursor()
    rows = []
    try:
        c.execute(f"""
            SELECT sl.book_id, b.title, b.part_label, sl.slide_number, s.heading_text, s.normalized_text
            FROM search_index s
            JOIN books b ON s.book_id = b.id
            JOIN slides sl ON s.slide_id = sl.id
            WHERE s.normalized_text MATCH ? {book_filter}
            ORDER BY rank LIMIT ?
        """, [match_expr] + book_params + [top_k])
        rows = c.fetchall()
    except sqlite3.OperationalError:
        like_q = '%' + escape_like(norm_q) + '%'
        c.execute(f"""
            SELECT sl.book_id, b.title, b.part_label, sl.slide_number, s.heading_text, s.normalized_text
            FROM search_index s
            JOIN books b ON s.book_id = b.id
            JOIN slides sl ON s.slide_id = sl.id
            WHERE s.normalized_text LIKE ? ESCAPE '\\' {book_filter}
            LIMIT ?
        """, [like_q] + book_params + [top_k])
        rows = c.fetchall()

    # ── Batch-fetch neighbor slides ──
    neighbor_keys = set()
    for book_id, title, part_label, slide_number, heading_text, text in rows:
        neighbor_keys.add((book_id, slide_number - 1))
        neighbor_keys.add((book_id, slide_number + 1))

    neighbor_text = {}
    if neighbor_keys:
        or_clauses = ' OR '.join(
            '(book_id = ? AND slide_number = ?)' for _ in neighbor_keys
        )
        nb_params = [v for pair in neighbor_keys for v in pair]
        c.execute(
            f"SELECT book_id, slide_number, plain_text FROM slides WHERE {or_clauses}",
            nb_params
        )
        for nb_book_id, nb_slide_num, nb_text in c.fetchall():
            neighbor_text[(nb_book_id, nb_slide_num)] = nb_text or ''

    conn.close()

    # No similarity score here — FTS5 keyword matching isn't a 0-1-scored
    # ranking the way embeddings are, so only the part title is added,
    # matching what the embeddings paths above now include.
    passages = []
    refs = []
    for book_id, title, part_label, slide_number, heading_text, text in rows:
        label = heading_text if heading_text else f"صفحة {slide_number}"
        if part_label:
            title = f"{title} - ج{part_label}"

        # ── Neighbor stitching ──
        cap = passage_char_cap
        matched_text = (text or '')[:cap]
        parts = [f"[المصدر: {title} - {label}]{{{{R{len(refs)+1}}}}}"]
        if neighbor_stitching:
            leftover = cap - len(matched_text)
            neighbor_budget = leftover // 2
            prev_text = neighbor_text.get((book_id, slide_number - 1), '')
            next_text = neighbor_text.get((book_id, slide_number + 1), '')
            if prev_text and neighbor_budget > 0:
                parts.append(f"--- (سياق من الصفحة السابقة) ---\n{prev_text[-neighbor_budget:]}")
        parts.append(matched_text)
        if neighbor_stitching:
            if next_text and neighbor_budget > 0:
                parts.append(f"--- (تتمة من الصفحة التالية) ---\n{next_text[:neighbor_budget]}")

        passages.append('\n'.join(parts))
        refs.append({'book_id': book_id, 'slide_number': slide_number, 'title': title, 'label': label, 'ref_id': f'R{len(refs)+1}'})
    return passages, refs


def retrieve_context_passages(question, top_k=ASK_TOP_K, book_ids=None,
                              passage_char_cap=None, neighbor_stitching=None, q_vec=None):
    result = retrieve_via_embeddings(question, top_k, book_ids=book_ids,
                                     passage_char_cap=passage_char_cap,
                                     neighbor_stitching=neighbor_stitching, q_vec=q_vec)
    if result is not None:
        return result
    return retrieve_via_fts(question, top_k, book_ids=book_ids,
                            passage_char_cap=passage_char_cap,
                            neighbor_stitching=neighbor_stitching)


# Every passage fed to the model carries a hidden tag right after its own
# [المصدر: ...] marker, e.g. "...]{{R3}}" -- R3 being that passage's index
# into `refs` (see retrieve_via_embeddings / retrieve_via_fts). Instructing
# the model to copy that same tag immediately after its own citation is
# what makes linkify_citations() below able to match a citation back to an
# exact book_id/slide_number afterwards, rather than fuzzy-matching the
# visible Arabic title/label text (which the model may paraphrase, round,
# or reorder, and which collides whenever two passages share a title).
CITATION_TAG_INSTRUCTION = (
    "كل مقتطف من المقتطفات المقدمة يبدأ بعلامة مصدر تنتهي برمز خفي بالصيغة "
    "{{Rن}} (مثل {{R1}} أو {{R2}}). لكل ادعاء مأخوذ من المقتطفات، التزم "
    "بالخطوتين التاليتين معًا، فكل منهما مطلوبة بشكل مستقل عن الأخرى ولا "
    "تُغني إحداهما عن الأخرى:\n"
    "1. اذكر نصًا اسم الكتاب والقسم الذي استُقي منه الادعاء.\n"
    "2. مباشرة بعد ذلك -- بأي صياغة تراها مناسبة لعرض اسم الكتاب والقسم -- "
    "ضع الرمز الخفي فور نهاية استشهادك، تمامًا كما ورد في ذلك المقتطف، دون "
    "أي تعديل أو حذف — فهو ضروري لربط الاستشهاد بمصدره الصحيح آليًا، ولن "
    "يظهر للمستخدم النهائي.\n\n"
    "مثال: ...قول ابن تيمية في هذه المسألة [المصدر: مجموع الفتاوى - "
    "المجلد الثالث]{{R2}}..."
)


# ── Turning the model's raw citation text into clickable source links ──
# The model's answer is free text; the only reliable, structured link back
# to a specific book_id/slide_number is the {{Rn}} tag it was instructed to
# echo back (see CITATION_TAG_INSTRUCTION above). This runs once, right
# after the model responds and before the answer is saved to history or
# returned to the client -- so both the main AI pane and the 🔍 block
# overlay (which both just render this same stored `answer` string, see
# openBlockModal() in app.js) get linked citations for free, with no
# separate handling needed on either surface.
#
# In practice the model does NOT reliably keep citing in the exact
# "[المصدر: عنوان - تسمية]" bracket form it was shown in the passage
# markers -- it may cite with no bracket at all (bare prose + the tag), or
# use a different wrapper entirely (parentheses, a different label word,
# wrapped in markdown emphasis characters). An earlier version of this
# regex required the literal "[المصدر: ...]" prefix immediately before the
# tag and silently failed to match anything else, which left the raw,
# meant-to-be-invisible {{Rn}} tag sitting in the visible answer whenever
# the model's citation didn't match that one exact shape -- a real bug,
# not just an unlinked citation. The two concerns are separated below:
# stripping the tag from what's shown to the user must ALWAYS succeed,
# no matter how the model phrased the citation around it; turning it into
# an actual link is a best-effort addition on top of that guarantee, not
# a precondition for it.
CITATION_TAG_RE = re.compile(
    r'(?:[*_]{0,2}(?P<span>\[[^\]]*\]|\([^)]*\))[*_]{0,2}\s*)?\{\{R(?P<ref_num>\d+)\}\}'
)


def linkify_citations(answer, refs):
    """Strips every '{{Rn}}' tag from the model's raw answer -- this part
    always happens, regardless of what (if anything) precedes the tag, so
    the hidden tag can never leak into what the user sees. Additionally,
    when the tag is immediately preceded by something that looks like a
    citation (a '[...]' or '(...)' span, optionally wrapped in markdown
    emphasis characters the model sometimes adds), that span is turned
    into a link to the matching book_id/slide_number. When no such span
    is present, or its Rn doesn't match a ref from this question (model
    error or a garbled tag), a small generic '[مصدر]' link is inserted
    in the bare-tag case so there's still something clickable, or the
    span text is kept as plain, unlinked text if one was present but its
    ref couldn't be resolved."""
    ref_by_id = {r.get('ref_id'): r for r in refs if r.get('ref_id')}

    def _replace(m):
        ref = ref_by_id.get('R' + m.group('ref_num'))
        span = m.group('span')
        if not ref:
            return span or ''
        # Not raw <a> HTML: the frontend runs escapeHtml() on the whole
        # answer before inserting it (defends against literal '<'/'>' the
        # model might output as plain text), which would mangle real HTML
        # tags inserted here. These ⟦...⟧ markers use no characters
        # escapeHtml() touches, so they survive that pass intact and get
        # swapped for real <a> elements client-side afterwards -- see
        # linkifyCitationMarkers() in app.js.
        label = span if span else '[مصدر]'
        if ref.get('source') == 'ocr':
            # Scanned page: opens in the PDF reader at this PDF page (never the HTML slide overlay).
            return f'⟦CITE:ocr:{ref["book_id"]}:{ref["pdf_page"]}⟧{label}⟦/CITE⟧'
        return f'⟦CITE:{ref["book_id"]}:{ref["slide_number"]}⟧{label}⟦/CITE⟧'

    return CITATION_TAG_RE.sub(_replace, answer)


# Added to the prompt only when scanned-page passages are among the excerpts.
OCR_PASSAGE_NOTE = (
    "ملاحظة عن المقتطفات المصوَّرة: المقتطفات التي تحمل علامة مصدرها كلمة «(مصوَّر)» نصوص استُخرجت آليًا "
    "من صفحات ممسوحة (OCR) وقد تتضمن أخطاءً في الحروف أو الترقيم، فلا تبنِ حكمًا على لفظ مشكوك فيه. "
    "انقل اسم المصدر ورقم الصفحة كما ورد في علامة المصدر دون تغيير، وأبقِ رقم الصفحة المطبوعة (ص) "
    "ورقم صفحة ملف PDF منفصلين ولا تخلط بينهما."
)


def build_ai_prompt(question, context, mode='strict', has_scanned=False):
    """Build the prompt with RAG context.

    mode='strict' (default, original behavior): answer only from the
    provided excerpts; say so explicitly if they don't cover the question.

    mode='extended': treat the excerpts as a foundation and permit the
    model to supplement with its own general knowledge, while keeping the
    library excerpts as the primary grounding so the answer stays
    distinguishable between what comes from the user's library and what's
    drawn from the model's own knowledge.
    """
    if mode == 'extended':
        system_prompt = (
            "أنت مساعد بحثي متخصص في النصوص الإسلامية. "
            "استخدم المقتطفات المقدمة أدناه كأساس رئيسي لإجابتك. "
            "يمكنك إكمال الإجابة وتوسيعها بمعرفتك العامة عند الحاجة لتقديم إجابة أوفى وأكثر فائدة، "
            "لكن وضّح بشكل واضح متى تكون تستند إلى معرفتك العامة بدلاً من المقتطفات المقدمة.\n\n"
            + CITATION_TAG_INSTRUCTION
        )
    else:
        system_prompt = (
            "أنت مساعد بحثي متخصص في النصوص الإسلامية. "
            "أجب بناءً فقط على المقتطفات المقدمة أدناه، ولا تستعن بأي معلومة خارجها. "
            "اجتهد في استخلاص كل ما تحمله المقتطفات من معلومات ذات صلة بالسؤال، "
            "واعرض إجابتك بشكل مفصّل ووافٍ ما دام النص يسعف بذلك. "
            "إذا لم تحتوِ المقتطفات على إجابة، قل بوضوح أن المعلومة غير موجودة في المكتبة.\n\n"
            + CITATION_TAG_INSTRUCTION
        )
    if has_scanned:
        system_prompt += "\n\n" + OCR_PASSAGE_NOTE
    return f"{system_prompt}\n\nالمقتطفات من المكتبة:\n{context}\n\nالسؤال: {question}\n\nالإجابة:"


def call_gemini(prompt, api_key):
    """Call Google Gemini, trying the primary model first and falling back
    to the secondary one if the primary fails for any reason (unavailable,
    quota, transient error, etc.)."""
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": GENERATION_TEMPERATURE, "maxOutputTokens": GEMINI_MAX_OUTPUT_TOKENS}
    }
    last_error = None
    for model in (GEMINI_MODEL, GEMINI_FALLBACK_MODEL):
        try:
            url = GEMINI_GENERATE_URL_TEMPLATE.format(model=model)
            resp = requests.post(
                f"{url}?key={api_key}", json=payload,
                headers={"Content-Type": "application/json"}, timeout=API_TIMEOUT
            )
            resp.raise_for_status()
            return resp.json()['candidates'][0]['content']['parts'][0]['text']
        except Exception as e:
            last_error = e
            continue
    return f"خطأ في الاتصال بـGemini (تمت تجربة {GEMINI_MODEL} و{GEMINI_FALLBACK_MODEL}): {last_error}"


def call_other_model(prompt, api_key):
    """Call the optional extra model through an OpenAI-compatible
    chat-completions endpoint. URL, model name, key, token limit,
    temperature and timeout all come from the OTHER AI MODEL block in
    config.ini."""
    try:
        payload = {
            "model": OTHER_MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": OTHER_MODEL_TEMPERATURE,
            "max_tokens": OTHER_MODEL_MAX_TOKENS
        }
        resp = requests.post(
            OTHER_MODEL_URL,
            json=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=OTHER_MODEL_TIMEOUT
        )
        resp.raise_for_status()
        data = resp.json()
        # Some providers answer HTTP 200 with an {"error": ...} body.
        if isinstance(data, dict) and data.get('error'):
            err = data['error']
            msg = err.get('message') if isinstance(err, dict) else err
            return f"خطأ من {OTHER_MODEL_LABEL}: {msg}"
        choice = data['choices'][0]
        content = (choice.get('message') or {}).get('content')
        # content can come back null/empty (e.g. a reasoning model spent the
        # whole max_tokens budget thinking). Return a readable message
        # instead of None, which would crash the citation step downstream.
        if not content:
            return (f"{OTHER_MODEL_LABEL} أعاد ردًا فارغًا "
                    f"(finish_reason: {choice.get('finish_reason')}). "
                    f"جرّب رفع other_model_max_tokens في config.ini أو اختيار نموذج آخر.")
        return content
    except Exception as e:
        return f"خطأ في الاتصال بـ{OTHER_MODEL_LABEL}: {str(e)}"


# ═══════════════════════════════════════════════════════════════
#  FTS5 HELPERS
# ═══════════════════════════════════════════════════════════════

_TO_ARABIC_DIGITS = {0x30 + i: 0x0660 + i for i in range(10)}


def build_fts_match(normalized_query, prefix=True, exact_phrase=False):
    words = re.findall(r'\S+', normalized_query)
    if not words:
        return None
    # Hedge: any term containing digits is searched in BOTH its Western and
    # Arabic-Indic form, so books whose stored/indexed text still uses
    # Arabic-Indic digits are found without a reindex.
    def _variants(text):
        ar = text.translate(_TO_ARABIC_DIGITS)
        return [text, ar] if ar != text else [text]
    if exact_phrase:
        # A single quoted FTS5 phrase requires the terms to appear
        # adjacent and in this exact order — this is what actually
        # gives "loose AND-of-terms" search its exact-match counterpart,
        # rather than just re-wrapping each word individually (which
        # FTS5 would still treat as an implicit AND, not a phrase).
        phrases = ['"%s"' % v.replace('"', '""') for v in _variants(' '.join(words))]
        return phrases[0] if len(phrases) == 1 else '(' + ' OR '.join(phrases) + ')'
    parts = []
    for i, w in enumerate(words):
        star = '*' if (prefix and i == len(words) - 1) else ''
        terms = ['"%s"%s' % (v.replace('"', '""'), star) for v in _variants(w)]
        parts.append(terms[0] if len(terms) == 1 else '(' + ' OR '.join(terms) + ')')
    # FTS5 rejects implicit-AND juxtaposition next to a parenthesised OR group,
    # so use explicit AND when any term was expanded (digit-free queries keep
    # the original space-joined form).
    return (' AND ' if any(x.startswith('(') for x in parts) else ' ').join(parts)


def escape_like(s):
    return s.replace('\\', '\\\\').replace('%', r'\%').replace('_', r'\_')


# ═══════════════════════════════════════════════════════════════
#  API ROUTES
# ═══════════════════════════════════════════════════════════════

@app.route('/')
def index():
    return render_template('index.html', related_pages_enabled=RELATED_PAGES_ENABLED)


@app.route('/api/library_write_lock_status')
def library_write_lock_status():
    """Polled by the frontend on load (in case a background bulk TOC
    import from an earlier page session is still running) and used to
    decide whether the seven library-write buttons should render
    disabled."""
    return jsonify({'busy': _library_write_lock.locked(), 'label': _library_write_state['label']})


@app.route('/api/crosswalk/status')
def crosswalk_status():
    """Polled once on page load so the toggle button's initial state
    (and the frontend's crosswalkEnabled flag, which every later
    crosswalk-consuming feature checks before doing any extra work)
    reflects whatever was left on from a previous session."""
    return jsonify({'enabled': _crosswalk_enabled})


@app.route('/api/crosswalk/toggle', methods=['POST'])
def crosswalk_toggle():
    """Flips the master toggle and persists it immediately, so the new
    state survives a server restart."""
    global _crosswalk_enabled
    _crosswalk_enabled = not _crosswalk_enabled
    save_ui_state({'crosswalk_enabled': _crosswalk_enabled})
    return jsonify({'enabled': _crosswalk_enabled})


@app.route('/api/ui-state')
def ui_state_get():
    """Returns the full unified UI-state object (font, last-read book +
    scroll position, focus-mode books, sidebar/curtain widths, curtain
    open state, last-picked tafsir/e3rab/asbab/nasekh books, last-picked
    translation, and the crosswalk flag). Polled once on page load by
    every frontend piece that used to read its own localStorage key, so
    all of it survives a different browser, a cleared cache, or a
    wrapped desktop launcher with an ephemeral profile."""
    return jsonify(_ui_state)


@app.route('/api/ui-state', methods=['POST'])
def ui_state_post():
    """Accepts a partial JSON patch (any subset of the keys in
    _UI_STATE_DEFAULTS) and merges it into the persisted unified state.
    Unknown keys are silently ignored rather than rejected, so a stale
    frontend build can never corrupt the file."""
    patch = request.get_json(silent=True)
    if not isinstance(patch, dict):
        return jsonify({'error': 'expected a JSON object'}), 400
    new_state = save_ui_state(patch)
    return jsonify(new_state)


# ── Cross-reference rebuild, chained after a library Refresh ──
# After a Refresh that added / changed / removed books, the three library-slide
# crosswalk passes (build_crosswalk.py -> build_library_hadith_crosswalk.py ->
# build_quoted_phrases.py, in that order) bring crosswalk.db up to date. They
# are incremental (only new slide ids are scanned; rows of removed or changed
# books are cleaned up), and stay separate scripts -- this just runs them.
#
# /api/refresh hands its _library_write_lock over to the background thread
# below (same hand-over pattern as the embedding job), so no other
# library-writing operation can slip in between the scan and the passes. The
# thread releases the lock when the last pass ends or one fails. Progress is
# polled via /api/crosswalk/build_status.
_CROSSWALK_PASSES = [
    ('build_crosswalk.py', 'الآيات'),
    ('build_library_hadith_crosswalk.py', 'الأحاديث'),
    ('build_quoted_phrases.py', 'النقول المقتبسة'),
]
_crosswalk_job_lock = threading.Lock()
_crosswalk_job = {'running': False, 'status': 'idle', 'steps': [], 'error': None}
_crosswalk_proc = None


def _crosswalk_kill_child():
    proc = _crosswalk_proc
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
        except Exception:
            pass


import atexit
atexit.register(_crosswalk_kill_child)  # don't leave a pass running after the app exits


def _run_crosswalk_job():
    global _crosswalk_proc
    final_status, final_error = 'done', None
    try:
        env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
        for i, (script, _label) in enumerate(_CROSSWALK_PASSES):
            with _crosswalk_job_lock:
                _crosswalk_job['steps'][i]['status'] = 'running'
            print(f"[crosswalk] running {script} ...")
            last_ok, tail = '', collections.deque(maxlen=6)
            _crosswalk_proc = subprocess.Popen(
                [sys.executable, script], cwd=str(BASE_DIR), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace',
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            for line in _crosswalk_proc.stdout:
                line = line.rstrip()
                if not line:
                    continue
                print(f"[crosswalk] {line}")
                tail.append(line)
                if line.startswith('[OK]'):
                    last_ok = line[4:].strip()
            rc = _crosswalk_proc.wait()
            with _crosswalk_job_lock:
                step = _crosswalk_job['steps'][i]
                if rc == 0:
                    step['status'] = 'ok'
                    step['summary'] = last_ok
                else:
                    step['status'] = 'failed'
                    step['summary'] = ' | '.join(tail)[-300:]
            if rc != 0:
                final_status = 'error'
                final_error = f'توقف التحديث عند {script} (رمز الخروج {rc}).'
                print(f"[crosswalk] {script} failed (exit code {rc}); remaining passes skipped.")
                break
    except Exception as e:
        final_status, final_error = 'error', str(e)
        print(f"[crosswalk] job failed: {e}")
    finally:
        _crosswalk_proc = None
        release_library_write_lock()
        with _crosswalk_job_lock:
            for st in _crosswalk_job['steps']:
                if st['status'] == 'running':
                    st['status'] = 'failed'
                elif st['status'] == 'pending':
                    st['status'] = 'skipped'
            _crosswalk_job['running'] = False
            _crosswalk_job['status'] = final_status
            _crosswalk_job['error'] = final_error


def _start_crosswalk_job():
    """Called by /api/refresh while it still holds _library_write_lock.
    Returns True if the background thread started -- the lock then belongs
    to that thread, which releases it; False means nothing started and the
    caller keeps (and must release) the lock."""
    with _crosswalk_job_lock:
        if _crosswalk_job['running']:
            return False
        # running/status are set HERE, before the thread starts and before
        # /api/refresh returns, so the first status poll can never read 'idle'.
        _crosswalk_job['running'] = True
        _crosswalk_job['status'] = 'running'
        _crosswalk_job['error'] = None
        _crosswalk_job['steps'] = [
            {'script': s, 'label': l, 'status': 'pending', 'summary': ''}
            for (s, l) in _CROSSWALK_PASSES
        ]
    _library_write_state['label'] = 'الإحالات المرجعية'
    try:
        threading.Thread(target=_run_crosswalk_job, daemon=True).start()
    except Exception as e:
        print(f"[crosswalk] could not start job: {e}")
        with _crosswalk_job_lock:
            _crosswalk_job['running'] = False
            _crosswalk_job['status'] = 'idle'
        return False
    return True


@app.route('/api/crosswalk/build_status')
def crosswalk_build_status():
    with _crosswalk_job_lock:
        return jsonify({
            'running': _crosswalk_job['running'],
            'status': _crosswalk_job['status'],
            'error': _crosswalk_job['error'],
            'steps': [dict(s) for s in _crosswalk_job['steps']],
        })


@app.route('/api/refresh', methods=['POST'])
def refresh():
    if not acquire_library_write_lock('تحديث المكتبة'):
        return jsonify({'status': 'error', 'message': f"عملية أخرى قيد التنفيذ حالياً: {_library_write_state['label']}"}), 409
    lock_handed_over = False
    try:
        stats = scan_library()
        # Books added / changed / removed -> bring crosswalk.db up to date in
        # the background; the lock goes with the job (see _start_crosswalk_job).
        crosswalk = 'skipped'
        if (stats.get('added', 0) + stats.get('updated', 0) + stats.get('removed', 0)) > 0:
            if _start_crosswalk_job():
                lock_handed_over = True
                crosswalk = 'started'
        return jsonify({'status': 'ok', **stats, 'crosswalk': crosswalk})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500
    finally:
        if not lock_handed_over:
            release_library_write_lock()


@app.route('/api/embed/start', methods=['POST'])
def embed_start():
    """Starts (or resumes, after a pause) the backgrounded embedding
    generation job. Same mechanism either way: the job's missing-embeddings
    query always re-derives its work list from what's not yet embedded, so
    calling this again after a pause naturally continues from exactly
    where it left off (see _run_embedding_job's docstring)."""
    with _embed_job_lock:
        if _embed_job['running']:
            return jsonify({'status': 'error', 'message': 'عملية بناء التمثيلات تعمل بالفعل.'}), 400
        # Set running/status HERE, atomically with the check above under the
        # same lock — not later inside the background thread. The thread's
        # own coverage-snapshot + missing-embeddings query can take well
        # over a second on a large library (tens of thousands of rows), and
        # /api/embed/status was reporting the stale 'idle' default the
        # whole time that query ran. The frontend's poll treated that as a
        # finished job (0 missing) and reset the button to idle while the
        # real job kept running server-side underneath it — which is also
        # why a "pause" click never worked: the button thought there was
        # nothing left to pause. Setting the flag here closes that window
        # entirely: by the time this route returns 200, /api/embed/status
        # is guaranteed to already read 'running'.
        _embed_job['running'] = True
        _embed_job['status'] = 'running'
        _embed_job['message'] = None
        _embed_job['_pause_requested'] = False
        _embed_job['_cancel_requested'] = False
    # Acquired here (before the thread starts) and released inside
    # _run_embedding_job's finally — not when this request returns, since
    # the real work continues in the background thread afterward. Released
    # early if pause_requested lands, and re-acquired by the next
    # /api/embed/start call on resume.
    if not acquire_library_write_lock('⚡ تمثيلات'):
        with _embed_job_lock:
            _embed_job['running'] = False
            _embed_job['status'] = 'idle'
        return jsonify({'status': 'error', 'message': f"عملية أخرى قيد التنفيذ حالياً: {_library_write_state['label']}"}), 409
    try:
        thread = threading.Thread(target=_run_embedding_job, daemon=True)
        thread.start()
    except Exception:
        with _embed_job_lock:
            _embed_job['running'] = False
            _embed_job['status'] = 'idle'
        release_library_write_lock()
        raise
    return jsonify({'status': 'ok'})


@app.route('/api/embed/status')
def embed_status():
    with _embed_job_lock:
        snapshot = {k: v for k, v in _embed_job.items() if not k.startswith('_')}
    return jsonify(snapshot)


@app.route('/api/embed/pause', methods=['POST'])
def embed_pause():
    """Requests a pause at the next batch boundary — see
    _run_embedding_job's docstring for why resumption needs no separate
    checkpoint. Mirrors /api/import_toc_all/stop's stop_requested pattern,
    just framed as a resumable pause instead of a terminal stop."""
    with _embed_job_lock:
        if not _embed_job['running']:
            return jsonify({'status': 'error', 'message': 'لا توجد عملية جارية لإيقافها مؤقتاً.'}), 400
        _embed_job['_pause_requested'] = True
    return jsonify({'status': 'ok'})


@app.route('/api/embed/cancel', methods=['POST'])
def embed_cancel():
    """Like /api/embed/pause (lands at the next batch boundary), but the run
    ends as 'cancelled' rather than a resumable 'paused'. Embeddings already
    stored are kept; only the paused/resume state is dropped."""
    with _embed_job_lock:
        if not _embed_job['running']:
            return jsonify({'status': 'error', 'message': 'لا توجد عملية جارية لإلغائها.'}), 400
        _embed_job['_cancel_requested'] = True
        _embed_job['_pause_requested'] = True
    return jsonify({'status': 'ok'})


@app.route('/api/rebuild_index', methods=['POST'])
def rebuild_index():
    """Sync vec_embeddings with the embeddings table — a safety net for
    rows that exist in embeddings but are missing from vec_embeddings
    (e.g. added before migrate_embeddings_to_vec.py was ever run, or if
    that table was dropped/corrupted). Normal embedding runs already keep
    the two in sync automatically; this exists for catching up after the
    fact, without needing to touch the command line."""
    if not VEC_AVAILABLE:
        return jsonify({
            'status': 'error',
            'message': 'مكتبة sqlite-vec غير مثبتة. شغّل: pip install sqlite-vec'
        }), 400

    if not acquire_library_write_lock('إعادة بناء الفهرس'):
        return jsonify({'status': 'error', 'message': f"عملية أخرى قيد التنفيذ حالياً: {_library_write_state['label']}"}), 409

    try:
        conn = get_vec_conn()
        c = conn.cursor()
        try:
            c.execute("SELECT COUNT(*) FROM vec_embeddings")
        except sqlite3.OperationalError:
            conn.close()
            return jsonify({
                'status': 'error',
                'message': 'جدول vec_embeddings غير موجود بعد — شغّل migrate_embeddings_to_vec.py أولاً.'
            }), 400

        c.execute("""
            SELECT e.slide_id, e.book_id, e.vector FROM embeddings e
            WHERE e.slide_id NOT IN (SELECT rowid FROM vec_embeddings)
        """)
        missing = c.fetchall()
        synced = 0
        for slide_id, book_id, vector_json in missing:
            try:
                vec = json.loads(vector_json)
            except (TypeError, ValueError):
                continue
            c.execute(
                "INSERT OR REPLACE INTO vec_embeddings(rowid, embedding, book_id) VALUES (?, ?, ?)",
                (slide_id, sqlite_vec.serialize_float32(vec), book_id)
            )
            synced += 1
        conn.commit()

        # Catch the compact 1-bit index up too (no-op if it hasn't been
        # built yet — run build_binary_index.py once for that).
        bin_synced = 0
        try:
            c.execute("""
                SELECT e.slide_id, e.book_id FROM embeddings e
                WHERE e.slide_id NOT IN (SELECT rowid FROM vec_embeddings_bin)
            """)
            for slide_id, book_id in c.fetchall():
                row = c.execute("SELECT embedding FROM vec_embeddings WHERE rowid=?", (slide_id,)).fetchone()
                if not row:
                    continue
                c.execute(
                    "INSERT OR REPLACE INTO vec_embeddings_bin(rowid, embedding, book_id) "
                    "VALUES (?, vec_quantize_binary(?), ?)",
                    (slide_id, row[0], book_id)
                )
                bin_synced += 1
            conn.commit()
        except sqlite3.OperationalError:
            pass

        c.execute("SELECT COUNT(*) FROM vec_embeddings")
        total = c.fetchone()[0]
        conn.close()
        return jsonify({'status': 'ok', 'synced': synced, 'vector_count': total, 'bin_synced': bin_synced})
    finally:
        release_library_write_lock()


@app.route('/api/logs')
def get_logs():
    """Polling endpoint for the in-browser console panel. Returns every
    buffered log line newer than `since`, plus `latest` (the newest
    sequence number currently buffered) so the client knows what to pass
    on its next poll. Omitting `since` (or passing 0) returns the whole
    current buffer — used the first time the panel is opened in a
    session, so the user isn't staring at an empty panel and can see
    everything printed since the server started."""
    try:
        since = int(request.args.get('since', 0))
    except (TypeError, ValueError):
        since = 0
    with _log_lock:
        lines = [{'seq': seq, 'text': text} for seq, text in _log_buffer if seq > since]
        latest = _log_seq
    return jsonify({'lines': lines, 'latest': latest})


def _terminate_server():
    killed_wrapper = False
    if os.name == 'nt':
        pid_file = BASE_DIR / 'server_pid.txt'
        try:
            if pid_file.exists():
                wrapper_pid = pid_file.read_text().strip()
                # Only trust the PID file when it names OUR OWN wrapper (our parent). A stale or overwritten
                # file (e.g. left by another launch) must never make us kill a different server's process.
                if wrapper_pid.isdigit() and int(wrapper_pid) == os.getppid():
                    subprocess.run(
                        ['taskkill', '/F', '/T', '/PID', wrapper_pid],
                        capture_output=True
                    )
                    killed_wrapper = True
        except Exception:
            pass

    if not killed_wrapper:
        # No PID file (not launched via start_server.bat), or the
        # taskkill attempt above failed for some reason — fall back to
        # ending at least this process directly. On Windows this may
        # still leave a wrapping cmd window open with a bare prompt,
        # but the server itself stops either way.
        os._exit(0)


# ── Auto-shutdown when the browser tab is closed ─────────────────────
# The page tells the server when a tab opens/closes (navigator.sendBeacon in
# app.js). When the LAST tab closes, wait IDLE_SHUTDOWN_SECONDS, then stop the
# server exactly like the إغلاق button does. A refresh re-opens a tab within
# that window, which cancels the shutdown. If the browser dies without sending
# the message (crash/force-kill), nothing happens and the button still works.
AUTO_SHUTDOWN_ON_TAB_CLOSE = True
IDLE_SHUTDOWN_SECONDS = 5
_open_tabs = set()
_tabs_lock = threading.Lock()
_idle_timer = None


def _tab_id_from_request():
    data = request.get_json(silent=True, force=True) or {}
    tid = data.get('id')
    return str(tid)[:64] if tid else None


def _idle_shutdown_fire():
    with _tabs_lock:
        if _open_tabs:          # a tab came back in time
            return
    _terminate_server()


@app.route('/api/tab/open', methods=['POST'])
def tab_open():
    global _idle_timer
    tid = _tab_id_from_request()
    with _tabs_lock:
        if tid:
            _open_tabs.add(tid)
        if _idle_timer is not None:
            _idle_timer.cancel()
            _idle_timer = None
    return ('', 204)


@app.route('/api/tab/close', methods=['POST'])
def tab_close():
    global _idle_timer
    tid = _tab_id_from_request()
    with _tabs_lock:
        _open_tabs.discard(tid)
        if AUTO_SHUTDOWN_ON_TAB_CLOSE and not _open_tabs:
            if _idle_timer is not None:
                _idle_timer.cancel()
            _idle_timer = threading.Timer(IDLE_SHUTDOWN_SECONDS, _idle_shutdown_fire)
            _idle_timer.daemon = True
            _idle_timer.start()
    return ('', 204)


@app.route('/api/shutdown', methods=['POST'])
def shutdown():
    """Gracefully terminate the server from the UI's 'إيقاف الخادم' button.

    On Windows, start_server.bat launches python.exe inside a *hidden*
    cmd.exe wrapper via PowerShell's Start-Process (cmd.exe is the parent,
    python.exe is its child) — the server has no visible window at all;
    logs/errors are read via the in-browser log panel (📋 السجل) instead.
    taskkill's /T flag only kills *descendants* of the PID you give it, so
    targeting our own PID (python.exe) can never reach upward to close its
    parent cmd.exe process — that hidden process would keep running as an
    orphan after Python exits.

    The fix: start_server.bat saves that wrapping cmd.exe process's own
    PID (returned directly by Start-Process -PassThru, since it's the
    process PowerShell itself launched) to server_pid.txt right after
    starting it. Reading that file and taskkill-ing *that* PID kills the
    wrapper, which takes its python.exe child down as a side effect.

    Falls back to a plain os._exit(0) on this process if the PID file is
    missing/unreadable (e.g. run directly with `python app.py`, bypassing
    start_server.bat entirely) or on non-Windows platforms, where the
    "separate wrapping cmd process" concept doesn't apply in the first
    place.

    Responds first, then exits shortly after on a background timer so the
    response actually reaches the browser before the process disappears
    (mirrors the Hub proxy's _die()/threading.Timer pattern)."""
    threading.Timer(0.5, _terminate_server).start()
    return jsonify({'status': 'shutting down'})


@app.route('/api/categories/tree')
def categories_tree():
    """
    Powers the Categories curtain (#cat-curtain). Returns books grouped by
    `books.category` (populated once via the parse_categories.py /
    write_categories.py migration, and going forward at TOC-import time),
    PLUS two extra author-based groups for Ibn Taymiyyah and Ibn
    al-Qayyim — a book can legitimately appear in both its subject
    category AND one of these author groups at once (e.g. a fiqh treatise
    by Ibn Taymiyyah appears under both "فقه" and "ابن تيمية"), so this
    is deliberately NOT a single-parent partition.

    Author matching uses a substring check verified against the real
    distinct author list (schema_and_authors_report.txt): 'بن تيمية'
    matches all 16 known Ibn Taymiyyah variants and zero other authors;
    'قيم الجوزية' matches all 6 known Ibn al-Qayyim variants and zero
    other authors. Not a fixed-string list, so a new, not-yet-seen
    variant of either name is still caught automatically as long as it
    contains that substring.
    """
    conn = db_connect()
    c = conn.cursor()
    c.execute("""
        SELECT id, title, folder, part_label, sort_num, author, category
        FROM books
        ORDER BY category, folder, sort_num, title
    """)
    rows = c.fetchall()
    conn.close()

    # One entry per book (folder), not per part -- parts are nested
    # beneath their book entry. `folder` IS the display title (you name
    # /books folders after the book title yourself) and is the join key
    # throughout this app -- used directly, no per-part title selection.
    books_by_folder = {}
    folder_order = []
    for book_id, title, folder, part_label, sort_num, author, category in rows:
        if folder not in books_by_folder:
            books_by_folder[folder] = {
                'folder': folder,
                'title': folder,
                'author': author,
                'category': category,
                'parts': [],
            }
            folder_order.append(folder)
        books_by_folder[folder]['parts'].append({
            'id': book_id,
            # Book-level label is `folder` (per your instruction). Each
            # PART's own label comes straight from its `title` column,
            # which is already correctly formatted per part at import
            # time (e.g. "... - جـ 1", "... - المقدمة", "... - التقديم")
            # -- confirmed against real rows, so no reconstruction is
            # needed or wanted here. Reconstructing from folder +
            # part_label (the previous approach) is what produced ugly,
            # zero-padded output like "- الجزء 001" instead of "- جـ 1".
            'title': title,
            'part_label': part_label, 'sort_num': sort_num,
        })

    categories = {}   # category label -> list of book dicts
    uncategorized = []
    ibn_taymiyyah = []
    ibn_qayyim = []

    for folder in folder_order:
        book = books_by_folder[folder]
        cat = book['category']
        if cat:
            categories.setdefault(cat, []).append(book)
        else:
            uncategorized.append(book)

        author = book['author'] or ''
        if 'بن تيمية' in author:
            ibn_taymiyyah.append(book)
        if 'قيم الجوزية' in author:
            ibn_qayyim.append(book)

    # The SQL query above orders rows by folder (i.e. raw codepoint order),
    # which is right for ordering PARTS within one book (still folder/
    # sort_num/title from the query, untouched here) but wrong for
    # ordering BOOKS within each of these groups -- same أل التعريف/
    # diacritic/variant issue _ar_sort_key exists to fix, so apply it here
    # too rather than leaving book order unsorted within a group.
    for cat in categories:
        categories[cat].sort(key=lambda b: _ar_sort_key(b['title']))
    uncategorized.sort(key=lambda b: _ar_sort_key(b['title']))
    ibn_taymiyyah.sort(key=lambda b: _ar_sort_key(b['title']))
    ibn_qayyim.sort(key=lambda b: _ar_sort_key(b['title']))

    # Subject-category groups, alphabetically -- then, per the design
    # (a visual divider line, then the two author groups beneath it),
    # the author groups are returned as a SEPARATE key so the frontend
    # can render the divider between the two sections without needing to
    # infer it from list order.
    subject_groups = [
        {'label': cat, 'books': categories[cat]}
        for cat in sorted(categories.keys(), key=_ar_sort_key)
    ]
    if uncategorized:
        subject_groups.append({'label': 'غير مصنف', 'books': uncategorized})

    author_groups = []
    if ibn_taymiyyah:
        author_groups.append({'label': 'ابن تيمية', 'books': ibn_taymiyyah})
    if ibn_qayyim:
        author_groups.append({'label': 'ابن القيم', 'books': ibn_qayyim})

    return jsonify({
        'subject_groups': subject_groups,
        'author_groups': author_groups,
    })


@app.route('/api/books')
def get_books():
    conn = db_connect()
    c = conn.cursor()
    # embedded_count/slide_count are plain cached columns (see migrate_db
    # and scan_library()/the embed job loop, which keep them up to date)
    # — previously this ran a full LEFT JOIN + GROUP BY across the whole
    # slides/embeddings tables (600k+ rows) on every single page load.
    c.execute("""SELECT id, title, filename, slide_count, shamela_id, path, folder, part_label, author, has_db, embedded_count
                 FROM books ORDER BY folder, sort_num, title""")
    rows = c.fetchall()
    conn.close()

    # One query for every linked (book_id, part_label) pair, rather than
    # a per-book pdf_links.db round-trip in the loop below -- same
    # avoid-N+1-queries discipline as has_db's own comment describes.
    pdf_conn = _pdf_links_connect()
    pdf_c = pdf_conn.cursor()
    pdf_c.execute("SELECT book_id, part_label FROM pdf_links")
    linked_pairs = set(pdf_c.fetchall())
    pdf_conn.close()

    result = []
    for r in rows:
        # has_db is precomputed by scan_library() (and, once, by the
        # migration backfill) and stored on the row — previously this
        # called find_shamela_db() live here: disk globbing plus a fresh
        # SQLite open/query/close, per book, on every single /api/books
        # request (i.e. every page load). That's what made the app slow
        # to open as the library grew — now it's a plain column read.
        has_db = bool(r[9])
        total, embedded = (r[3] or 0), (r[10] or 0)
        has_embeddings = (embedded > 0 and total > 0 and embedded >= total * 0.9)
        has_pdf_link = (r[0], r[7]) in linked_pairs
        result.append({
            'id': r[0], 'title': r[1], 'filename': r[2],
            'slide_count': r[3], 'shamela_id': r[4],
            'folder': r[6], 'has_db': has_db, 'part_label': r[7],
            'has_embeddings': has_embeddings,
            'embedded_slides': embedded, 'total_slides': total,
            'author': r[8], 'has_pdf_link': has_pdf_link,
        })
    return jsonify(result)


@app.route('/api/books/<int:book_id>/import_toc', methods=['POST'])
def import_toc(book_id):
    data = request.get_json() or {}
    raw_input = data.get('shamela_id') or ''
    if not raw_input.strip():
        return jsonify({
            'status': 'error',
            'message': 'يرجى إدخال رقم الكتاب على الشاملة أو رابط الكتاب (مثال: 2864 أو https://shamela.ws/book/2864).'
        }), 400
    if not acquire_library_write_lock('استيراد الفهرس من الشاملة'):
        return jsonify({'status': 'error', 'message': f"عملية أخرى قيد التنفيذ حالياً: {_library_write_state['label']}"}), 409
    try:
        result = import_toc_for_book(book_id, raw_input)
        if result.get('status') == 'error':
            return jsonify(result), 400
        return jsonify(result)
    finally:
        release_library_write_lock()


@app.route('/api/books/<int:book_id>/import_toc_local', methods=['POST'])
def import_toc_local(book_id):
    if not acquire_library_write_lock('استيراد الفهرس محليًّا'):
        return jsonify({'status': 'error', 'message': f"عملية أخرى قيد التنفيذ حالياً: {_library_write_state['label']}"}), 409
    try:
        result = import_toc_for_book_local(book_id)
        if result.get('status') == 'error':
            return jsonify(result), 400
        return jsonify(result)
    finally:
        release_library_write_lock()


@app.route('/api/import_toc_all/start', methods=['POST'])
def import_toc_all_start():
    data = request.get_json(silent=True) or {}
    force = bool(data.get('force'))
    with _toc_import_lock:
        if _toc_import_job['running']:
            return jsonify({'status': 'error', 'message': 'عملية استيراد الفهارس تعمل بالفعل.'}), 400
    # Acquired here (before the thread starts) and released at the very
    # end of _run_toc_import_all itself — NOT when this request returns,
    # since the request returns almost immediately while the real work
    # continues in the background thread for a long time afterward.
    if not acquire_library_write_lock('📑 استيراد الفهارس'):
        return jsonify({'status': 'error', 'message': f"عملية أخرى قيد التنفيذ حالياً: {_library_write_state['label']}"}), 409
    try:
        thread = threading.Thread(target=_run_toc_import_all, args=(force,), daemon=True)
        thread.start()
    except Exception:
        # Thread never actually started running, so _run_toc_import_all's
        # own finally/release never fires either — release it here instead
        # or the lock would stay stuck acquired forever.
        release_library_write_lock()
        raise
    return jsonify({'status': 'ok'})


@app.route('/api/import_toc_all/status')
def import_toc_all_status():
    with _toc_import_lock:
        # Shallow copy so the JSON encoder isn't reading the live dict
        # while the background thread might still be mutating it.
        snapshot = dict(_toc_import_job)
        snapshot['imported'] = list(_toc_import_job['imported'])
        snapshot['skipped'] = list(_toc_import_job['skipped'])
        snapshot['failed'] = list(_toc_import_job['failed'])
    return jsonify(snapshot)


@app.route('/api/import_toc_all/stop', methods=['POST'])
def import_toc_all_stop():
    with _toc_import_lock:
        if not _toc_import_job['running']:
            return jsonify({'status': 'error', 'message': 'لا توجد عملية جارية لإيقافها.'}), 400
        _toc_import_job['stop_requested'] = True
    return jsonify({'status': 'ok'})


@app.route('/api/import_toc_all/dismiss_failed', methods=['POST'])
def import_toc_all_dismiss_failed():
    """Marks one book (book_id) or several (book_ids) as "don't show again"
    in future bulk-TOC-import failure reports. The book is still retried on
    every run — this only silences it from the report once it fails again,
    in case whatever was wrong with it gets fixed later."""
    data = request.get_json(silent=True) or {}
    ids = set()
    if data.get('book_id') is not None:
        ids.add(int(data['book_id']))
    for bid in (data.get('book_ids') or []):
        ids.add(int(bid))
    if not ids:
        return jsonify({'status': 'error', 'message': 'لم يُحدَّد أي كتاب.'}), 400

    dismiss_toc_failures(ids)

    # Also reflect it in the just-finished run's in-memory snapshot, so the
    # report the user is looking at updates immediately without needing a
    # fresh run to pick up the dismissal.
    with _toc_import_lock:
        for f in _toc_import_job['failed']:
            if f['id'] in ids:
                f['dismissed'] = True

    return jsonify({'status': 'ok'})


@app.route('/api/import_toc_all/dismissed_reset', methods=['POST'])
def import_toc_all_dismissed_reset():
    """Clears the entire dismissed-failures set (per-book undo, all at once)."""
    reset_dismissed_toc_failures()
    with _toc_import_lock:
        for f in _toc_import_job['failed']:
            f['dismissed'] = False
    return jsonify({'status': 'ok'})


@app.route('/api/import_toc_all/dismissed_count')
def import_toc_all_dismissed_count():
    return jsonify({'count': len(get_dismissed_toc_failures())})


@app.route('/api/inline_reextract/start', methods=['POST'])
def inline_reextract_start():
    """Body: {"dry_run": true|false (default TRUE), "force": true|false}.
    dry_run only reports what would change and writes nothing. force rewrites
    the inline rows of every book, not just the ones that differ."""
    data = request.get_json(silent=True) or {}
    dry_run = bool(data.get('dry_run', True))
    force = bool(data.get('force'))
    with _inline_reextract_lock:
        if _inline_reextract_job['running']:
            return jsonify({'status': 'error', 'message': 'عملية استخلاص العناوين المضمّنة تعمل بالفعل.'}), 400
    if not acquire_library_write_lock('إعادة استخلاص العناوين المضمّنة'):
        return jsonify({'status': 'error', 'message': f"عملية أخرى قيد التنفيذ حالياً: {_library_write_state['label']}"}), 409
    try:
        with _inline_reextract_lock:
            _inline_reextract_job.clear()
            _inline_reextract_job.update(_inline_reextract_fresh_state())
            _inline_reextract_job['running'] = True
            _inline_reextract_job['dry_run'] = dry_run
            _inline_reextract_job['force'] = force
        threading.Thread(target=_run_inline_reextract, args=(dry_run, force), daemon=True).start()
    except Exception:
        with _inline_reextract_lock:
            _inline_reextract_job['running'] = False
        release_library_write_lock()
        raise
    return jsonify({'status': 'ok', 'dry_run': dry_run, 'force': force})


@app.route('/api/inline_reextract/status')
def inline_reextract_status():
    with _inline_reextract_lock:
        snapshot = dict(_inline_reextract_job)
        for k in ('changed_books', 'unanchored_books', 'failed'):
            snapshot[k] = list(_inline_reextract_job[k])
    return jsonify(snapshot)


@app.route('/api/inline_reextract/stop', methods=['POST'])
def inline_reextract_stop():
    with _inline_reextract_lock:
        if not _inline_reextract_job['running']:
            return jsonify({'status': 'error', 'message': 'لا توجد عملية جارية لإيقافها.'}), 400
        _inline_reextract_job['stop_requested'] = True
    return jsonify({'status': 'ok'})


@app.route('/api/books/<int:book_id>/link_db', methods=['POST'])
def link_db(book_id):
    if 'db_file' not in request.files:
        return jsonify({'status': 'error', 'message': 'لم يتم رفع أي ملف'}), 400

    file = request.files['db_file']
    book_folder = get_book_folder(book_id)
    if not book_folder:
        return jsonify({'status': 'error', 'message': 'تعذر تحديد مجلد الكتاب'}), 400

    # Ensure the folder exists (handles Arabic folder names on Windows
    # where the path may not yet be created on the filesystem).
    book_folder.mkdir(parents=True, exist_ok=True)
    target = book_folder / "metadata.db"
    file.save(target)

    is_valid, error = validate_shamela_db(target)
    if not is_valid:
        target.unlink()
        return jsonify({'status': 'error', 'message': error}), 400

    return jsonify({'status': 'ok', 'path': str(target)})


@app.route('/api/books/<int:book_id>/link_toc', methods=['POST'])
def link_toc(book_id):
    """Accept a manually uploaded Shamela book-page HTML file and save it
    to toc/{folder}.html, then immediately run the local-TOC import on it.
    Bypasses the automatic name-matching requirement entirely — the user
    just picks the file from disk and the route handles naming."""
    if 'toc_file' not in request.files:
        return jsonify({'status': 'error', 'message': 'لم يتم رفع أي ملف'}), 400

    if not acquire_library_write_lock('📎 ربط ملف الفهرس'):
        return jsonify({'status': 'error', 'message': f"عملية أخرى قيد التنفيذ حالياً: {_library_write_state['label']}"}), 409

    try:
        file = request.files['toc_file']

        conn = db_connect()
        c = conn.cursor()
        c.execute("SELECT folder FROM books WHERE id=?", (book_id,))
        row = c.fetchone()
        conn.close()
        if not row or not row[0]:
            return jsonify({'status': 'error', 'message': 'تعذر تحديد مجلد الكتاب'}), 400

        book_folder_name = row[0]
        TOC_DIR.mkdir(parents=True, exist_ok=True)
        target = TOC_DIR / f"{book_folder_name}.html"
        file.save(str(target))

        # Now run the import using the file we just saved.
        result = import_toc_for_book_local(book_id)
        if result.get('status') == 'error':
            return jsonify(result), 400
        return jsonify(result)
    finally:
        release_library_write_lock()


_PICK_PDF_LOCK = threading.Lock()

@app.route('/api/pick_pdf', methods=['POST'])
def pick_pdf():
    """Opens a native OS 'Open File' dialog on THIS machine (the server
    process runs locally alongside the browser, so this is legitimate --
    it is never exposed as a remote-controllable file browser). Replaces
    the earlier typed-path-only flow: the user picks the file directly
    instead of copy-pasting an absolute path by hand.

    Guarded by a lock (not just for thread-safety -- Tkinter itself isn't
    reentrant) so a double-click or a second request while a dialog is
    already open can't spawn two Tk root windows/dialogs at once, which
    is a genuinely confusing, glitchy state with Tkinter's global
    interpreter-wide window registry.
    """
    if not _PICK_PDF_LOCK.acquire(blocking=False):
        return jsonify({'status': 'error', 'message': 'نافذة اختيار ملف أخرى مفتوحة بالفعل'}), 409
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        # Keep the native dialog above the browser window -- without this
        # it can open behind it on some window managers, looking exactly
        # like "nothing happened".
        root.attributes('-topmost', True)
        path = filedialog.askopenfilename(
            title='اختر ملف PDF الخاص بالنسخة المصورة',
            filetypes=[('PDF files', '*.pdf')]
        )
        root.destroy()
        if not path:
            return jsonify({'status': 'cancelled'})
        return jsonify({'status': 'ok', 'path': path})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500
    finally:
        _PICK_PDF_LOCK.release()


@app.route('/api/books/<int:book_id>/pdf_link')
def get_pdf_link_route(book_id):
    """Returns this book's linked "الملف المصور" PDF path, if any, keyed
    by its own part_label (a single-volume book has part_label=NULL, a
    multi-part book has one row per part in `books` -- see books.part_label
    -- so this always resolves to exactly one path/None per book_id)."""
    conn = db_connect()
    c = conn.cursor()
    c.execute("SELECT part_label FROM books WHERE id=?", (book_id,))
    row = c.fetchone()
    conn.close()
    if not row:
        return jsonify({'status': 'error', 'message': 'الكتاب غير موجود'}), 404

    part_label = row[0]
    pdf_path = get_pdf_link(book_id, part_label)
    return jsonify({
        'status': 'ok',
        'part_label': part_label,
        'pdf_path': pdf_path,
        'linked': pdf_path is not None,
    })


def _delinearize_pdf_in_place(path_obj):
    """Rewrites `path_obj` via pikepdf (bundled qpdf, no external binary/
    PATH dependency -- switched from shelling out to a system `qpdf` CLI
    after that proved unavailable/unreliable on Windows 7) so any existing
    linearization ("fast web view") is stripped before the file is ever
    served over our PDFDataRangeTransport.

    Root cause this works around: a linearized PDF's dual-xref structure
    (a small "fast first page" xref chained via /Prev to the original
    full xref near EOF) is designed around native browser HTTP Range
    requests. Resolved instead through our custom range transport, object
    resolution can throw a non-MissingDataException error inside PDF.js's
    ObjectLoader.#walk(), which unconditionally falls back to
    requestAllChunks() -- an eager full-file fetch that ignores
    disableAutoFetch/disableStream entirely. De-linearized files never
    enter that dual-xref path, so they never hit it: confirmed empirically
    (76 range requests / 100% of bytes fetched -> 3 requests / 2.8%,
    same file, before vs after this rewrite).

    Runs at link time, on every file, not just ones already known to be
    linearized -- the rewrite is a cheap no-op-equivalent for files that
    aren't linearized to begin with, and this is simpler and more robust
    than first detecting linearization just to decide whether to run it.
    Saves into a temp file and only replaces the original on success, so
    a corrupt/unreadable source PDF is left untouched rather than
    destroyed by a failed rewrite.

    Never raises -- failures (corrupt PDF, permission error, etc.) are
    logged and swallowed, since the file is still perfectly usable linked
    as-is; this is a performance fix, not a correctness gate on linking.
    Returns True when the file was rewritten, False when the rewrite failed (callers may ignore it)."""
    tmp_path = path_obj.with_suffix(path_obj.suffix + '.delinearize_tmp')
    try:
        with pikepdf.open(str(path_obj)) as pdf:
            # linearize=False (the default) is what actually strips any
            # existing linearization on save -- pikepdf/qpdf always
            # rewrites the xref/object structure fresh on save, and only
            # re-linearizes if explicitly asked to.
            pdf.save(str(tmp_path))
        tmp_path.replace(path_obj)
        return True
    except Exception as e:
        print(f"pikepdf de-linearize error for {path_obj}: {e}")
        tmp_path.unlink(missing_ok=True)
        return False


@app.route('/api/books/<int:book_id>/pdf_link', methods=['POST'])
def set_pdf_link_route(book_id):
    """Saves a manually-typed absolute path to this book's linked PDF.
    Unlike link_db/link_toc, this is NOT a file upload -- the PDF already
    exists on disk (potentially large, already organized by the user
    elsewhere) and is only referenced, never copied.

    Runs the file through _delinearize_pdf_in_place() before recording
    the link -- see that function for why."""
    data = request.get_json(silent=True) or {}
    pdf_path = (data.get('pdf_path') or '').strip()
    if not pdf_path:
        return jsonify({'status': 'error', 'message': 'لم يتم إدخال مسار الملف'}), 400

    path_obj = Path(pdf_path)
    if not path_obj.is_absolute():
        return jsonify({'status': 'error', 'message': 'يجب إدخال مسار مطلق للملف'}), 400
    if not path_obj.exists():
        return jsonify({'status': 'error', 'message': 'الملف غير موجود في هذا المسار'}), 400
    if path_obj.suffix.lower() != '.pdf':
        return jsonify({'status': 'error', 'message': 'الملف المحدد ليس PDF'}), 400

    _delinearize_pdf_in_place(path_obj)

    conn = db_connect()
    c = conn.cursor()
    c.execute("SELECT part_label FROM books WHERE id=?", (book_id,))
    row = c.fetchone()
    conn.close()
    if not row:
        return jsonify({'status': 'error', 'message': 'الكتاب غير موجود'}), 404

    part_label = row[0]
    set_pdf_link(book_id, part_label, str(path_obj))
    return jsonify({'status': 'ok', 'part_label': part_label, 'pdf_path': str(path_obj)})


@app.route('/api/books/<int:book_id>/pdf_page/<int:slide_number>')
def get_pdf_page_for_slide(book_id, slide_number):
    """Extracts the printed page number from a slide's own HTML (the same
    <span class="PageNumber">(ص: N)</span> marker import_toc_for_book
    already relies on -- see LOCAL_PAGENUMBER_SPAN_RE), which per the
    confirmed physical<->printed page correspondence for these PDFs IS
    the PDF's physical page number to jump to -- no per-book offset.
    Returns page=None (not an error) when this specific slide's HTML has
    no matching marker -- a real, expected gap (see LOCAL_PAGENUMBER_SPAN_RE
    usage in import_toc_for_book), left for the frontend to decide how to
    handle (e.g. leave the PDF pane on its last valid page)."""
    conn = db_connect()
    c = conn.cursor()
    c.execute(
        "SELECT html_content FROM slides WHERE book_id=? AND slide_number=?",
        (book_id, slide_number)
    )
    row = c.fetchone()
    conn.close()
    if not row:
        return jsonify({'status': 'error', 'message': 'الصفحة غير موجودة'}), 404

    m = LOCAL_PAGENUMBER_SPAN_RE.search(row[0][:800])
    page = int(m.group(1)) if m else None
    return jsonify({'status': 'ok', 'slide_number': slide_number, 'page': page})


def _resolve_linked_pdf_path(book_id):
    """Shared lookup used by both pdf_meta and pdf_range below: resolves
    book_id -> its linked PDF's absolute Path, or returns (None, error_json,
    status_code) if unlinked/missing. Factored out so both endpoints apply
    the exact same validation rather than drifting apart over time."""
    conn = db_connect()
    c = conn.cursor()
    c.execute("SELECT part_label FROM books WHERE id=?", (book_id,))
    row = c.fetchone()
    conn.close()
    if not row:
        return None, jsonify({'status': 'error', 'message': 'الكتاب غير موجود'}), 404

    pdf_path = get_pdf_link(book_id, row[0])
    if not pdf_path:
        return None, jsonify({'status': 'error', 'message': 'لا يوجد ملف مصور مرتبط بهذا الكتاب'}), 404

    path_obj = Path(pdf_path)
    if not path_obj.exists():
        return None, jsonify({'status': 'error', 'message': 'الملف المرتبط لم يعد موجوداً في مساره المحفوظ'}), 404

    return path_obj, None, None


@app.route('/api/books/<int:book_id>/pdf_meta')
def get_pdf_meta(book_id):
    """Returns just the linked PDF's total byte size, so the frontend can
    construct a PDFDataRangeTransport (see pdf-viewer.js) before any
    actual page content is requested. Costs a cheap stat(), not a read."""
    path_obj, err_resp, err_code = _resolve_linked_pdf_path(book_id)
    if err_resp:
        return err_resp, err_code
    return jsonify({'status': 'ok', 'size': path_obj.stat().st_size})


@app.route('/api/books/<int:book_id>/pdf_range')
def get_pdf_range(book_id):
    """Returns one small byte-range of this book's linked PDF, base64-
    encoded inside an ordinary JSON response -- the actual fix for the
    IDM interception (see project history: header/content-type tricks on
    a full-file response weren't enough, since the download-manager
    extension appears to sniff response BYTES for the "%PDF-" file
    signature rather than trusting declared headers).

    This endpoint is deliberately called many times for small ranges
    (driven by PDF.js's own PDFDataRangeTransport -- see pdf-viewer.js)
    rather than once for the whole file:
      - No single response ever contains anywhere near a full PDF's worth
        of recognizable structure, so there's nothing shaped like a
        downloadable file at any point on the wire.
      - Memory stays flat regardless of the PDF's total size -- server
        and browser only ever hold one small chunk at a time, not the
        whole document -- unlike the earlier whole-file-in-memory
        approach.
      - Only the byte ranges PDF.js actually needs for the pages
        currently being viewed are ever read from disk or sent at all.

    Query params: start (int, required), length (int, required).
    """
    path_obj, err_resp, err_code = _resolve_linked_pdf_path(book_id)
    if err_resp:
        return err_resp, err_code

    try:
        start = int(request.args.get('start', ''))
        length = int(request.args.get('length', ''))
    except ValueError:
        return jsonify({'status': 'error', 'message': 'start/length غير صالحين'}), 400
    if start < 0 or length <= 0:
        return jsonify({'status': 'error', 'message': 'start/length غير صالحين'}), 400

    import base64
    with open(path_obj, 'rb') as f:
        f.seek(start)
        chunk = f.read(length)

    resp = jsonify({'status': 'ok', 'start': start, 'data': base64.b64encode(chunk).decode('ascii')})
    resp.headers['Cache-Control'] = 'no-store'
    return resp


@app.route('/api/books/<int:book_id>/structure')
def get_structure(book_id):
    conn = db_connect()
    c = conn.cursor()
    c.execute("""SELECT h.id, h.slide_id, h.level, h.text, h.anchor_id, sl.slide_number
                 FROM headings h JOIN slides sl ON h.slide_id = sl.id
                 WHERE h.book_id = ? ORDER BY sl.slide_number, h.id""", (book_id,))
    rows = c.fetchall()
    conn.close()
    return jsonify([{'id': r[0], 'slide_id': r[1], 'level': r[2], 'text': r[3],
                      'anchor': r[4], 'slide_number': r[5]} for r in rows])


@app.route('/api/books/<int:book_id>/slide/<int:slide_number>')
def get_single_slide(book_id, slide_number):
    """Lightweight single-page fetch for the citation-link source overlays
    (see openSourceOverlayBesidePane()/openSourceOverlayBesideModal() in
    app.js) -- deliberately NOT reusing /api/books/<id>/content, which
    returns the whole book's slide array; fetching that just to show one
    page would be wasteful for a large book and the overlay only ever
    needs one page at a time."""
    conn = db_connect()
    c = conn.cursor()
    c.execute(
        "SELECT s.html_content, b.title FROM slides s JOIN books b ON b.id = s.book_id "
        "WHERE s.book_id = ? AND s.slide_number = ?",
        (book_id, slide_number)
    )
    row = c.fetchone()
    conn.close()
    if not row:
        return jsonify({'error': 'الصفحة غير موجودة'}), 404
    return jsonify({'html': row[0], 'book_title': row[1], 'slide_number': slide_number, 'book_id': book_id})


@app.route('/api/books/<int:book_id>/slides_range')
def get_slides_range(book_id):
    """Batch counterpart to get_single_slide() for the citation-link source
    overlays (see initSourceOverlayScroller()/loadMoreSlides() in app.js).

    Those call sites originally fired several parallel requests to the
    single-slide endpoint (5 up front, 3 per lazy-load batch) rather than
    add a new endpoint, on the reasoning that a handful of small fetches is
    cheap enough not to bother. In practice each of those parallel requests
    still pays its own sqlite3.connect() (db_connect() opens a fresh
    connection per call, with a 30s busy-timeout -- see its docstring) and
    its own full request/response round trip, and that per-request
    overhead, multiplied by 5 simultaneous connections to the same file, is
    what actually dominates -- not the indexed (book_id, slide_number)
    lookup itself. This endpoint does the same lookup for the whole
    ?start=..&end=.. span in one connection and one query.

    start/end are inclusive and may fall outside the book's real slide
    range (e.g. target - 2 near the very first slide) -- rows simply won't
    exist for those and are silently omitted, exactly like a 404 from
    get_single_slide() for the same slide_number today."""
    start = request.args.get('start', type=int)
    end = request.args.get('end', type=int)
    if start is None or end is None or end < start:
        return jsonify({'error': 'نطاق غير صالح'}), 400

    conn = db_connect()
    c = conn.cursor()
    c.execute(
        "SELECT s.slide_number, s.html_content, b.title FROM slides s "
        "JOIN books b ON b.id = s.book_id "
        "WHERE s.book_id = ? AND s.slide_number BETWEEN ? AND ? "
        "ORDER BY s.slide_number",
        (book_id, start, end)
    )
    rows = c.fetchall()
    conn.close()

    return jsonify({
        'book_id': book_id,
        'slides': [
            {'slide_number': r[0], 'html': r[1], 'book_title': r[2]}
            for r in rows
        ]
    })


# ─────────────────────────────────────────────────────────────────────────
# RELATED PAGES (A4): GET /api/books/<book_id>/slide/<slide_number>/related
#   ?limit=1-30   &other_books=1 (default: skip source book) | 0 (same book,
#   minus the page and RELATED_SAME_BOOK_SKIP neighbours each side)
# Switched by related_pages_enabled in config.ini. No Gemini request: it reads
# the page's STORED fingerprint and reuses the semantic-search lookup.
# ─────────────────────────────────────────────────────────────────────────
@app.route('/api/books/<int:book_id>/slide/<int:slide_number>/related')
def get_related_slides(book_id, slide_number):
    if not RELATED_PAGES_ENABLED:
        return jsonify({'error': 'disabled'}), 404
    limit = max(1, min(request.args.get('limit', default=10, type=int) or 10, 30))
    other_books = request.args.get('other_books', '1') != '0'

    conn = get_vec_conn()
    try:
        c = conn.cursor()
        c.execute(
            "SELECT sl.id, b.title FROM slides sl JOIN books b ON b.id = sl.book_id "
            "WHERE sl.book_id = ? AND sl.slide_number = ?", (book_id, slide_number))
        src = c.fetchone()
        if not src:
            return jsonify({'error': 'الصفحة غير موجودة'}), 404
        src_slide_id, src_title = src
        source = {'book_id': book_id, 'book_title': src_title, 'slide_number': slide_number}

        # The page's own stored fingerprint (float vector).
        try:
            c.execute("SELECT embedding FROM vec_embeddings WHERE rowid = ?", (src_slide_id,))
            row = c.fetchone()
        except sqlite3.OperationalError:
            row = None
        if not row or row[0] is None:
            return jsonify({'results': [], 'indexed': False, 'source': source})
        blob = row[0]

        # Oversample: skipping the source book / neighbours and capping per
        # book discards many of the nearest hits.
        k = min(max(limit * 8, 60), 300)
        try:
            if BINARY_PREFILTER_ENABLED:
                try:
                    ranked = _vec_knn_binary(c, blob, k, None)
                except sqlite3.OperationalError:
                    ranked = _vec_knn_exact(c, blob, k, None)
            else:
                ranked = _vec_knn_exact(c, blob, k, None)
        except sqlite3.OperationalError as e:
            return jsonify({'error': 'تعذر البحث: ' + str(e)}), 500

        ids = [sid for sid, _d in ranked if sid != src_slide_id]
        if not ids:
            return jsonify({'results': [], 'indexed': True, 'source': source})

        meta, dist = {}, {}
        for i in range(0, len(ids), 500):          # stay under SQLite's variable limit
            chunk = ids[i:i + 500]
            ph = ','.join('?' * len(chunk))
            # Always score with cosine distance, whichever lookup path ran
            # (the exact path returns the table's own metric, which may differ).
            c.execute(
                f"SELECT rowid, vec_distance_cosine(embedding, ?) FROM vec_embeddings "
                f"WHERE rowid IN ({ph})", [blob] + chunk)
            dist.update({r[0]: r[1] for r in c.fetchall()})
            c.execute(f"""
                SELECT sl.id, sl.book_id, b.title, b.part_label, b.author,
                       sl.slide_number, sl.plain_text
                FROM slides sl JOIN books b ON b.id = sl.book_id
                WHERE sl.id IN ({ph})""", chunk)
            for r in c.fetchall():
                meta[r[0]] = r

        results, per_book = [], {}
        for sid in ids:                              # nearest first
            r = meta.get(sid)
            if not r or sid not in dist:
                continue
            _sid, bid, btitle, part, author, snum, ptext = r
            if bid == book_id:
                if other_books:
                    continue
                if abs(snum - slide_number) <= RELATED_SAME_BOOK_SKIP:
                    continue
            score = round(1.0 - float(dist[sid]), 4)             # 1 = identical meaning
            if score < RELATED_MIN_SCORE:                        # below the configured minimum: drop it
                continue
            if per_book.get(bid, 0) >= RELATED_PER_BOOK_CAP:
                continue
            per_book[bid] = per_book.get(bid, 0) + 1
            results.append({
                'book_id': bid, 'book_title': btitle, 'part_label': part or '',
                'author': author or '', 'slide_id': sid, 'slide_number': snum,
                'score': score,
                'snippet_html': make_highlighted_snippet(ptext or '', None),
            })
            if len(results) >= limit:
                break
        return jsonify({'results': results, 'indexed': True, 'source': source})
    finally:
        conn.close()


@app.route('/api/books/<int:book_id>/content')
def get_content(book_id):
    conn = db_connect()
    c = conn.cursor()
    # `id` included (Step 5, crossref_remaining_plan.md) so the frontend
    # can call /api/crosswalk/for_slide/<id> — crosswalk.db's source_id
    # for library_slide rows is slides.id (the real primary key), which is
    # NOT the same value as slide_number (a per-book position that repeats
    # across different books, and was previously the only identifier this
    # route exposed to the frontend as 'number').
    c.execute("SELECT id, slide_number, html_content FROM slides WHERE book_id = ? ORDER BY slide_number", (book_id,))
    rows = c.fetchall()
    conn.close()
    return jsonify([{'id': r[0], 'number': r[1], 'html': r[2]} for r in rows])


# ═══════════════════════════════════════════════════════════════
#  OPTIONAL SEMANTIC MODE FOR LIBRARY SEARCH
#
#  Reuses the same pieces as Ask (embed_query + the vec_embeddings table),
#  but as a stand-alone, meaning-only page search -- it is never mixed into
#  the keyword results. Active only when the request carries
#  "semantic": true (content mode), which the frontend sends only when the
#  sidebar's semantic checkbox is ticked AND the user pressed Enter / the
#  magnifier icon (each run costs one embedding API call).
#
#  Unlike Ask, this path has no brute-force cosine fallback: that scans
#  every vector in Python, which is acceptable for one question but far too
#  slow for a search box. Without sqlite-vec (or without vec_embeddings) it
#  reports itself unavailable instead.
# ═══════════════════════════════════════════════════════════════

def semantic_search_available():
    """(available, reason) -- reason is None when available."""
    if not SEARCH_SEMANTIC_ENABLED:
        return False, 'disabled_in_config'
    if not VEC_AVAILABLE:
        return False, 'sqlite_vec_missing'
    if EMBEDDING_PROVIDER is None:
        return False, 'no_embedding_provider'
    return True, None


def semantic_slide_ids(query, k, book_ids=None, q_vec=None):
    """Nearest pages to `query` by meaning. Returns (ranked, reason):
    ranked is [(slide_id, distance), ...] nearest-first, or None on any
    failure (reason says why). q_vec: an already-computed query embedding
    (federated search shares one across both databases); None = embed here."""
    ok, reason = semantic_search_available()
    if not ok:
        return None, reason
    try:
        if q_vec is None:
            q_vec = embed_query(query)
    except Exception as e:
        print(f"[WARN] semantic search: embed_query raised: {e}")
        return None, 'embedding_failed'
    if not q_vec:
        return None, 'embedding_failed'

    conn = None
    try:
        conn = get_vec_conn()
        c = conn.cursor()
        return vec_knn(c, q_vec, k, book_ids)[:k], None
    except sqlite3.OperationalError as e:
        print(f"[WARN] semantic search: vec_embeddings query failed: {e}")
        return None, 'vec_table_unavailable'
    finally:
        if conn is not None:
            conn.close()


def semantic_search_response(query, scope, book_id, book_ids):
    """Builds the /api/search JSON response for a semantic search. Same
    result-item shape as keyword results (so the frontend renders them with
    the same code), ranked by closeness in meaning. No query words are
    returned (match_words is empty): a page can be relevant without
    containing them, so no result snippet or destination page is
    highlighted in this mode."""
    info = {'requested': True, 'used': False, 'reason': None}

    scope_book_ids = None
    if scope == 'current':
        try:
            if book_ids:
                scope_book_ids = [int(b) for b in book_ids]
            elif book_id:
                scope_book_ids = [int(book_id)]
        except (TypeError, ValueError):
            info['reason'] = 'bad_scope'
            return jsonify({'results': [], 'match_words': [], 'exact': False, 'semantic': info})

    ranked, reason = semantic_slide_ids(query, SEARCH_SEMANTIC_K, scope_book_ids)
    if ranked is None:
        info['reason'] = reason
        return jsonify({'results': [], 'match_words': [], 'exact': False, 'semantic': info})
    info['used'] = True

    results = []
    if ranked:
        slide_ids = [sid for sid, _d in ranked]
        conn = db_connect()
        try:
            c = conn.cursor()
            ph = ','.join('?' * len(slide_ids))
            c.execute(f"""
                SELECT sl.id, sl.book_id, b.title, sl.slide_number, sl.plain_text
                FROM slides sl JOIN books b ON sl.book_id = b.id
                WHERE sl.id IN ({ph})
            """, slide_ids)
            by_id = {row[0]: row for row in c.fetchall()}
        finally:
            conn.close()
        for sid in slide_ids:  # keep nearest-first order
            row = by_id.get(sid)
            if not row:
                continue
            _sid, bid, btitle, snum, ptext = row
            results.append({
                'type': 'slide',
                'book_id': bid, 'book_title': btitle,
                'slide_id': sid, 'slide_number': snum,
                'heading': None,
                'is_heading_match': False,
                'snippet_html': make_highlighted_snippet(ptext or '', None),
            })
    return jsonify({'results': results, 'match_words': [], 'exact': False, 'semantic': info})


@app.route('/api/search/semantic_status')
def search_semantic_status():
    """Lets the frontend grey out the semantic checkbox when unavailable."""
    ok, reason = semantic_search_available()
    return jsonify({'available': ok, 'reason': reason})


# ═══════════════════════════════════════════════════════════════
#  FEDERATED SEARCH (page-text mode): library.db + the scanned-PDF OCR
#  database (ocr_search_bp.py). One request, two databases, one merged list.
#  Scanned documents carry ids in the reserved range (ocr.to_ocr_id), so
#  scope lists can mix both kinds. Each result gets a 'source'
#  ('library' | 'ocr'); an OCR hit carries pdf_page and printed_page as
#  two separate fields (never mixed). A failure on one side never hides the
#  other side's results: it is reported under 'sides'.
#  Nothing here runs unless the OCR database exists AND the scope includes it.
# ═══════════════════════════════════════════════════════════════

def _ocr_module():
    """The already-imported ocr_search_bp module (not the Blueprint object that shares its name), or None."""
    mod = sys.modules.get('ocr_search_bp')
    return mod if mod is not None and hasattr(mod, 'run_search') else None


def _ocr_search_plan(scope, book_id, book_ids):
    """None -> the OCR database is not part of this request (the original library-only code runs untouched).
    Otherwise {'use_lib', 'lib_ids', 'ocr_ids' (OCR-database ids)}."""
    ocr = _ocr_module()
    if ocr is None:
        return None
    try:
        if not os.path.isfile(ocr.cfg()['db_path']) or ocr.id_range_problem():
            return None                 # no OCR database, or its id range overlaps the library's (bridge disabled)
        ids = []
        if scope == 'current':
            raw = book_ids if book_ids else ([book_id] if book_id else [])
            ids = [int(b) for b in raw]
        lib_ids, ocr_ids = [], []
        for b in ids:
            db_id = ocr.from_ocr_id(b)
            if db_id is None:
                lib_ids.append(b)
            else:
                ocr_ids.append(db_id)
    except (TypeError, ValueError):
        return None
    except Exception as e:
        print(f"[WARN] federated search disabled for this request: {e}")
        return None
    if ids:
        if not ocr_ids:
            return None
        return {'use_lib': bool(lib_ids), 'lib_ids': lib_ids, 'ocr_ids': ocr_ids}
    return {'use_lib': True, 'lib_ids': [], 'ocr_ids': []}


def _norm_model_name(m):
    m = (m or '').strip().lower()
    return m[7:] if m.startswith('models/') else m


def _main_embedding_dim():
    """Dimension of library.db's vectors (vec_embeddings DDL, else the first stored vector). None if unknown."""
    conn = None
    try:
        conn = db_connect()
        r = conn.execute("SELECT sql FROM sqlite_master WHERE name='vec_embeddings'").fetchone()
        m = re.search(r'float\[(\d+)\]', (r[0] if r else '') or '', re.I)
        if m:
            return int(m.group(1))
        r = conn.execute("SELECT vector FROM embeddings LIMIT 1").fetchone()
        if r and r[0]:
            return len(json.loads(r[0]))
    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()
    return None


def _same_embedding_space(model_a, dim_a, model_b, dim_b):
    """True only when both model and dimension are known and equal: then ONE query embedding serves both
    databases. Anything unknown counts as different (two calls)."""
    return bool(_norm_model_name(model_a) and _norm_model_name(model_a) == _norm_model_name(model_b)
                and dim_a and dim_b and int(dim_a) == int(dim_b))


def _merge_by_rank(*lists):
    """Interleave ranked lists by per-list rank (reciprocal-rank fusion, k=60). BM25 scores and vector
    distances of two separate databases are not comparable, ranks are."""
    scored = []
    for li, lst in enumerate(lists):
        for rank, item in enumerate(lst, 1):
            scored.append((-1.0 / (60 + rank), li, rank, item))
    scored.sort(key=lambda t: (t[0], t[1], t[2]))
    return [t[3] for t in scored]


def _ocr_hit_to_result(it, ocr):
    """OCR blueprint item -> /api/search result. book_id is the reserved (front-end) id."""
    return {
        'type': 'ocr_page', 'source': 'ocr',
        'book_id': ocr.to_ocr_id(it['book_id']), 'db_book_id': it['book_id'],
        'book_title': it['book_title'], 'author': it.get('author'), 'volume': it.get('volume'),
        'pdf_page': it['pdf_page'], 'printed_page': it.get('printed_page'),
        'path': it.get('path') or [], 'heading': it.get('heading'), 'is_heading_match': False,
        'snippet_html': it.get('snippet_html') or '', 'pdf_missing': bool(it.get('pdf_missing')),
        'match': it.get('match'),
    }


def _slide_items_from_ranked(ranked):
    """Semantic hits [(slide_id, distance), ...] -> library result dicts, nearest first."""
    slide_ids = [sid for sid, _d in ranked]
    if not slide_ids:
        return []
    conn = db_connect()
    try:
        c = conn.cursor()
        ph = ','.join('?' * len(slide_ids))
        c.execute(f"""
            SELECT sl.id, sl.book_id, b.title, sl.slide_number, sl.plain_text
            FROM slides sl JOIN books b ON sl.book_id = b.id
            WHERE sl.id IN ({ph})
        """, slide_ids)
        by_id = {row[0]: row for row in c.fetchall()}
    finally:
        conn.close()
    out = []
    for sid in slide_ids:
        row = by_id.get(sid)
        if not row:
            continue
        _sid, bid, btitle, snum, ptext = row
        out.append({'type': 'slide', 'book_id': bid, 'book_title': btitle, 'slide_id': sid,
                    'slide_number': snum, 'heading': None, 'is_heading_match': False,
                    'snippet_html': make_highlighted_snippet(ptext or '', None)})
    return out


def _ocr_side_keyword(raw_query, plan):
    """-> (results, side_info). Never raises."""
    ocr = _ocr_module()
    limit = SEARCH_RESULT_LIMIT if SEARCH_RESULT_LIMIT > 0 else 200
    try:
        payload, status = ocr.run_search(raw_query, 'keyword', plan['ocr_ids'], limit)
    except Exception as e:
        print(f"[WARN] federated search: OCR side failed: {e}")
        return [], {'used': False, 'reason': 'ocr_unavailable', 'count': 0}
    if status != 200:
        return [], {'used': False, 'reason': 'ocr_unavailable', 'count': 0}
    res = [_ocr_hit_to_result(it, ocr) for it in payload.get('results', [])]
    return res, {'used': True, 'reason': None, 'count': len(res)}


def _federated_keyword_payload(lib_results, words, exact, raw_query, plan):
    """Merge the library's keyword results (already computed; [] when the scope excludes the library)
    with the OCR side's."""
    ocr_results, ocr_side = _ocr_side_keyword(raw_query, plan)
    lib_tagged = [dict(r, source='library') for r in lib_results]
    return {
        'results': _merge_by_rank(lib_tagged, ocr_results),
        'match_words': words, 'exact': exact, 'federated': True,
        'sides': {'library': {'used': plan['use_lib'], 'reason': None if plan['use_lib'] else 'not_in_scope',
                              'count': len(lib_tagged)},
                  'ocr': ocr_side},
    }


def _federated_semantic_payload(query, plan):
    """Semantic search over library.db and/or the OCR database. The query is embedded ONCE when both sides
    use the same model and dimension; otherwise each side embeds with its own model (two calls, run in
    parallel). Merged by rank (distances of two indexes are not comparable)."""
    ocr = _ocr_module()
    info = {'requested': True, 'used': False, 'reason': None, 'embed_calls': 0, 'embed_shared': False}
    sides = {'library': {'used': False, 'reason': 'not_in_scope', 'count': 0},
             'ocr': {'used': False, 'reason': None, 'count': 0}}

    lib_ok, lib_reason = semantic_search_available() if plan['use_lib'] else (False, 'not_in_scope')
    try:
        sig = ocr.semantic_signature()
    except Exception as e:
        print(f"[WARN] federated search: OCR signature failed: {e}")
        sig = {'ready': False, 'reason': 'ocr_unavailable', 'model': None, 'dim': None}
    ocr_ok = bool(sig.get('ready'))
    if not lib_ok:
        sides['library']['reason'] = lib_reason
    if not ocr_ok:
        sides['ocr']['reason'] = sig.get('reason') or 'ocr_unavailable'

    # One embedding call if (and only if) both spaces are provably the same.
    shared_vec = None
    if lib_ok and ocr_ok and _same_embedding_space(GEMINI_EMBED_MODEL, _main_embedding_dim(),
                                                   sig.get('model'), sig.get('dim')):
        info['embed_calls'] += 1
        try:
            shared_vec = embed_query(query)
        except Exception as e:
            print(f"[WARN] federated search: shared embed_query raised: {e}")
        info['embed_shared'] = bool(shared_vec)

    out = {}

    def run_lib():
        try:
            out['lib'] = semantic_slide_ids(query, SEARCH_SEMANTIC_K, plan['lib_ids'] or None, q_vec=shared_vec)
        except Exception as e:
            print(f"[WARN] federated search: library semantic failed: {e}")
            out['lib'] = (None, 'vec_table_unavailable')

    def run_ocr():
        try:
            payload, _st = ocr.run_search(query, 'semantic', plan['ocr_ids'], SEARCH_SEMANTIC_K, shared_vec)
            out['ocr'] = payload
        except Exception as e:
            print(f"[WARN] federated search: OCR semantic failed: {e}")
            out['ocr'] = None

    threads = []
    if lib_ok:
        if not shared_vec:
            info['embed_calls'] += 1
        threads.append(threading.Thread(target=run_lib))
    if ocr_ok:
        if not shared_vec:
            info['embed_calls'] += 1
        threads.append(threading.Thread(target=run_ocr))
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    lib_results, ocr_results = [], []
    if 'lib' in out:
        ranked, reason = out['lib']
        if ranked is None:
            sides['library'].update(used=False, reason=reason)
        else:
            lib_results = [dict(r, source='library') for r in _slide_items_from_ranked(ranked)]
            sides['library'].update(used=True, reason=None, count=len(lib_results))
    if 'ocr' in out:
        payload = out['ocr']
        sem = (payload or {}).get('semantic') or {}
        if payload is None or not sem.get('used'):
            sides['ocr'].update(used=False, reason=sem.get('reason') or 'ocr_unavailable')
        else:
            ocr_results = [_ocr_hit_to_result(it, ocr) for it in payload.get('results', [])]
            sides['ocr'].update(used=True, reason=None, count=len(ocr_results))

    info['used'] = sides['library']['used'] or sides['ocr']['used']
    if not info['used']:
        info['reason'] = (sides['library']['reason'] if plan['use_lib'] and sides['library']['reason'] != 'not_in_scope'
                          else sides['ocr']['reason'])
    return {'results': _merge_by_rank(lib_results, ocr_results), 'match_words': [], 'exact': False,
            'semantic': info, 'federated': True, 'sides': sides}


@app.route('/api/search', methods=['POST'])
def search():
    data = request.get_json() or {}
    query = (data.get('query') or '').strip()
    book_id = data.get('book_id')
    scope = data.get('scope', 'all')
    # 'nav'     -> book titles + heading text (titles/imported-TOC/inline),
    #              always library-wide (this is the default, quick-jump mode)
    # 'content' -> page body text only, scoped by 'current'/'all' — entered
    #              by toggling the بحث button, which trades away title/
    #              heading matching for scoped full-text search
    mode = data.get('mode', 'nav')

    if len(query) < 2:
        return jsonify({'results': [], 'match_words': []})

    # ── Exact-phrase mode: query wrapped in "double quotes" ──
    # Straight ASCII quotes (") since Arabic-style «» are already
    # stripped by normalize_arabic and shouldn't collide with book
    # titles/snippets that legitimately contain them.
    exact_match = False
    if len(query) >= 2 and query[0] == '"' and query[-1] == '"':
        exact_match = True
        query = query[1:-1].strip()
        if len(query) < 1:
            return jsonify({'results': [], 'match_words': []})

    norm_query = normalize_arabic(query)
    words = re.findall(r'\S+', norm_query)
    match_expr = build_fts_match(norm_query, exact_phrase=exact_match)
    if not match_expr:
        return jsonify({'results': [], 'match_words': []})

    highlight_re = (build_phrase_highlight_regex(words) if exact_match
                     else build_highlight_regex(words))
    results = []

    # Federated page-text search: when the OCR database exists and the scope
    # includes it, library.db and the OCR database are searched together
    # (see the FEDERATED SEARCH block above). Otherwise plan is None and
    # everything below runs exactly as before.
    ocr_plan = _ocr_search_plan(scope, book_id, data.get('book_ids')) if mode == 'content' else None
    ocr_raw_query = ('"%s"' % query) if exact_match else query
    if ocr_plan and data.get('semantic'):
        return jsonify(_federated_semantic_payload(query, ocr_plan))
    if ocr_plan and not ocr_plan['use_lib']:       # scope is scanned documents only
        return jsonify(_federated_keyword_payload([], words, exact_match, ocr_raw_query, ocr_plan))

    # Optional semantic mode (page text only): meaning-based pages instead of
    # keyword matches. Everything below this branch is the unchanged keyword
    # search.
    if data.get('semantic') and mode == 'content':
        return semantic_search_response(query, scope, book_id, data.get('book_ids'))

    conn = db_connect()
    c = conn.cursor()

    if mode == 'nav':
        # ── Book-title matches (always library-wide in nav mode) ──
        c.execute("SELECT id, title FROM books")
        for bid, title in c.fetchall():
            if norm_query in normalize_arabic(title):
                results.append({'type': 'book', 'book_id': bid, 'book_title': title})
        source_filter = "AND s.source IN ('inline','imported')"
        scope_join = ""
        scope_filter = ""
        scope_params = []
    else:
        source_filter = "AND s.source = 'body'"
        book_ids = data.get('book_ids')
        # Scoped filtering is done via a JOIN against search_index_scope
        # (a plain table with real B-tree indexes) rather than filtering
        # s.book_id / s.source directly — both are declared UNINDEXED in
        # the search_index FTS5 table (carried along with each match but
        # never part of the text index), so a direct "AND s.book_id IN
        # (...)" or "AND s.source = 'body'" filter can't use an index
        # and falls back to scanning every row the MATCH already
        # produced. Joining on scope.slide_id (part of
        # search_index_scope's composite key) and pinning
        # scope.source = 'body' up front lets SQLite drive the query
        # off idx_search_scope_source_book — the same composite
        # (source, book_id) index — to prune by both dimensions before
        # it ever has to touch the UNINDEXED columns.
        if scope == 'current' and book_ids:
            placeholders = ','.join('?' * len(book_ids))
            scope_join = "JOIN search_index_scope scope ON scope.slide_id = s.slide_id AND scope.source = 'body'"
            scope_filter = f"AND scope.book_id IN ({placeholders})"
            scope_params = list(book_ids)
        elif scope == 'current' and book_id:
            scope_join = "JOIN search_index_scope scope ON scope.slide_id = s.slide_id AND scope.source = 'body'"
            scope_filter = "AND scope.book_id = ?"
            scope_params = [book_id]
        else:
            scope_join = ""
            scope_filter = ""
            scope_params = []

    # ── Heading matches (nav mode) / page-content matches (content mode) ──
    rows = []
    try:
        sql = f"""
            SELECT s.book_id, b.title, s.slide_id, sl.slide_number, s.heading_text,
                   sl.plain_text, s.source
            FROM search_index s
            {scope_join}
            JOIN books b ON s.book_id = b.id
            JOIN slides sl ON s.slide_id = sl.id
            WHERE s.normalized_text MATCH ? {source_filter} {scope_filter}
            ORDER BY rank LIMIT {SEARCH_RESULT_LIMIT}
        """
        params = [match_expr] + scope_params
        c.execute(sql, params)
        rows = c.fetchall()
    except sqlite3.OperationalError:
        like_query = '%' + escape_like(norm_query) + '%'
        sql = f"""
            SELECT s.book_id, b.title, s.slide_id, sl.slide_number, s.heading_text,
                   sl.plain_text, s.source
            FROM search_index s
            {scope_join}
            JOIN books b ON s.book_id = b.id
            JOIN slides sl ON s.slide_id = sl.id
            WHERE s.normalized_text LIKE ? ESCAPE '\\' {source_filter} {scope_filter}
            LIMIT {SEARCH_RESULT_LIMIT}
        """
        params = [like_query] + scope_params
        c.execute(sql, params)
        rows = c.fetchall()

    conn.close()

    seen = set()
    for r in rows:
        book_id_r, book_title, slide_id, slide_number, heading_text, plain_text, source = r
        key = (book_id_r, slide_id)
        if key in seen:
            continue
        seen.add(key)
        # If the match was against a heading, highlight inside the heading
        # text itself (that's what actually matched); otherwise highlight
        # inside the page's own body text.
        snippet_source = heading_text if heading_text else (plain_text or '')
        snippet = make_highlighted_snippet(snippet_source, highlight_re)
        results.append({
            'type': 'slide',
            'book_id': book_id_r, 'book_title': book_title,
            'slide_id': slide_id, 'slide_number': slide_number,
            'heading': heading_text or None,
            'is_heading_match': bool(heading_text),
            'snippet_html': snippet,
        })

    if ocr_plan:
        return jsonify(_federated_keyword_payload(results, words, exact_match, ocr_raw_query, ocr_plan))
    return jsonify({'results': results, 'match_words': words, 'exact': exact_match})


@app.route('/api/ai_agents', methods=['GET'])
def get_ai_agents():
    """Models offered in the Ask panel's dropdown, straight from AI_AGENTS
    (i.e. from config.ini). The frontend rebuilds the <select> from this."""
    return jsonify({'agents': [{'id': k, 'name': v['name']} for k, v in AI_AGENTS.items()]})


# ═══════════════════════════════════════════════════════════════
#  ASK ACROSS BOTH SOURCES: library.db + the scanned-PDF OCR database
#
#  The Ask scope list mixes both kinds of ids (scanned documents live in the reserved range, see
#  ocr.to_ocr_id). Nothing here runs unless the OCR database exists AND the scope includes it; otherwise
#  /api/ask runs the original library-only retrieval untouched.
#
#  Each source retrieves its own top_k (semantic first, keyword fallback), the two ranked lists are merged
#  by rank (scores of two separate indexes are not comparable) and cut to top_k, and the {{Rn}} tags are
#  renumbered over the merged list. Every ref carries its source:
#    library : {source:'library', book_id, slide_number, title, label, ref_id}
#    scanned : {source:'ocr', book_id (reserved id), db_book_id, pdf_page, printed_page, printed_suspect,
#               title, label, ref_id}
#  The printed page and the PDF page are never mixed: the label names both ('ص 45 (PDF 52)').
# ═══════════════════════════════════════════════════════════════

_OCR_TMP_REF = 'R0'     # placeholder id of a scanned passage until the merged list is renumbered


def _ocr_page_label(heading, printed_page, printed_suspect, pdf_page):
    """Citation label of a scanned page. A printed number the pipeline flagged as suspect is left out (only
    'PDF n' remains), so a doubtful number is never presented as a page reference."""
    if printed_page is not None and not printed_suspect:
        where = 'ص %s (PDF %s)' % (printed_page, pdf_page)
    else:
        where = 'PDF %s' % pdf_page
    return '%s — %s' % (heading, where) if heading else where


def _ocr_ask_pair(it, passage_char_cap, neighbor_stitching):
    """OCR page item (ocr_search_bp.ask_retrieve) -> (prompt passage, ref). Same shape as a library passage:
    a '[المصدر: ...]{{Rn}}' header, the matched page capped to the char budget, and whatever budget is left
    split between the previous and next PDF page."""
    title = it.get('title') or ''
    if it.get('volume'):
        title = '%s - ج%s' % (title, it['volume'])
    label = _ocr_page_label(it.get('heading'), it.get('printed_page'), it.get('printed_suspect'), it['pdf_page'])
    cap = passage_char_cap if passage_char_cap else ASK_PASSAGE_CHAR_CAP
    matched = (it.get('text') or '')[:cap]
    parts = ['[المصدر: %s (مصوَّر) - %s]{{%s}}' % (title, label, _OCR_TMP_REF)]
    budget = (cap - len(matched)) // 2 if neighbor_stitching else 0
    if budget > 0 and it.get('prev_text'):
        parts.append('--- (سياق من الصفحة السابقة) ---\n' + it['prev_text'][-budget:])
    parts.append(matched)
    if budget > 0 and it.get('next_text'):
        parts.append('--- (تتمة من الصفحة التالية) ---\n' + it['next_text'][:budget])
    ref = {'source': 'ocr', 'book_id': it['ocr_id'], 'db_book_id': it['book_id'],
           'pdf_page': it['pdf_page'], 'printed_page': it.get('printed_page'),
           'printed_suspect': bool(it.get('printed_suspect')),
           'title': title, 'label': label, 'ref_id': _OCR_TMP_REF}
    return '\n'.join(parts), ref


def _saved_ocr_passage(cit):
    """Rebuilds the passage of a saved scanned citation for /api/passages (None when it cannot be rebuilt)."""
    ocr = _ocr_module()
    if ocr is None:
        return None
    try:
        db_id = cit.get('db_book_id')
        if db_id is None:
            db_id = ocr.from_ocr_id(cit.get('book_id'))
        pair = (int(db_id), int(cit.get('pdf_page')))
    except (TypeError, ValueError):
        return None
    try:
        items = ocr.ask_pages([pair], neighbors=NEIGHBOR_STITCHING)
    except Exception as e:
        print(f"[WARN] passages: OCR page fetch failed: {e}")
        return None
    if not items:
        return None
    passage, _ref = _ocr_ask_pair(items[0], ASK_PASSAGE_CHAR_CAP, NEIGHBOR_STITCHING)
    return passage.replace('{{%s}}' % _OCR_TMP_REF, '')


def retrieve_ask_passages(question, top_k, book_ids, passage_char_cap, neighbor_stitching):
    """-> (passages, refs, sides). sides is None when the OCR database is not part of this question (the
    original library-only retrieval ran); otherwise {'library': {...}, 'ocr': {...}} with used / reason /
    count (and mode for the scanned side), so a failure of one side is visible and never hides the other's
    passages. Raises only when nothing could be retrieved at all because a side failed."""
    plan = _ocr_search_plan('current' if book_ids else 'all', None, book_ids)
    if plan is None:
        passages, refs = retrieve_context_passages(
            question, top_k=top_k, book_ids=book_ids,
            passage_char_cap=passage_char_cap, neighbor_stitching=neighbor_stitching)
        return passages, [dict(r, source='library') for r in refs], None

    ocr = _ocr_module()
    sides = {'library': {'used': plan['use_lib'], 'reason': None if plan['use_lib'] else 'not_in_scope', 'count': 0},
             'ocr': {'used': False, 'reason': None, 'count': 0, 'mode': None}}

    # One embedding call when both indexes provably live in the same space; otherwise each side embeds with
    # its own model (library: GEMINI_EMBED_MODEL, scanned: the model recorded in the OCR database).
    shared_vec = None
    if plan['use_lib'] and EMBEDDING_PROVIDER is not None:
        try:
            sig = ocr.semantic_signature()
            if sig.get('ready') and _same_embedding_space(GEMINI_EMBED_MODEL, _main_embedding_dim(),
                                                          sig.get('model'), sig.get('dim')):
                shared_vec = embed_query(question)
        except Exception as e:
            print(f"[WARN] ask: shared query embedding failed, each side embeds on its own: {e}")
            shared_vec = None

    out = {}

    def run_lib():
        try:
            out['lib'] = retrieve_context_passages(
                question, top_k=top_k, book_ids=plan['lib_ids'] or None,
                passage_char_cap=passage_char_cap, neighbor_stitching=neighbor_stitching, q_vec=shared_vec)
        except Exception as e:
            out['lib_err'] = e

    def run_ocr():
        try:
            out['ocr'] = ocr.ask_retrieve(question, plan['ocr_ids'], top_k, qvec=shared_vec,
                                          neighbors=bool(neighbor_stitching))
        except Exception as e:
            out['ocr_err'] = e

    threads = [threading.Thread(target=run_ocr)]
    if plan['use_lib']:
        threads.append(threading.Thread(target=run_lib))
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    lib_pairs, ocr_pairs = [], []
    if 'lib' in out:
        lib_passages, lib_refs = out['lib']
        lib_pairs = list(zip(lib_passages, lib_refs))
        sides['library']['count'] = len(lib_pairs)
    elif 'lib_err' in out:
        print(f"[WARN] ask: library side failed: {out['lib_err']}")
        sides['library'].update(used=False, reason='retrieval_failed')
    if 'ocr' in out:
        res = out['ocr']
        ocr_pairs = [_ocr_ask_pair(it, passage_char_cap, neighbor_stitching) for it in res['items']]
        sides['ocr'].update(used=res['mode'] is not None, mode=res['mode'], reason=res['reason'],
                            count=len(ocr_pairs))
    elif 'ocr_err' in out:
        print(f"[WARN] ask: scanned-documents side failed: {out['ocr_err']}")
        sides['ocr'].update(used=False, reason='retrieval_failed')

    if not lib_pairs and not ocr_pairs:
        for k in ('lib_err', 'ocr_err'):
            if k in out:
                raise out[k]

    passages, refs = [], []
    for i, (passage, ref) in enumerate(_merge_by_rank(lib_pairs, ocr_pairs)[:top_k], 1):
        new_id = 'R%d' % i
        # Each passage holds exactly one tag of its own, in its header (before any page text).
        passages.append(passage.replace('{{%s}}' % ref['ref_id'], '{{%s}}' % new_id, 1))
        refs.append(dict(ref, ref_id=new_id, source=ref.get('source') or 'library'))
    return passages, refs, sides


@app.route('/api/ask', methods=['POST'])
def ask():
    data = request.get_json() or {}
    question = (data.get('question') or '').strip()
    agent = data.get('agent', 'gemini')
    answer_mode = data.get('answer_mode', 'strict')
    if answer_mode not in ('strict', 'extended'):
        answer_mode = 'strict'

    if not question:
        return jsonify({'answer': 'يرجى إدخال سؤال.', 'sources': []})

    if agent not in AI_AGENTS:
        return jsonify({'answer': f'وكيل غير صالح: {agent}', 'sources': []}), 400

    agent_info = AI_AGENTS[agent]
    if not agent_info['enabled']:
        return jsonify({'answer': f"مفتاح API لـ{agent_info['name']} غير مضبوط في config.ini.", 'sources': []}), 400

    # Optional book scoping from the Ask panel's multi-book picker. Empty/
    # missing means library-wide, unchanged from the original behavior.
    book_ids = data.get('book_ids') or None
    if book_ids:
        try:
            book_ids = [int(b) for b in book_ids]
        except (TypeError, ValueError):
            book_ids = None

    # Per-request top_k override from the Ask panel's UI field. Blank/
    # missing/invalid falls back to the selected agent's configured top_k
    # (Gemini: config.ini's ask_top_k, unchanged).
    agent_ask_cfg = AGENT_ASK_SETTINGS[agent]
    top_k = agent_ask_cfg['top_k']
    raw_top_k = data.get('top_k')
    if raw_top_k not in (None, ''):
        try:
            parsed_top_k = int(raw_top_k)
            if parsed_top_k > 0:
                top_k = parsed_top_k
        except (TypeError, ValueError):
            pass

    # Semantic (embeddings) retrieval first; transparently falls back to
    # keyword (FTS) search if no embedding provider is configured, or the
    # embedding call itself fails for any reason.
    #
    # This is wrapped separately from the AI call below: an unexpected
    # retrieval-side error (bad query, sqlite-vec quirk, etc.) must not
    # produce a bare 500. A bare 500 has no JSON body at all, so the
    # frontend's fetch().catch() only ever sees a generic connection-error
    # message — with no `sources`, even though retrieval may have actually
    # found passages before failing partway through. Catching it here keeps
    # the response shape consistent (`answer` + `sources`, always JSON)
    # no matter which stage fails.
    #
    # Scope ids may mix library books and scanned documents (reserved id range); when the scanned
    # documents are part of the question, both sources are searched and merged (see
    # retrieve_ask_passages above), otherwise this is the original library-only retrieval.
    try:
        passages, refs, sides = retrieve_ask_passages(
            question, top_k, book_ids,
            agent_ask_cfg['passage_char_cap'], agent_ask_cfg['neighbor_stitching'])
    except Exception as e:
        print(f"[ERROR] retrieve_context_passages failed: {e}")
        return jsonify({
            'answer': f"حدث خطأ أثناء البحث في المكتبة: {str(e)}",
            'sources': [],
            'source_refs': []
        }), 200

    context = "\n\n".join(passages) if passages else "لم يتم العثور على نصوص ذات صلة في المكتبة."
    prompt = build_ai_prompt(question, context, mode=answer_mode,
                             has_scanned=any(r.get('source') == 'ocr' for r in refs))

    try:
        if agent == 'gemini':
            answer = call_gemini(prompt, GEMINI_KEY)
        else:
            answer = call_other_model(prompt, OTHER_MODEL_API_KEY)
        # Turn the model's raw "[المصدر: ...]{{Rn}}" citations into
        # clickable links tied to their exact book_id/slide_number, before
        # this answer is saved or returned -- see linkify_citations().
        answer = linkify_citations(answer, refs)
    except Exception as e:
        answer = f"خطأ غير متوقع: {str(e)}"

    # Auto-save every Q&A block to ask_history.db — question, answer, and
    # only the lightweight citation refs (book_id/slide_number/title/label),
    # never the snippet bodies. Saving must never break the live response,
    # so a failure here is logged and swallowed rather than surfaced.
    history_id = None
    try:
        history_id = save_ask_history(question, answer, refs)
    except Exception as e:
        print(f"[WARN] save_ask_history failed: {e}")

    return jsonify({'answer': answer, 'sources': passages, 'source_refs': refs, 'history_id': history_id,
                    'sides': sides})


def _ocr_existing_reserved_ids(ids):
    """Of the given reserved scanned-document ids, the set still present in the OCR database; None when that
    cannot be known (OCR module/database unavailable), so nothing is ever flagged as removed by mistake."""
    ocr = _ocr_module()
    if ocr is None or not ids:
        return None
    try:
        if not os.path.isfile(ocr.cfg()['db_path']) or ocr.id_range_problem():
            return None                 # unknown, never "removed" (see docstring)
        by_db = {}
        for i in ids:
            n = ocr.from_ocr_id(i)
            if n is not None:
                by_db[n] = i
        if not by_db:
            return set()
        found = set()
        conn = ocr.connect()
        try:
            keys = list(by_db)
            for k in range(0, len(keys), 500):
                chunk = keys[k:k + 500]
                for r in conn.execute("SELECT id FROM books WHERE id IN (%s)" % ','.join('?' * len(chunk)), chunk):
                    found.add(by_db[r[0]])
        finally:
            conn.close()
        return found
    except Exception as e:
        print(f"[WARN] ask history: OCR existence check failed: {e}")
        return None


def _flag_removed_ocr_citations(blocks):
    """Marks citations of scanned documents that no longer exist with gone=True."""
    ids = set()
    for b in blocks:
        for cit in (b.get('citations') or []):
            if isinstance(cit, dict) and cit.get('source') == 'ocr' and isinstance(cit.get('book_id'), int):
                ids.add(cit['book_id'])
    existing = _ocr_existing_reserved_ids(ids)
    if existing is None:
        return
    for b in blocks:
        for cit in (b.get('citations') or []):
            if isinstance(cit, dict) and cit.get('source') == 'ocr' and isinstance(cit.get('book_id'), int) \
                    and cit['book_id'] not in existing:
                cit['gone'] = True


@app.route('/api/ask_history', methods=['GET'])
def get_ask_history():
    """Returns all saved Ask blocks, newest first. Loaded by the frontend
    only when the Ask panel is opened — never on page load."""
    conn = sqlite3.connect(ASK_HISTORY_DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, question, answer, created_at, citations FROM ask_history ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    blocks = []
    for row_id, question, answer, created_at, citations in rows:
        try:
            parsed_citations = json.loads(citations)
        except (TypeError, ValueError):
            parsed_citations = []
        if isinstance(parsed_citations, list):
            for cit in parsed_citations:
                if isinstance(cit, dict):
                    cit.setdefault('source', 'library')     # rows saved before scanned documents existed
        blocks.append({
            'id': row_id,
            'question': question,
            'answer': answer,
            'created_at': created_at,
            'citations': parsed_citations
        })
    _flag_removed_ocr_citations(blocks)
    return jsonify({'blocks': blocks})


@app.route('/api/ask_history/<int:block_id>', methods=['DELETE'])
def delete_ask_history_block(block_id):
    """Per-block Clear button: removes exactly one saved Q&A block."""
    conn = sqlite3.connect(ASK_HISTORY_DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM ask_history WHERE id = ?", (block_id,))
    conn.commit()
    deleted = c.rowcount > 0
    conn.close()
    return jsonify({'deleted': deleted})


@app.route('/api/ask_history/batch_delete', methods=['POST'])
def batch_delete_ask_history():
    """Multi-select delete: removes several chosen Q&A blocks in one
    request/one transaction, for the new checkbox-based selection in the
    Ask panel. Kept as its own endpoint (POST + JSON body) rather than
    reusing DELETE /api/ask_history/<id> in a loop from the frontend —
    a single round trip and a single commit is both faster and avoids a
    partial-failure state where some blocks are deleted and others aren't
    because one of many sequential requests happened to fail.

    Body: { "ids": [1, 2, 3] }
    """
    data = request.get_json(silent=True) or {}
    ids = data.get('ids')
    if not isinstance(ids, list) or not ids:
        return jsonify({'error': 'ids must be a non-empty list'}), 400
    try:
        ids = [int(i) for i in ids]
    except (TypeError, ValueError):
        return jsonify({'error': 'ids must all be integers'}), 400

    conn = sqlite3.connect(ASK_HISTORY_DB_PATH)
    c = conn.cursor()
    placeholders = ','.join('?' * len(ids))
    c.execute(f"DELETE FROM ask_history WHERE id IN ({placeholders})", ids)
    conn.commit()
    deleted_count = c.rowcount
    conn.close()
    return jsonify({'deleted_count': deleted_count})


@app.route('/api/ask_history', methods=['DELETE'])
def clear_ask_history():
    """Clear All button: wipes every saved Q&A block."""
    conn = sqlite3.connect(ASK_HISTORY_DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM ask_history")
    conn.commit()
    conn.close()
    return jsonify({'cleared': True})


@app.route('/api/passages', methods=['POST'])
def get_passages():
    """Re-fetches snippet bodies for a saved block's citations, on demand
    (only ever called when the user clicks 'نسخ المقتطفات' on a saved
    block). Rebuilds the same capped/stitched text that was originally
    sent to the AI, straight from library.db (or the OCR database for scanned citations) — nothing is stored twice.
    No similarity score is included (that value belonged to the original
    query's embedding and isn't meaningfully reconstructible later)."""
    data = request.get_json() or {}
    citations = data.get('citations') or []
    if not citations:
        return jsonify({'passages': []})

    conn = db_connect()
    c = conn.cursor()
    passages = []
    for cit in citations:
        if cit.get('source') == 'ocr':
            # Scanned page: rebuilt from the OCR database (page text + neighbouring PDF pages).
            text = _saved_ocr_passage(cit)
            if text:
                passages.append(text)
            continue
        book_id = cit.get('book_id')
        slide_number = cit.get('slide_number')
        title = cit.get('title') or ''
        label = cit.get('label') or ''
        if book_id is None or slide_number is None:
            continue

        c.execute(
            "SELECT plain_text FROM slides WHERE book_id = ? AND slide_number = ?",
            (book_id, slide_number)
        )
        row = c.fetchone()
        matched_text = (row[0] or '')[:ASK_PASSAGE_CHAR_CAP] if row else ''

        parts = [f"[المصدر: {title} - {label}]"]
        # Bug 2 fix: next_text/neighbor_budget were only ever assigned
        # inside `if neighbor_budget > 0:`, but both were referenced again
        # below that block unconditionally (just gated on NEIGHBOR_STITCHING)
        # — a reachable NameError whenever NEIGHBOR_STITCHING is true and
        # neighbor_budget <= 0 (matched_text already filled the whole cap).
        # Initializing both up front removes the used-before-assignment gap
        # without changing the cap-allocation design at all: matched text
        # still gets first claim on the char cap, leftover only goes to
        # neighbors, exactly as before.
        neighbor_budget = 0
        next_text = ''
        if NEIGHBOR_STITCHING:
            cap = ASK_PASSAGE_CHAR_CAP
            leftover = cap - len(matched_text)
            neighbor_budget = leftover // 2
            if neighbor_budget > 0:
                c.execute(
                    "SELECT plain_text FROM slides WHERE book_id = ? AND slide_number = ?",
                    (book_id, slide_number - 1)
                )
                prev_row = c.fetchone()
                prev_text = (prev_row[0] or '') if prev_row else ''
                c.execute(
                    "SELECT plain_text FROM slides WHERE book_id = ? AND slide_number = ?",
                    (book_id, slide_number + 1)
                )
                next_row = c.fetchone()
                next_text = (next_row[0] or '') if next_row else ''
                if prev_text:
                    parts.append(f"--- (سياق من الصفحة السابقة) ---\n{prev_text[-neighbor_budget:]}")
        parts.append(matched_text)
        if NEIGHBOR_STITCHING and neighbor_budget > 0 and next_text:
            parts.append(f"--- (تتمة من الصفحة التالية) ---\n{next_text[:neighbor_budget]}")

        passages.append('\n'.join(parts))

    conn.close()
    return jsonify({'passages': passages})


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    # Disable Werkzeug's own ANSI status-coloring for its access-log lines
    # BEFORE any request is logged (must happen before the first log call,
    # since _ColorStreamHandler is built lazily on first use and reads this
    # flag then). This is the actual fix for the log-panel line-splitting,
    # not just the earlier _strip_ansi() cleanup: when colorama is
    # importable (present as a Flask/Click dependency on both Windows and
    # here), Werkzeug's _ColorStreamHandler wraps stderr in
    # colorama.AnsiToWin32, and THAT wrapper is what fragments a single
    # logical log line into multiple separate stream.write() calls — one
    # per chunk around each embedded ANSI escape sequence — regardless of
    # OS. Our _LogTee sits underneath that wrapper, so it was receiving
    # (and correctly recording as separate lines) pieces of what was
    # really one line: `"GET ... HTTP/1.1` / `" 304 -` etc. Stripping ANSI
    # after the fact couldn't fix this, since the fragmentation into
    # multiple write() calls had already happened upstream by then.
    # Turning styling off at the source means colorama's wrapper never has
    # ANSI codes to split on, so each access-log line arrives as the one
    # write() call it always logically was — 200s and errors alike.
    import werkzeug.serving
    werkzeug.serving._log_add_style = False

    # Installed first, before init_db() or anything else prints, so the
    # browser log panel can show the *entire* session from the very first
    # line — not just whatever happened to print after this point.
    sys.stdout = _LogTee(sys.stdout)
    sys.stderr = _LogTee(sys.stderr)

    init_db()
    init_ask_history_db()
    TOC_DIR.mkdir(parents=True, exist_ok=True)

    # Semantic search (used only by /api/ask) is backed by vec_embeddings
    # (sqlite-vec), which — unlike the earlier FAISS approach — has no
    # separate "load index into RAM" step at all: SQLite reads only the
    # pages a given query touches, same as every other table here. So
    # there's nothing to warm up or lazily load at startup; the first
    # /api/ask call is already as fast as any later one. Regular library
    # search runs entirely on SQLite FTS5 and never touches embeddings.

    print("Starting server at http://localhost:3000")
    app.run(host='0.0.0.0', port=3000, debug=False, threaded=True)
