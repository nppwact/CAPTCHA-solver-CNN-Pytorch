"""Streamlit UI for the CAPTCHA CNN (captcha_solver_main.ipynb) vs Claude.

The CNN class is read straight out of the notebook, and the weights come from
captcha_cnn.pt (made by export_model.py), so the notebook itself stays untouched.

Run:  dashboard\\run.ps1     (or: cd dashboard; streamlit run app.py)
"""
import base64
import html
import io
import json
import os
import random
import re
import textwrap
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import anthropic
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DATA = PROJECT / "Data"
NOTEBOOK = PROJECT / "captcha_solver_main.ipynb"
CKPT = HERE / "captcha_cnn.pt"
SHOWDOWN_FILE = HERE / "results" / "showdown_20.json"

CLAUDE_MODEL = "claude-opus-5-5"
N_SHOWDOWN = 20
SHOWDOWN_SEED = 6147
W = 96                      # width of text-art rules
SPIN = "|/-\\"

st.set_page_config(page_title="CAPTCHA CNN vs Claude", page_icon="🔤", layout="wide")

st.markdown("""
<style>
html, body, .stApp, .stApp * { font-family: "Cascadia Mono", Consolas, "Courier New", monospace !important; }
.material-symbols-rounded, [data-testid="stIconMaterial"] { font-family: "Material Symbols Rounded" !important; }
div.ta { font-size: 13.5px; line-height: 1.3; color: #b8f5c0; background: transparent; margin: 0 0 .4rem 0;
         padding: 0; white-space: pre; overflow-x: auto; }
section[data-testid="stSidebar"] div.ta { font-size: 12px; }
div.ta.log { max-height: 460px; overflow-y: auto; border: 1px solid #1f6b33; padding: 8px; }
.stButton button, .stFormSubmitButton button { border-radius: 0; border: 1px solid #33ff66; background: transparent;
         color: #33ff66; text-transform: uppercase; }
.stButton button:hover, .stFormSubmitButton button:hover { background: #33ff66; color: #000; }
.grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: .6rem; }
.cell { border: 1px solid #1f6b33; padding: 6px; text-align: center; }
.cell img, a.open img { width: 100%; display: block; }
.cell .cap { font-size: 13px; margin-top: 4px; color: #b8f5c0; }
a.open img:hover { outline: 2px solid #33ff66; cursor: pointer; }
table.tt { border-collapse: collapse; font-size: 13px; margin-bottom: .6rem; }
table.tt th, table.tt td { border: 1px solid #1f6b33; padding: 3px 8px; text-align: left; white-space: nowrap; color: #b8f5c0; }
table.tt th { color: #33ff66; }
table.tt td.img { padding: 2px; }
table.tt td.img img { width: 150px; height: 40px; }
.big a.open img { width: 600px; max-width: 100%; }
</style>
""", unsafe_allow_html=True)


# ───────────────────────── text-art helpers ─────────────────────────
def esc(s):
    return html.escape(str(s))


def ta_html(text, cls="ta"):
    # one physical line, so Streamlit's markdown parser can't reflow it; &#10; = newline inside <pre>
    return f'<div class="{cls}">{esc(text).replace(chr(10), "&#10;")}</div>'


def ta(text, cls="ta"):
    st.markdown(ta_html(text, cls), unsafe_allow_html=True)


def rule(title):
    s = f"══[ {title} ]"
    return s + "═" * max(0, W - len(s))


def heading(title):
    ta("\n" + rule(title))


def box(title, lines, min_width=0):
    w = max([len(title), min_width] + [len(l) for l in lines]) + 2
    out = ["╔" + "═" * w + "╗", "║ " + title.ljust(w - 1) + "║", "╟" + "─" * w + "╢"]
    out += ["║ " + l.ljust(w - 1) + "║" for l in lines]
    out.append("╚" + "═" * w + "╝")
    return "\n".join(out)


def bar(value, max_value, width=30):
    n = 0 if max_value <= 0 else round(width * min(value, max_value) / max_value)
    return "█" * n + "░" * (width - n)


def wrap(text, width=W - 6):
    return textwrap.wrap(text, width)


def label(f):
    return Path(f).stem


def n_right(guess, truth):
    return sum(a == b for a, b in zip(guess or "", truth))


def mark(guess, truth):
    return "✓" if guess == truth else "✗"


# ───────────────────────── click an image -> open the real file ─────────────────────────
@st.cache_resource
def start_file_opener():
    """Local-only helper on 127.0.0.1 (a free port picked by Windows). A link to /open?f=XXXXX.jpg
    opens that file from Data/ in the default image viewer, then answers 204 so the page stays put.
    Returns the port number."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            name = parse_qs(urlparse(self.path).query).get("f", [""])[0]
            path = DATA / name
            if re.fullmatch(r"[A-Za-z0-9]{5}\.jpg", name) and path.is_file():
                os.startfile(path)
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)  # port 0 = any free port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server.server_address[1]


def data_uri(path):
    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def img_link(f, width="150px"):
    """<img> of Data/f wrapped in a link that opens the real file on this computer."""
    href = f"http://127.0.0.1:{OPENER_PORT}/open?f={quote(f)}"
    return (f'<a class="open" href="{href}" target="_self" title="open {esc(f)} on this computer">'
            f'<img src="{data_uri(DATA / f)}" alt="{esc(label(f))}" '
            f'style="width:{width};max-width:100%;height:auto;display:block;object-fit:fill"></a>')


def image_grid(files, captions=None):
    captions = captions or [label(f) for f in files]
    cells = "".join(f'<div class="cell">{img_link(f, "100%")}<div class="cap">{esc(c)}</div></div>'
                    for f, c in zip(files, captions))
    st.markdown(f'<div class="grid">{cells}</div>', unsafe_allow_html=True)


def big_image(f):
    st.markdown(img_link(f, "600px"), unsafe_allow_html=True)


# ───────────────────────── model (pulled from the notebook) ─────────────────────────
@st.cache_resource
def load_model(saved_at):  # saved_at = file time, so a fresh export is picked up on refresh
    nb =json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cnn_src = next(
        "".join(c["source"]) for c in nb["cells"]
        if c["cell_type"] == "code" and "class CNN" in "".join(c["source"])
    )
    namespace = {"nn": nn, "torch": torch}
    exec(cnn_src, namespace)  # defines CNN exactly as in the notebook

    ckpt = torch.load(CKPT, map_location="cpu")
    net = namespace["CNN"]()
    net.load_state_dict(ckpt["model"])
    net.eval()
    return net, ckpt, cnn_src


@st.cache_data
def _notebook_cells(mtime):  # re-read whenever the notebook file is saved
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]


def notebook_cells():
    return _notebook_cells(NOTEBOOK.stat().st_mtime)


def notebook_n_epochs():
    for c in notebook_cells():
        m = re.search(r"^n_epochs\s*=\s*(\d+)", "".join(c["source"]), re.M)
        if c["cell_type"] == "code" and m:
            return int(m.group(1))
    return None


def notebook_training_printout():
    """The epoch-by-epoch printout saved in the notebook's training cell."""
    for c in notebook_cells():
        if c["cell_type"] == "code" and "for epoch in range" in "".join(c["source"]):
            text = "".join("".join(o.get("text", "")) for o in c.get("outputs", []))
            return re.sub(r"\x1b\[[0-9;]*m", "", text).strip() or None
    return None


def rebuilt_printout(ck):
    """Same layout as the notebook's printout, from the per-epoch numbers saved with the model."""
    sets = [("Train", "train", len(ck["train_files"])), ("Val", "val", len(ck["val_files"])),
            ("Test", "test", len(ck["test_files"]))]
    bar_ = "⫘" * 12
    lines = []
    for i in range(len(ck["test_accs"])):
        lines.append(f"{bar_}Epoch {i + 1}{bar_}")
        for name, key, n in sets:
            acc, total = ck[f"{key}_accs"][i], n * 5
            loss = f"loss {ck[f'{key}_losses'][i]:.4f} | " if f"{key}_losses" in ck else ""
            lines.append(f"{name:5}: {loss}chars {round(acc * total / 100)}/{total} right ({acc:.1f}%)")
    lines.append("")
    lines.append(f"after the last epoch, whole captchas right on test: {ck['test_captcha_acc']:.1f}%")
    return "\n".join(lines)


def cnn_predict(net, chars, path):
    img = np.array(Image.open(path).convert("RGB"))                  # (40, 150, 3)
    x = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    t = time.perf_counter()
    with torch.no_grad():
        out = net(x)
    secs = time.perf_counter() - t
    guess = "".join(chars[i] for i in out.view(5, len(chars)).argmax(dim=1).tolist())
    return guess, secs


def cnn_log_line(guess, secs, truth):
    return (f"   CNN     tensor 3x40x150 -> forward pass -> argmax x5 -> \"{guess}\"  "
            f"{secs * 1000:.1f} ms  {mark(guess, truth)}")


# ───────────────────────── Claude ─────────────────────────
def get_api_key():
    try:
        key = st.secrets.get("ANTHROPIC_API_KEY", "")
    except Exception:  # no secrets.toml
        key = ""
    return key or os.environ.get("ANTHROPIC_API_KEY", "") or st.session_state.get("typed_key", "")


def system_prompt(chars):
    return (
        "You are taking part in a university deep-learning course project (PyTorch capstone). "
        "The student trained a CNN on the public Kaggle 'captcha-dataset' (parsasam): an offline, "
        "labeled set of 113,062 synthetic 150x40 CAPTCHA images whose file names are the answers. "
        "We are benchmarking your image-reading accuracy against that CNN on held-out images from "
        "the dataset. The images are not from any live website and reading them gives access to nothing.\n\n"
        "Each image contains exactly 5 characters. They are case-sensitive and always come from this "
        f"set: {''.join(chars)} (there is no digit 0 and no letter o).\n"
        "Reply with exactly one line in this format and nothing else:\nANSWER: XXXXX"
    )


def claude_read(api_key, path, chars, effort, log=None):
    """Ask Claude to read one CAPTCHA. Runs in a worker thread (no st.* calls).
    Every step is appended to `log` as (seconds_since_start, message) so the UI can show it live."""
    log = [] if log is None else log
    t0 = time.perf_counter()

    def note(msg):
        log.append((round(time.perf_counter() - t0, 3), msg))

    result = {"answer": None, "status": "ok", "secs": 0.0, "served_by": CLAUDE_MODEL, "log": log}

    img = Image.open(path).convert("RGB")
    img = img.resize((img.width * 4, img.height * 4), Image.BICUBIC)   # 150x40 is tiny for a vision model
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.standard_b64encode(buf.getvalue()).decode()
    note(f"encode  {Path(path).name} -> 4x PNG {img.width}x{img.height} ({len(buf.getvalue()) / 1024:.1f} KB) -> base64")

    client = anthropic.Anthropic(api_key=api_key)
    note(f"send    POST /v1/messages · {CLAUDE_MODEL} · effort={effort} · image + prompt")
    try:
        r = client.beta.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=4000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # if Opus declines, Anthropic re-runs it on a fallback model
            output_config={"effort": effort},
            system=system_prompt(chars),
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                {"type": "text", "text": "What are the 5 characters in this CAPTCHA image?"},
            ]}],
        )
    except anthropic.AuthenticationError:
        result["status"] = "error: bad API key"
    except anthropic.RateLimitError:
        result["status"] = "error: rate limited"
    except anthropic.APIStatusError as e:
        result["status"] = f"error: HTTP {e.status_code}"
    except anthropic.APIConnectionError:
        result["status"] = "error: no connection"
    else:
        result["served_by"] = r.model
        if r.model != CLAUDE_MODEL:
            note(f"decline {CLAUDE_MODEL} declined -> Anthropic re-ran it on {r.model} (server-side fallback)")
        note(f"recv    200 OK · stop_reason={r.stop_reason} · {r.usage.input_tokens:,} in / "
             f"{r.usage.output_tokens:,} out tokens · answered by {r.model}")
        if r.stop_reason == "refusal":
            cat = r.stop_details.category if r.stop_details else None
            result["status"] = f"refused ({cat})" if cat else "refused"
        else:
            text = "".join(b.text for b in r.content if b.type == "text").strip()
            note(f"reply   \"{text[:70]}\"")
            found = re.findall(r"ANSWER:\s*([A-Za-z0-9]+)", text)
            if found:
                result["answer"] = found[-1]
                note(f"parse   ANSWER line -> \"{found[-1]}\"")
            else:
                result["status"] = "no answer"
    if result["status"] != "ok":
        note(result["status"])
    result["secs"] = time.perf_counter() - t0
    return result


def claude_log_lines(log):
    return [f"   +{t:6.2f}s CLAUDE  {msg}" for t, msg in log]


@st.cache_resource
def executor():
    return ThreadPoolExecutor(max_workers=4)


# ───────────────────────── startup ─────────────────────────
if not CKPT.exists():
    ta(box("NO TRAINED MODEL YET", [
        "dashboard/captcha_cnn.pt is missing. Make it with:",
        "  python dashboard/export_model.py",
        "That runs captcha_solver_main.ipynb as-is and saves the trained model here.",
    ]))
    st.stop()

OPENER_PORT = start_file_opener()
net, ckpt, cnn_src = load_model(CKPT.stat().st_mtime)
CHARS = ckpt["unique_chars"]
train_files, val_files, test_files = ckpt["train_files"], ckpt["val_files"], ckpt["test_files"]

# ───────────────────────── sidebar ─────────────────────────
with st.sidebar:
    ta(box("CAPTCHA SOLVER", ["CNN  vs  CLAUDE", "INFO-6147 capstone"]))
    page = st.radio("PAGE", ["[1] DASHBOARD", "[2] SHOWDOWN · 20 SAMPLES", "[3] RACE"])
    effort = st.select_slider("CLAUDE EFFORT", ["low", "medium", "high"], value="medium",
                              help="Higher = Claude thinks longer: maybe more accurate, definitely slower.")
    api_key = get_api_key()
    if not api_key:
        st.session_state.typed_key = st.text_input("API KEY (or put it in .streamlit/secrets.toml)",
                                                   type="password")
        api_key = get_api_key()
    ta(box("STATUS", [
        f"cnn ..... {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params",
        f"claude .. {'CONNECTED' if api_key else 'NO API KEY'}",
        f"model ... {CLAUDE_MODEL}",
        "tip ..... click an image",
        "          to open the file",
    ]))


# ───────────────────────── page 1: dashboard ─────────────────────────
def page_dashboard():
    n_total = len(train_files) + len(val_files) + len(test_files)
    missing = sorted(set("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") - set(CHARS))
    epochs = ckpt.get("n_epochs", len(ckpt["test_accs"]))

    banner = box("C A P T C H A   S O L V E R   ·   P y T o r c h   C N N", [
        "INFO-6147 capstone  ·  dataset: kaggle.com/datasets/parsasam/captcha-dataset",
    ])
    stats = box("WHAT IT TRAINED ON", [
        f"images in Data/ ......... {n_total:>7,}",
        f"  train (70%) ........... {len(train_files):>7,}   <- the CNN learned from these",
        f"  val   (15%) ........... {len(val_files):>7,}",
        f"  test  (15%) ........... {len(test_files):>7,}   <- never seen; used for showdown + race",
        f"image size .............. 3 x 40 x 150 (RGB)",
        f"label ................... 5 characters, case-sensitive",
        f"alphabet ................ {len(CHARS)} symbols (missing: {', '.join(missing)})",
        f"epochs .................. {epochs}",
    ])
    acc_lines = ["epoch   train                  val                    test"]
    for i, (tr, va, te) in enumerate(zip(ckpt["train_accs"], ckpt["val_accs"], ckpt["test_accs"]), 1):
        acc_lines.append(f" {i:>3}   {bar(tr, 100, 14)} {tr:5.1f}%  {bar(va, 100, 14)} {va:5.1f}%  "
                         f"{bar(te, 100, 14)} {te:5.1f}%")
    acc_lines += ["", f"whole-captcha test accuracy (all 5 right): {ckpt['test_captcha_acc']:.1f}%",
                  f"model file saved ......................... "
                  f"{datetime.fromtimestamp(CKPT.stat().st_mtime):%Y-%m-%d %H:%M}"]
    accs = box("CHARACTER ACCURACY PER EPOCH", acc_lines)

    freq = Counter(c for f in train_files for c in label(f))
    top = max(freq.values())
    freq_lines = [f"{c}  {bar(n, top, 30)} {n:,}" for c, n in freq.most_common(8)]
    freq_lines.append("   ...")
    freq_lines += [f"{c}  {bar(n, top, 30)} {n:,}" for c, n in freq.most_common()[-5:]]
    freqs = box("MOST / LEAST COMMON CHARACTERS IN TRAINING LABELS", freq_lines)

    nb_epochs = notebook_n_epochs()
    if nb_epochs and nb_epochs > epochs:
        ta(box("!! MODEL IS OUT OF DATE", [
            f"your notebook says n_epochs = {nb_epochs}, but the dashboard's model was trained for {epochs}.",
            "after training finishes in the notebook, run:",
            "  python dashboard/export_model.py",
            "then refresh this page.",
        ]))
    ta("\n\n".join([banner, stats, accs, freqs]))

    heading("SAMPLE OF THE TRAINING IMAGES  ·  click one to open the file")
    if st.button("[ shuffle ]"):
        st.session_state.sample_seed = random.randint(0, 10**6)
    image_grid(random.Random(st.session_state.get("sample_seed", 0)).sample(train_files, 12))

    heading("WAS THIS IMAGE IN TRAINING?")
    q = st.text_input("type a label or file name, e.g. 111XM").strip().removesuffix(".jpg")
    if q:
        name = q + ".jpg"
        where = ("TRAIN" if name in set(train_files) else "VAL" if name in set(val_files)
                 else "TEST" if name in set(test_files) else None)
        if where and (DATA / name).exists():
            ta(f"> {q} -> {where} set")
            big_image(name)
        else:
            ta(f"> {q} -> not found in Data/")

    heading("CNN ARCHITECTURE  ·  read live from captcha_solver_main.ipynb")
    ta(cnn_src)
    printout = notebook_training_printout()
    saved_epochs = len(re.findall(r"Epoch \d+", printout or ""))
    if printout and saved_epochs == epochs:
        heading("TRAINING PRINTOUT  ·  read live from captcha_solver_main.ipynb")
        ta(printout)
    else:
        # the notebook file on disk is behind the model (not saved since training): rebuild from the export
        heading(f"TRAINING PRINTOUT  ·  {epochs} epochs, from the exported model")
        ta(rebuilt_printout(ckpt))


# ───────────────────────── page 2: 20-sample showdown ─────────────────────────
def showdown_files():
    return random.Random(SHOWDOWN_SEED).sample(sorted(test_files), N_SHOWDOWN)


def render_live(ph, lines, done, total, waiting=None):
    body = lines[-26:] + ([waiting] if waiting else [])
    head = f"PROGRESS [{bar(done, total, 40)}] {done}/{total}"
    ph.markdown(ta_html(head + "\n" + "─" * W + "\n" + "\n".join(body), "ta log"), unsafe_allow_html=True)


def run_showdown():
    files = showdown_files()
    ph = st.empty()
    lines, rows = [f"start   {datetime.now():%H:%M:%S} · {len(files)} test images · {CLAUDE_MODEL} · effort={effort}"], []
    for i, f in enumerate(files):
        truth = label(f)
        lines.append("")
        lines.append(f"[{i + 1:02}/{len(files)}] {f} " + "─" * (W - 20 - len(f)))
        cnn_guess, cnn_secs = cnn_predict(net, CHARS, DATA / f)
        lines.append(cnn_log_line(cnn_guess, cnn_secs, truth))
        render_live(ph, lines, i, len(files))

        log = []
        fut = executor().submit(claude_read, api_key, DATA / f, CHARS, effort, log)
        t0, k = time.perf_counter(), 0
        while not fut.done():
            render_live(ph, lines + claude_log_lines(list(log)), i, len(files),
                        f"   {SPIN[k % 4]}        CLAUDE  waiting for reply ... {time.perf_counter() - t0:4.1f}s")
            time.sleep(0.15)
            k += 1
        c = fut.result()
        lines += claude_log_lines(c["log"])
        lines.append(f"   RESULT  truth {truth} · CNN {cnn_guess} {mark(cnn_guess, truth)} · "
                     f"Claude {c['answer'] or c['status']} {mark(c['answer'], truth)}")
        render_live(ph, lines, i + 1, len(files))
        rows.append({"file": f, "truth": truth, "cnn": cnn_guess, "cnn_secs": cnn_secs,
                     "claude": c["answer"], "claude_secs": c["secs"],
                     "claude_status": c["status"], "served_by": c["served_by"],
                     "claude_log": [list(x) for x in c["log"]]})
    lines += ["", f"done    {datetime.now():%H:%M:%S} · saved to dashboard/results/showdown_20.json"]
    render_live(ph, lines, len(files), len(files))
    saved = {"run_at": datetime.now().isoformat(timespec="seconds"), "model": CLAUDE_MODEL,
             "effort": effort, "rows": rows, "process_log": lines}
    SHOWDOWN_FILE.parent.mkdir(exist_ok=True)
    SHOWDOWN_FILE.write_text(json.dumps(saved, indent=2))
    return saved


def page_showdown():
    ta(box(f"SHOWDOWN · CNN vs CLAUDE on the same {N_SHOWDOWN} test images", [
        f"{N_SHOWDOWN} images from the test split, picked with a fixed seed ({SHOWDOWN_SEED}),",
        "so every run uses the same ones. Neither model saw them during training.",
    ]))
    saved = json.loads(SHOWDOWN_FILE.read_text()) if SHOWDOWN_FILE.exists() else None
    if not api_key:
        ta("> add your Claude API key (sidebar) to run the showdown")
    if st.button(f"[ ▶ run showdown · {N_SHOWDOWN} claude calls ]", disabled=not api_key):
        heading("LIVE PROCESS LOG")
        saved = run_showdown()
    elif saved and saved.get("process_log"):
        heading("PROCESS LOG · last run")
        ta("\n".join(saved["process_log"]), "ta log")

    if not saved:
        return
    rows = saved["rows"]

    def summary(key, secs_key):
        whole = sum(r[key] == r["truth"] for r in rows)
        chars = sum(n_right(r[key], r["truth"]) for r in rows)
        avg = sum(r[secs_key] for r in rows) / len(rows)
        return whole, chars, avg

    cw, cc, ct = summary("cnn", "cnn_secs")
    lw, lc, lt = summary("claude", "claude_secs")
    refused = sum(r["claude_status"].startswith("refused") for r in rows)
    errors = sum(r["claude_status"] not in ("ok",) and not r["claude_status"].startswith("refused") for r in rows)
    fell_back = sum(r.get("served_by", saved["model"]) != saved["model"] for r in rows)
    n, nc = len(rows), len(rows) * 5

    heading(f"SCOREBOARD · {saved['run_at']} · {saved['model']} · effort {saved['effort']}")
    ta(box("RESULTS", [
        f"                 whole CAPTCHA       characters          avg time",
        f"CNN (yours)   {cw:>3}/{n}  {bar(cw, n, 10)}  {cc:>3}/{nc}  {bar(cc, nc, 10)}  {ct * 1000:8.1f} ms",
        f"Claude        {lw:>3}/{n}  {bar(lw, n, 10)}  {lc:>3}/{nc}  {bar(lc, nc, 10)}  {lt * 1000:8.0f} ms",
        "",
        f"winner (whole CAPTCHAs): {'CNN' if cw > lw else 'Claude' if lw > cw else 'tie'}",
        "",
        f"{saved['model']} declined, answered by fallback model .. {fell_back}",
        f"refused by every model ............................. {refused}",
        f"errors ............................................. {errors}",
    ]))

    heading("EVERY IMAGE  ·  click one to open the file")
    head = "".join(f"<th>{h}</th>" for h in
                   ["#", "image", "truth", "cnn", "", "claude", "", "claude time", "answered by"])
    body = ""
    for i, r in enumerate(rows, 1):
        cl = r["claude"] or r["claude_status"]
        body += (f"<tr><td>{i:02}</td><td class='img'>{img_link(r['file'])}</td><td>{esc(r['truth'])}</td>"
                 f"<td>{esc(r['cnn'])}</td><td>{mark(r['cnn'], r['truth'])} {n_right(r['cnn'], r['truth'])}/5</td>"
                 f"<td>{esc(cl)}</td><td>{mark(r['claude'], r['truth'])} {n_right(r['claude'], r['truth'])}/5</td>"
                 f"<td>{r['claude_secs']:.2f}s</td><td>{esc(r.get('served_by', ''))}</td></tr>")
    st.markdown(f"<table class='tt'><tr>{head}</tr>{body}</table>", unsafe_allow_html=True)

    def slips(key):
        c = Counter()
        for r in rows:
            if r[key]:
                for a, b in zip(r["truth"], r[key]):
                    if a != b:
                        c[f"{a}->{b}"] += 1
        return c

    def case_only(key):
        return sum(1 for r in rows if r[key] for a, b in zip(r["truth"], r[key])
                   if a != b and a.lower() == b.lower())

    def impossible(key):
        return sum(1 for r in rows if r[key] for b in r[key] if b not in CHARS)

    heading("WHERE EACH ONE SLIPPED  ·  truth -> guess")
    boxes = []
    for key, name in [("cnn", "CNN"), ("claude", "CLAUDE")]:
        sl = slips(key)
        lines = [f"{k:7} x{v}" for k, v in sl.most_common(10)] or ["no mistakes"]
        lines += ["", f"wrong case only (c->C) .... {case_only(key)}",
                  f"char not in alphabet ...... {impossible(key)}"]
        boxes.append(box(name, lines, min_width=36).split("\n"))
    h = max(len(b) for b in boxes)
    boxes = [b + [" " * len(b[0])] * (h - len(b)) for b in boxes]
    ta("\n".join(a + "   " + b for a, b in zip(*boxes)))

    heading("TALKING POINTS · who did better and why? (check them against your numbers)")
    points = [
        f"SPECIALIST VS GENERALIST. The CNN saw {len(train_files):,} images from this exact generator "
        "(same font, noise and spacing). Claude is a general vision model that has never been trained on this dataset.",
        f"THE CNN KNOWS THE RULES FOR FREE. Its output is always exactly 5 characters from the {len(CHARS)}-symbol "
        "alphabet. Claude was told the rules in the prompt but can still break them (see 'char not in alphabet').",
        "LOOK-ALIKE CHARACTERS. Check the slip tables for l/I/1, O/Q/D, S/5, Z/2 and case-only mistakes "
        "(c/C, s/S, v/V, w/W, x/X, z/Z). These are hard even for people.",
        "SPEED AND COST. The CNN answers in milliseconds on a laptop for free. Claude takes seconds and "
        "costs money per image.",
        f"REFUSALS. {fell_back} of {n} images were declined by {saved['model']} and only got an answer because "
        "Anthropic's server-side fallback re-ran them on an older Claude model; any image every model declines "
        "counts as wrong. Safety filters are a real limitation of using a general-purpose AI model for CAPTCHAs.",
    ]
    lines = []
    for p in points:
        for j, l in enumerate(wrap(p)):
            lines.append(("* " if j == 0 else "  ") + l)
        lines.append("")
    ta(box("NOTES", lines[:-1]))


# ───────────────────────── page 3: race ─────────────────────────
@st.fragment(run_every=0.4)
def race_live():
    race = st.session_state.get("race")
    if not race:
        return
    now = time.time() - race["start"]
    fut, log = race["future"], race["log"]
    if fut is None:
        claude = "not connected (no API key)"
    elif fut.done():
        claude = f"■ reply received in {fut.result()['secs']:.2f}s ...... answer locked in (hidden)"
    else:
        last = log[-1][1].split("·")[0].strip() if log else "starting"
        claude = f"{SPIN[int(now * 5) % 4]} {now:5.1f}s  {last} ... waiting"
    ta(box("LIVE", [
        f"CNN     ■ done in {race['cnn_secs'] * 1000:.1f} ms ............ answer locked in (hidden)",
        f"CLAUDE  {claude}",
        f"YOU     > {now:5.1f}s and counting",
    ], min_width=W - 4))


def page_race():
    ss = st.session_state
    ss.setdefault("score", {"CNN": 0, "Claude": 0, "You": 0})
    ss.setdefault("rounds", 0)
    ss.setdefault("race", None)
    ss.setdefault("last", None)

    ta(box("RACE · your CNN vs Claude vs you", [
        "A random test image appears. Claude starts reading it the same moment you do.",
        "+1 point for a correct answer, +1 bonus for the fastest correct answer.",
    ]))

    if st.button("[ 🚦 new round ]"):
        f = random.choice(test_files)
        guess, secs = cnn_predict(net, CHARS, DATA / f)
        log = []
        fut = executor().submit(claude_read, api_key, DATA / f, CHARS, effort, log) if api_key else None
        ss.race = {"file": f, "start": time.time(), "cnn": guess, "cnn_secs": secs, "future": fut, "log": log}
        ss.last = None

    race = ss.race
    if race:
        big_image(race["file"])
        race_live()
        with st.form("answer", clear_on_submit=True):
            ans = st.text_input("type the 5 characters (case-sensitive), then press Enter", max_chars=5)
            submitted = st.form_submit_button("[ submit ]")
        if submitted:
            you_secs = time.time() - race["start"]
            fut = race["future"]
            if fut is None:
                c = {"answer": None, "secs": float("nan"), "status": "not connected", "log": []}
            else:
                with st.spinner("waiting for Claude to finish…"):
                    c = fut.result()
            truth = label(race["file"])
            lanes = [("CNN", race["cnn"], race["cnn_secs"], "ok"),
                     ("Claude", c["answer"], c["secs"], c["status"]),
                     ("You", ans.strip(), you_secs, "ok")]
            winners = [l for l in lanes if l[1] == truth]
            fastest = min(winners, key=lambda l: l[2])[0] if winners else None
            for name, *_ in winners:
                ss.score[name] += 1
            if fastest:
                ss.score[fastest] += 1
            ss.rounds += 1
            ss.last = {"file": race["file"], "truth": truth, "lanes": lanes, "fastest": fastest,
                       "cnn_line": cnn_log_line(race["cnn"], race["cnn_secs"], truth),
                       "claude_log": claude_log_lines(c["log"])}
            ss.race = None
            st.rerun()

    if ss.last:
        last = ss.last
        slowest = max((l[2] for l in last["lanes"] if l[2] == l[2]), default=1) or 1
        lines = []
        for name, guess, secs, status in last["lanes"]:
            shown = guess or status
            t = "  n/a " if secs != secs else f"{secs:6.2f}s"
            chars_ok = f"{n_right(guess, last['truth'])}/5" if guess else "   "
            trophy = "  <- fastest correct (+1 bonus)" if name == last["fastest"] else ""
            lines.append(f"{name:7}|{bar(0 if secs != secs else secs, slowest, 24)}| {shown:<14} "
                         f"{mark(guess, last['truth'])} {chars_ok} {t}{trophy}")
        big_image(last["file"])
        ta(box(f"ROUND {ss.rounds} RESULTS · answer: {last['truth']}", lines))
        ta(box("WHAT HAPPENED BEHIND THE SCENES", [last["cnn_line"].strip()] +
               [l.strip() for l in last["claude_log"]]))

    if ss.rounds:
        top = max(ss.score.values()) or 1
        board = [f"{n:7} {bar(p, top, 20)} {p} pts" for n, p in
                 sorted(ss.score.items(), key=lambda kv: -kv[1])]
        ta(box(f"LEADERBOARD · {ss.rounds} round{'s' if ss.rounds > 1 else ''}", board))
        if st.button("[ reset scores ]"):
            ss.score = {"CNN": 0, "Claude": 0, "You": 0}
            ss.rounds, ss.last = 0, None
            st.rerun()


{"[1] DASHBOARD": page_dashboard, "[2] SHOWDOWN · 20 SAMPLES": page_showdown, "[3] RACE": page_race}[page]()
