import html
import os
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

try:
    from lime.lime_tabular import LimeTabularExplainer
    HAS_LIME = True
except Exception:
    HAS_LIME = False


SAMPLE_ROWS = 20000          # rows used to TRAIN the model (every row is still checked)
CHUNK_ROWS = 200000          # rows read at a time, so large files do not fill memory
MAX_SHOW = 5000              # rows shown in the Results table (download has all rows)
UPLOAD_DIR = "uploads"
MODEL_PATH = os.path.join("models", "last_model.joblib")
SINGLE_MIN_COVERAGE = 0.8    # ML check runs only if at least 80% of model features are given

BRUTE_PORTS = {21, 22, 23, 25, 110, 143, 389, 445, 3306, 3389, 5900}
SINGLE_SYN_MIN_PACKETS = 50
SINGLE_ICMP_MIN_PACKETS = 100
SINGLE_BYTES_LIMIT = 5_000_000

NORMAL_WORDS = {"normal", "benign", "safe", "0", "0.0", "false"}
LABEL_PRIORITY = ["attack_type", "attack_cat", "attack_category", "category",
                  "attack_label", "label", "labels", "class", "target", "attack"]
IDENT_TOKENS = {"ip", "ips", "addr", "address", "saddr", "daddr", "host", "hostname", "port",
                "sport", "dport", "srcport", "dstport", "id", "mac", "seq", "session",
                "stream", "time", "stime", "ltime", "date", "timestamp"}
LEAK_RE = re.compile(r"attack|label|class|categor|target")
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
SEVERITY_RANK = {"None": 0, "Low": 1, "Medium": 2, "High": 3, "Critical": 4}
SEVERITY_COLOR = {"Critical": "#ff4d6d", "High": "#ff9f1c", "Medium": "#ffd60a",
                  "Low": "#4cc9f0", "None": "#06d6a0"}

ALIASES = {
    "src_ip": ["src_ip", "srcip", "ip_src", "source_ip", "src_host", "ip_src_host", "saddr"],
    "dst_port": ["dst_port", "dstport", "destination_port", "dport", "tcp_dstport"],
    "protocol": ["protocol", "proto", "ip_proto", "protocol_type"],
    "packets": ["packets", "total_packets", "pkts", "packet_count", "total_fwd_packets"],
    "bytes": ["bytes", "total_bytes", "src_bytes", "byte_count", "total_length_of_fwd_packets"],
    "syn": ["syn_flag_count", "syn_count", "tcp_syn", "syn_flag", "syn"],
}


def E(sev, meaning, how, prevent):
    return {"sev": sev, "meaning": meaning, "how": how, "prevent": prevent}


KNOWN = {
    "Normal": E("None", "Normal traffic.", "Not applicable.", "No action needed."),
    "DDoS / flood": E(
        "High", "Flood of traffic that overloads a device or service.",
        "Many compromised or spoofed sources send large volumes of packets, often SYN requests, "
        "to one target until it can no longer serve real users.",
        "Now: rate-limit the flooding sources and block them at the firewall. "
        "Long term: enable SYN cookies, use upstream DDoS filtering and keep a capacity plan."),
    "Port scan": E(
        "Medium", "One source probes many ports to find open services.",
        "An attacker or scanning tool (such as Nmap) tries connections to many ports to learn which "
        "services are listening. It is usually the first step before an attack.",
        "Now: block or rate-limit the scanning source. Long term: close unused ports, keep internal "
        "services behind a firewall or VPN, and alert on one source contacting many ports."),
    "Brute force / password": E(
        "High", "Repeated login attempts to guess credentials.",
        "Automated tools try many username and password combinations against a login service such "
        "as SSH, RDP, FTP or a web form.",
        "Now: block the source and lock the targeted account. Long term: enforce strong passwords "
        "and MFA, lock accounts after failed attempts, and allow remote login only through a VPN."),
    "Data exfiltration": E(
        "Critical", "Unusually large transfer, possibly data theft.",
        "After getting access, an attacker copies sensitive data and sends it out, often as large "
        "or encrypted transfers to an external server.",
        "Now: isolate the host and block the destination. Long term: monitor outbound volumes, "
        "restrict outgoing connections, and encrypt and classify sensitive data."),
    "Unknown anomaly": E(
        "Medium", "Statistically unusual traffic that matches no known pattern.",
        "The values differ strongly from normal traffic in this data. It can be a new attack, a "
        "misconfigured device or a fault.",
        "Now: investigate the source and check device and server logs. Long term: keep the source "
        "under watch and add a rule once the cause is known."),
    "Unknown attack": E(
        "High", "Attack-like traffic whose type could not be determined.",
        "The model detects attack behaviour but is not confident which attack type it is.",
        "Now: block the source and capture the traffic for analysis. Long term: label more examples "
        "of this traffic so the model can name it."),
}

KINDS = [
    (("ransom",), E("Critical", "Malware that encrypts files and demands payment.",
                    "A user or device runs malicious software, often from a phishing email or an "
                    "unpatched service. It spreads to shared drives and encrypts the data.",
                    "Now: isolate the infected host and disconnect shared drives. Long term: keep "
                    "systems patched, filter email attachments, keep offline backups and test restores.")),
    (("backdoor", "trojan", "botnet"), E(
        "Critical", "Hidden access that lets an attacker control a device.",
        "Malware is installed, often through a malicious download or exploit, and opens a hidden "
        "channel back to the attacker.",
        "Now: isolate the device and review its outgoing connections. Long term: reinstall from a "
        "clean image, restrict outbound traffic to approved destinations and patch exposed services.")),
    (("mitm", "man-in", "man_in", "spoof"), E(
        "Critical", "An attacker secretly sits between two devices.",
        "The attacker poses as a legitimate device (for example through ARP spoofing), so traffic "
        "passes through them and can be read or changed.",
        "Now: isolate the affected devices. Long term: use encrypted protocols (TLS, VPN), enable "
        "dynamic ARP inspection and static ARP entries for critical hosts.")),
    (("exfil", "theft", "steal", "leak"), E(
        "Critical", "Large or unusual transfer, possibly data theft.",
        "After getting access, an attacker copies sensitive data and sends it out.",
        "Now: block the destination and isolate the host. Long term: monitor outbound volumes, "
        "restrict egress and encrypt sensitive data.")),
    (("vuln",), E(
        "Medium", "Automated search for known weaknesses.",
        "A scanner checks services for known vulnerabilities (old software versions, default "
        "settings) to find something it can exploit later.",
        "Now: block the scanning source. Long term: patch known vulnerabilities, remove default "
        "credentials and run regular internal scans.")),
    (("ddos", "dos", "flood"), E(
        "High", "Flood of traffic that overloads a device or service.",
        "Many sources send large volumes of traffic to one target until it can no longer serve "
        "real users.",
        "Now: rate-limit and block the flooding sources. Long term: enable SYN cookies, use upstream "
        "DDoS filtering and keep a capacity plan.")),
    (("brute", "password", "passwd", "credential"), E(
        "High", "Repeated login attempts to guess credentials.",
        "Automated tools try many username and password combinations against a login service.",
        "Now: block the source and lock the targeted account. Long term: enforce strong passwords, "
        "MFA and VPN-only remote login.")),
    (("sql", "inject"), E(
        "High", "Malicious commands sent through an input field.",
        "The attacker types database commands into a form or URL. If the application does not "
        "separate input from commands, the database runs them.",
        "Now: block the source and review database logs. Long term: use parameterised queries, "
        "validate input and limit database account permissions.")),
    (("upload",), E(
        "High", "Malicious file uploaded to a device or server.",
        "The attacker uploads a file (for example a web shell) that the server then runs or shares.",
        "Now: block the source and quarantine the file. Long term: check file types and content, "
        "store uploads outside the web root and scan them for malware.")),
    (("xss", "cross-site"), E(
        "Medium", "Malicious script injected into a web page.",
        "The attacker places a script in input that the site shows to other users, and the script "
        "runs in their browser.",
        "Now: block the source and clean the stored content. Long term: encode output, validate "
        "input, use a Content Security Policy and set HttpOnly cookies.")),
    (("scan", "recon", "port"), E(
        "Medium", "Probing to find open ports or services.",
        "A scanning tool contacts many ports or hosts to learn what is running, as preparation for an attack.",
        "Now: rate-limit and block the scanning source. Long term: close unused ports and alert on "
        "sweeps across many ports.")),
    (("finger",), E(
        "Medium", "Probing to learn which devices and software are running.",
        "The attacker sends requests that reveal device types, software versions and services, so "
        "they can choose the right exploit.",
        "Now: rate-limit the probing source. Long term: hide version banners and limit exposed services.")),
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&family=Inter:wght@400;600&display=swap');

#MainMenu, footer {visibility: hidden;}
html, body, [class*="css"] {font-family: 'Inter', sans-serif;}

.stApp {
    background:
        radial-gradient(circle at 15% 10%, rgba(0,255,224,.10), transparent 40%),
        radial-gradient(circle at 85% 20%, rgba(168,85,247,.14), transparent 45%),
        linear-gradient(135deg, #05070d 0%, #0b1020 50%, #05070d 100%);
    background-attachment: fixed;
}
.block-container {padding-top: 2.2rem; max-width: 1280px;}

.hero {
    position: relative; overflow: hidden;
    padding: 2.2rem 2.4rem; border-radius: 26px;
    background: linear-gradient(120deg, rgba(0,255,224,.12), rgba(168,85,247,.14));
    border: 1px solid rgba(0,255,224,.25);
    box-shadow: 0 0 40px rgba(0,255,224,.12), inset 0 0 40px rgba(168,85,247,.08);
    margin-bottom: 1.6rem;
}
.hero h1 {
    margin: 0; font-family: 'Orbitron', sans-serif; font-weight: 800;
    font-size: 2.6rem; letter-spacing: .08em;
    background: linear-gradient(90deg, #00ffe0, #7dd3fc, #c084fc);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}

.glass {
    padding: 1.2rem 1.3rem; border-radius: 20px;
    background: rgba(15,23,42,.55);
    border: 1px solid rgba(148,163,184,.18);
    backdrop-filter: blur(12px);
    box-shadow: 0 12px 40px rgba(0,0,0,.45);
    margin-top: .8rem;
}
.glass h4 {font-family: 'Orbitron', sans-serif; color: #7dd3fc; margin: 1rem 0 .3rem 0; font-size: .95rem;}
.glass p {color: #e2e8f0; margin: 0; line-height: 1.55;}
.badge {
    display: inline-block; padding: .25rem .75rem; border-radius: 999px;
    background: #1e293b; color: #f8fafc; font-size: .8rem; font-weight: 600;
    margin: 0 .4rem .4rem 0;
}
.card {
    padding: 1.1rem 1.2rem; border-radius: 18px;
    background: rgba(15,23,42,.6);
    border: 1px solid rgba(0,255,224,.18);
    box-shadow: 0 0 25px rgba(0,255,224,.08);
}
.card .label {color: #94a3b8; font-size: .75rem; text-transform: uppercase; letter-spacing: .12em;}
.card .value {font-family: 'Orbitron', sans-serif; font-size: 1.7rem; font-weight: 800; margin-top: .3rem;}

h1, h2, h3 {font-family: 'Orbitron', sans-serif !important; color: #e2e8f0 !important;}
h3 {letter-spacing: .05em; margin-top: 1.4rem;}

div[data-testid="stFileUploader"] section {
    background: rgba(15,23,42,.6) !important;
    border: 1px dashed rgba(0,255,224,.4) !important;
    border-radius: 18px !important;
}
textarea, div[data-baseweb="textarea"], div[data-baseweb="input"] {
    background: rgba(15,23,42,.6) !important;
    color: #e2e8f0 !important;
}
div[data-baseweb="textarea"], div[data-baseweb="input"] {
    border: 1px solid rgba(0,255,224,.25) !important;
    border-radius: 14px !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #00ffe0, #a855f7) !important;
    color: #05070d !important; font-weight: 800; border: none; border-radius: 14px;
    box-shadow: 0 0 22px rgba(0,255,224,.35);
    padding: .6rem 1.6rem;
}
.stDownloadButton > button {border-radius: 14px; border: 1px solid rgba(0,255,224,.4);}
div[data-testid="stDataFrame"] {border-radius: 16px; overflow: hidden;
    border: 1px solid rgba(148,163,184,.18);}
div[data-testid="stAlert"] {border-radius: 16px;}
</style>
"""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def norm(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def find_field(columns, key):
    normed = {norm(c): c for c in columns}
    for a in ALIASES[key]:
        if a in normed:
            return normed[a]
    for a in ALIASES[key]:
        if len(a) >= 6:
            for n, c in normed.items():
                if a in n:
                    return c
    return None


def find_label(df):
    normed = {norm(c): c for c in df.columns}
    for key in LABEL_PRIORITY:
        if key in normed and 2 <= df[normed[key]].nunique(dropna=True) <= 200:
            return normed[key]
    return None


def is_identifier(col):
    tokens = [t for t in re.split(r"[^a-z0-9]+", str(col).lower()) if t]
    return any(t in IDENT_TOKENS for t in tokens)


def valid_ip(value):
    """True only for a real, usable source address (not 0.x.x.x, loopback, multicast or text)."""
    s = str(value).strip()
    if not IP_RE.match(s):
        return False
    parts = [int(p) for p in s.split(".")]
    if any(p > 255 for p in parts):
        return False
    if parts[0] in (0, 127) or parts[0] >= 224 or s == "255.255.255.255":
        return False
    return True


def kb_for(name):
    if name in KNOWN:
        return KNOWN[name]
    low = str(name).lower()
    for keys, entry in KINDS:
        if any(k in low for k in keys):
            return entry
    return E("High", f"Attack type '{name}' found by the model.",
             "The traffic matches the behaviour the model learned for this attack type from the labelled data.",
             "Now: block the source IP and review the traffic. Long term: follow your team's response "
             "procedure for this attack and add a rule once the pattern is understood.")


def count_lines(path):
    total = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            total += block.count(b"\n")
    return max(total - 1, 1)


def cards(items):
    cols = st.columns(len(items))
    for col, (label, value, color) in zip(cols, items):
        col.markdown(
            f'<div class="card"><div class="label">{label}</div>'
            f'<div class="value" style="color:{color}">{html.escape(str(value))}</div></div>',
            unsafe_allow_html=True)


def style(df):
    def color(v):
        c = SEVERITY_COLOR.get(v)
        return f"color: {c}; font-weight: 700" if c else ""
    styler = df.style
    apply = getattr(styler, "map", None) or styler.applymap
    if "Severity" in df.columns:
        styler = apply(color, subset=["Severity"])
    return styler.hide(axis="index")


def explain_block(ml):
    if not ml:
        return ""
    name = html.escape(str(ml["class"]))
    out = [f'<h4>SHAP: FEATURES THAT PUSHED THE MODEL TOWARDS {name.upper()}</h4>']
    if ml["shap"]:
        items = []
        for feat, val, c in ml["shap"]:
            way = "towards" if c > 0 else "away from"
            items.append(f"{html.escape(feat)} = {val:.4g} ({way} {name}, impact {c:+.3f})")
        out.append("<p>" + "<br>".join(items) + "</p>")
    else:
        out.append(f"<p>{html.escape(ml['shap_note'] or 'No SHAP result.')}</p>")
    out.append("<h4>LIME: LOCAL RULES AROUND THIS ROW</h4>")
    if ml["lime"]:
        items = [f"{html.escape(text)} (weight {w:+.3f})" for text, w in ml["lime"]]
        out.append("<p>" + "<br>".join(items) + "</p>")
    else:
        out.append(f"<p>{html.escape(ml['lime_note'] or 'No LIME result.')}</p>")
    return "".join(out)


def explain_card(rec, ml=None):
    sev_color = SEVERITY_COLOR.get(rec["Severity"], "#e2e8f0")
    verdict_color = "#ff4d6d" if rec["Verdict"] == "ATTACK" else "#06d6a0"
    why = html.escape(str(rec["Why_Flagged"])) if str(rec["Why_Flagged"]).strip() not in ("", "-") \
        else "No specific reason recorded for this input."
    how = html.escape(str(rec["How_It_Happens"]))
    prevent = html.escape(str(rec["Prevention"]))
    st.markdown(
        '<div class="glass">'
        f'<span class="badge" style="background:{verdict_color}">{html.escape(str(rec["Verdict"]))}</span>'
        f'<span class="badge" style="background:{sev_color};color:#05070d">'
        f'Severity: {html.escape(str(rec["Severity"]))}</span>'
        f'<span class="badge">Type: {html.escape(str(rec["Attack_Type"]))}</span>'
        '<h4>HOW IT HAPPENS</h4>'
        f'<p>{how}</p>'
        '<h4>WHY THIS INPUT WAS FLAGGED</h4>'
        f'<p>{why}</p>'
        + explain_block(ml) +
        '<h4>HOW TO PREVENT IT (AUTO MITIGATION)</h4>'
        f'<p>{prevent}</p>'
        '</div>',
        unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Pass 1 over the file: whole-file counts, and a random training sample
# ---------------------------------------------------------------------------

def scan_file(path, bar):
    total = count_lines(path)
    keep = min(1.0, SAMPLE_ROWS * 1.05 / total)
    F = None
    pair_parts, byte_parts, sample_parts = [], [], []
    seen = 0

    for i, chunk in enumerate(pd.read_csv(path, chunksize=CHUNK_ROWS, low_memory=False)):
        if F is None:
            F = {k: find_field(chunk.columns, k) for k in ALIASES}
        seen += len(chunk)

        if F["src_ip"] and F["dst_port"]:
            pr = pd.DataFrame({
                "s": chunk[F["src_ip"]].astype(str).values,
                "p": pd.to_numeric(chunk[F["dst_port"]], errors="coerce").values,
            }).dropna()
            pair_parts.append(pr.groupby(["s", "p"]).size())
        if F["bytes"]:
            byte_parts.append(pd.to_numeric(chunk[F["bytes"]], errors="coerce").dropna().values)

        sample_parts.append(chunk.sample(frac=keep, random_state=i) if keep < 1 else chunk)
        bar.progress(min(seen / total, 1.0), text=f"Reading file: {seen:,} of {total:,} rows")

    if F is None:
        raise ValueError("The file is empty.")

    pairs = pd.concat(pair_parts).groupby(level=[0, 1]).sum() if pair_parts else None
    byte_thr = float(np.quantile(np.concatenate(byte_parts), 0.999)) if byte_parts else None

    sample = pd.concat(sample_parts, ignore_index=True)
    if len(sample) > SAMPLE_ROWS:
        sample = sample.sample(n=SAMPLE_ROWS, random_state=42).reset_index(drop=True)

    return {"sample": sample, "total": seen, "pairs": pairs, "byte_thr": byte_thr,
            "F": F, "label": find_label(sample)}


def prepare_rules(glob):
    """Precomputes the whole-file counts that the rule checks need."""
    F, pairs = glob["F"], glob["pairs"]
    R = {"F": F, "byte_thr": glob["byte_thr"], "pair_d": {}, "src_total": {}, "src_ports": {},
         "busy_thr": 0.0, "scan_thr": 0.0, "brute_thr": 0.0}
    if pairs is not None and F["src_ip"] and F["dst_port"]:
        src_total = pairs.groupby(level=0).sum()
        src_ports = pairs.groupby(level=0).size()
        R.update({
            "pair_d": pairs.to_dict(),
            "src_total": src_total.to_dict(),
            "src_ports": src_ports.to_dict(),
            "busy_thr": max(20.0, float(np.quantile(src_total.values, 0.95))),
            "scan_thr": max(20.0, float(np.quantile(src_ports.values, 0.95))),
            "brute_thr": max(30.0, float(np.quantile(pairs.values, 0.95))),
        })
    return R


# ---------------------------------------------------------------------------
# Rule checks (use whole-file counts from prepare_rules)
# ---------------------------------------------------------------------------

def rule_flags(df, R):
    F = R["F"]
    n = len(df)
    rtype = np.array([""] * n, dtype=object)
    why = [[] for _ in range(n)]

    def mark(i, label, text):
        if rtype[i] == "":
            rtype[i] = label
        why[i].append(text)

    if R["pair_d"] and F["src_ip"] and F["dst_port"]:
        pair_d, src_total, src_ports = R["pair_d"], R["src_total"], R["src_ports"]
        S = df[F["src_ip"]].astype(str).values
        P = pd.to_numeric(df[F["dst_port"]], errors="coerce").values
        has_flood = bool(F["syn"] and F["packets"])
        if has_flood:
            SYN = pd.to_numeric(df[F["syn"]], errors="coerce").fillna(0).values
            PK = pd.to_numeric(df[F["packets"]], errors="coerce").fillna(0).values

        for i in range(n):
            s, p = S[i], P[i]
            if np.isnan(p):
                continue
            if src_ports.get(s, 0) >= R["scan_thr"]:
                mark(i, "Port scan",
                     f"source {s} contacted {src_ports[s]} different destination ports in the file, "
                     f"which is far more than a normal client")
            count = pair_d.get((s, float(p)), 0)
            if int(p) in BRUTE_PORTS and count >= R["brute_thr"]:
                mark(i, "Brute force / password",
                     f"{count:,} connections from {s} to login port {int(p)} in the file")
            if has_flood and PK[i] > 0 and src_total.get(s, 0) >= R["busy_thr"]:
                ratio = SYN[i] / PK[i]
                if ratio >= 0.8:
                    mark(i, "DDoS / flood",
                         f"busy source ({src_total[s]:,} flows) where {ratio:.0%} of packets are SYN requests")

    if F["bytes"] and R["byte_thr"] is not None:
        B = pd.to_numeric(df[F["bytes"]], errors="coerce").fillna(0).values
        for i in np.where((B >= R["byte_thr"]) & (B > 0))[0]:
            mark(i, "Data exfiltration",
                 f"{B[i]:,.0f} bytes in one flow, above the file's 99.9th percentile "
                 f"({R['byte_thr']:,.0f} bytes)")
    return rtype, why


# ---------------------------------------------------------------------------
# Machine learning (used when the file has a label column)
# ---------------------------------------------------------------------------

def clean_labels(series):
    num = pd.to_numeric(series, errors="coerce")
    if num.notna().all() and set(num.unique()) <= {0, 1}:
        return np.where(num == 0, "Normal", "Attack").astype(object)
    text = series.astype(str).str.strip()
    text = text.where(~text.str.lower().str.startswith("ddos"), "DDoS")
    normal = text.str.lower().isin(NORMAL_WORDS).values
    return np.where(normal, "Normal", text.values).astype(object)


def make_spec(df, label_col):
    """Decides how each feature column is turned into numbers (learned from the training data)."""
    spec = {}
    for c in df.columns:
        if c == label_col or LEAK_RE.search(norm(c)) or is_identifier(c):
            continue
        s = df[c]
        if s.nunique(dropna=True) < 2:
            continue
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().mean() >= 0.9:
            spec[c] = ("num", float(num.median()) if num.notna().any() else 0.0)
        elif s.nunique(dropna=True) <= 200:
            cats = sorted(s.dropna().astype(str).unique())
            spec[c] = ("cat", {v: float(i) for i, v in enumerate(cats)})
    return spec


def encode(df, spec):
    out = {}
    for c, (kind, val) in spec.items():
        if c not in df.columns:
            out[c] = np.full(len(df), val if kind == "num" else -1.0)
        elif kind == "num":
            out[c] = (pd.to_numeric(df[c], errors="coerce")
                      .replace([np.inf, -np.inf], np.nan).fillna(val).astype(float).values)
        else:
            out[c] = df[c].astype(str).map(val).fillna(-1.0).values
    return pd.DataFrame(out, index=df.index, columns=list(spec.keys()))


TOP_FEATURES = 25          # features kept for the final model (lighter and faster)


def train_model(sample, label_col):
    names = clean_labels(sample[label_col])
    if "Normal" not in set(names) or len(set(names)) < 2:
        raise ValueError("The label column needs normal rows and at least one attack type.")
    spec = make_spec(sample, label_col)
    if not spec:
        raise ValueError("No usable feature columns were found in this file.")
    X = encode(sample, spec)

    strat = names if pd.Series(names).value_counts().min() >= 2 else None
    Xtr, Xte, ytr, yte = train_test_split(X, names, test_size=0.2, random_state=42, stratify=strat)

    # Step 1: rank features with a small forest and keep the strongest ones
    ranker = RandomForestClassifier(n_estimators=50, max_depth=12, n_jobs=-1,
                                    random_state=42, class_weight="balanced_subsample")
    ranker.fit(Xtr, ytr)
    top = pd.Series(ranker.feature_importances_, index=X.columns).nlargest(TOP_FEATURES).index.tolist()
    spec = {c: spec[c] for c in top}
    X, Xtr, Xte = X[top], Xtr[top], Xte[top]

    # Step 2: the final lightweight model
    clf = RandomForestClassifier(n_estimators=60, max_depth=14, min_samples_leaf=5,
                                 n_jobs=-1, random_state=42, class_weight="balanced_subsample")
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)

    t_att = yte != "Normal"
    p_att = pred != "Normal"
    metrics = {
        "held-out rows": int(len(yte)),
        "attack vs safe accuracy": round(float(accuracy_score(t_att, p_att)), 4),
        "attack vs safe F1": round(float(f1_score(t_att, p_att, zero_division=0)), 4),
    }
    if t_att.any():
        metrics["attack type accuracy"] = round(float(accuracy_score(yte[t_att], pred[t_att])), 4)
        metrics["attack type macro F1"] = round(float(
            f1_score(yte[t_att], pred[t_att], average="macro", zero_division=0)), 4)
    metrics["features used"] = len(top)

    normal_rows = Xtr[ytr == "Normal"]
    med = normal_rows.median() if len(normal_rows) else Xtr.median()
    attack_rows = Xtr[ytr != "Normal"]
    cls_med = Xtr.groupby(ytr).median()
    cls_med.loc["Attack"] = attack_rows.median() if len(attack_rows) else med
    cls_med = cls_med.reindex(columns=X.columns).fillna(med)
    sd = Xtr.std().replace(0, 1).fillna(1)
    return {"clf": clf, "spec": spec, "med": med, "cls_med": cls_med, "sd": sd,
            "metrics": metrics, "label": label_col,
            "background": Xtr.sample(min(300, len(Xtr)), random_state=42)}


def ml_predict(model, df):
    """Returns (names, notes) for every row. Names: Normal, an attack type, or Unknown attack."""
    X = encode(df, model["spec"])
    proba = model["clf"].predict_proba(X)
    classes = list(model["clf"].classes_)

    p_norm = proba[:, classes.index("Normal")] if "Normal" in classes else np.zeros(len(df))
    p_att = 1 - p_norm
    att_idx = [k for k, c in enumerate(classes) if c != "Normal"]
    att_probs = proba[:, att_idx] if att_idx else np.zeros((len(df), 1))
    best = att_probs.argmax(axis=1)
    best_name = np.array([classes[att_idx[b]] if att_idx else "Attack" for b in best], dtype=object)
    share = att_probs.max(axis=1) / np.maximum(att_probs.sum(axis=1), 1e-9)
    floor = min(0.4, 2.0 / max(len(att_idx), 1))

    names = np.where(p_att < 0.5, "Normal",
                     np.where(share >= floor, best_name, "Unknown attack")).astype(object)
    notes = [""] * len(df)
    for i in np.where(names != "Normal")[0]:
        notes[i] = (f"ML model says {names[i]} (attack probability {p_att[i]:.0%}). "
                    "Open the row's explanation for the SHAP and LIME reasons.")
    return names, notes


def _pick_class(clf, proba):
    """The attack class the model leans towards (used for the explanation)."""
    classes = list(clf.classes_)
    att = [k for k, c in enumerate(classes) if c != "Normal"]
    if not att:
        k = int(np.argmax(proba))
        return classes[k], k
    best = max(att, key=lambda k: proba[k])
    return classes[best], best


def explain_ml(model, df_row, top_k=5):
    """SHAP and LIME reasons for one row (the first row of df_row)."""
    out = {"class": "", "shap": [], "lime": [], "shap_note": "", "lime_note": ""}
    X = encode(df_row.iloc[:1], model["spec"]).reset_index(drop=True)
    clf = model["clf"]
    cols = list(X.columns)
    proba = clf.predict_proba(X)[0]
    name, cidx = _pick_class(clf, proba)
    out["class"] = name

    if HAS_SHAP:
        try:
            sv = shap.TreeExplainer(clf).shap_values(X)
            if isinstance(sv, list):              # older shap: one array per class
                vals = np.asarray(sv[cidx])[0]
            else:
                arr = np.asarray(sv)
                vals = arr[0, :, cidx] if arr.ndim == 3 else arr[0]
            order = np.argsort(-np.abs(vals))[:top_k]
            out["shap"] = [(cols[j], float(X.iloc[0, j]), float(vals[j])) for j in order]
        except Exception as err:
            out["shap_note"] = f"SHAP could not run on this row: {err}"
    else:
        out["shap_note"] = "SHAP is not installed. Run: pip install shap"

    if HAS_LIME:
        bg = model.get("background")
        if bg is None:
            out["lime_note"] = "LIME needs the training sample. Train the model again to enable it."
        else:
            try:
                explainer = LimeTabularExplainer(
                    bg.reindex(columns=cols).values, feature_names=cols,
                    class_names=list(clf.classes_), mode="classification",
                    discretize_continuous=True, random_state=42)
                exp = explainer.explain_instance(
                    X.values[0], lambda z: clf.predict_proba(pd.DataFrame(z, columns=cols)),
                    num_features=top_k, labels=(cidx,), num_samples=1000)
                out["lime"] = exp.as_list(label=cidx)
            except Exception as err:
                out["lime_note"] = f"LIME could not run on this row: {err}"
    else:
        out["lime_note"] = "LIME is not installed. Run: pip install lime"
    return out


def read_row(path, row_no):
    """Reads one data row (1-based, as shown in the Results table) from the saved upload."""
    return pd.read_csv(path, skiprows=lambda i: i not in (0, row_no), low_memory=False)


def fit_anomaly(sample):
    """Used only when the file has no label column."""
    num = sample.select_dtypes(include="number")
    num = num.loc[:, num.nunique() > 1]
    if num.shape[1] == 0 or len(sample) < 50:
        return None
    med = num.median()
    X = num.replace([np.inf, -np.inf], np.nan).fillna(med).fillna(0)
    iso = IsolationForest(n_estimators=100, max_samples=min(2000, len(X)),
                          contamination=0.01, random_state=42, n_jobs=-1)
    iso.fit(X)
    return {"iso": iso, "cols": list(num.columns), "med": med}


def anomaly_predict(am, df):
    X = df.reindex(columns=am["cols"]).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(am["med"]).fillna(0)
    flags = am["iso"].predict(X) == -1
    score = -am["iso"].score_samples(X)
    return flags, score


def save_model(model, source_name):
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({**model, "source": source_name}, MODEL_PATH, compress=3)


@st.cache_resource(show_spinner=False)
def load_saved_model(path, stamp):
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Decision logic shared by both modes
# ---------------------------------------------------------------------------

def decide(rule_t, rule_why, ml_t, ml_expl, anomaly, anom_score):
    """Combines the three detectors. Returns None for SAFE, or the details of the attack."""
    ml_attack = ml_t not in ("", "Normal")
    if rule_t:
        t = rule_t
        method = "Rule + ML" if ml_attack else "Rule"
    elif ml_attack:
        t, method = ml_t, "ML"
    elif anomaly:
        t, method = "Unknown anomaly", "Anomaly"
    else:
        return None

    e = kb_for(t)
    parts = list(rule_why) if rule_t else []
    if ml_attack and ml_expl:
        parts.append(ml_expl)
    if anomaly and not rule_t:
        parts.append(f"the values are unusual compared with the rest of this data (anomaly score {anom_score:.3f})")
    return {"Attack_Type": t, "Method": method, "Severity": e["sev"], "Meaning": e["meaning"],
            "How": e["how"], "Prevent": e["prevent"], "Why": " | ".join(p for p in parts if p)}


def finish(row_no, source, d):
    if d is None:
        return {"Row": row_no, "Verdict": "SAFE", "Attack_Type": "Normal", "Severity": "None",
                "Detection_Method": "-", "Meaning": "Normal traffic.",
                "How_It_Happens": "-", "Why_Flagged": "-",
                "Prevention": "No action needed.", "Source_IP": source}
    return {"Row": row_no, "Verdict": "ATTACK", "Attack_Type": d["Attack_Type"],
            "Severity": d["Severity"], "Detection_Method": d["Method"], "Meaning": d["Meaning"],
            "How_It_Happens": d["How"], "Why_Flagged": d["Why"], "Prevention": d["Prevent"],
            "Source_IP": source}


def analyse_chunk(df, offset, R, model, am):
    """Checks one chunk of the file. offset = number of rows before this chunk."""
    n = len(df)
    rtype, rwhy = rule_flags(df, R)

    if model is not None:
        ml_pred, ml_expl = ml_predict(model, df)
    else:
        ml_pred, ml_expl = np.array(["Normal"] * n, dtype=object), [""] * n

    anomaly = np.zeros(n, dtype=bool)
    score = np.zeros(n)
    if model is None and am is not None:
        flags, score = anomaly_predict(am, df)
        anomaly = flags & (rtype == "")

    src_col = R["F"]["src_ip"]
    S = df[src_col].astype(str).values if src_col else np.array(["unknown"] * n)

    rows = []
    for i in range(n):
        d = decide(rtype[i], rwhy[i], ml_pred[i], ml_expl[i], bool(anomaly[i]), float(score[i]))
        rows.append(finish(offset + i + 1, S[i], d))
    return pd.DataFrame(rows)


def analyse_whole_file(path, glob, model, am, bar):
    """Pass 2: checks every row of the file, reading it in chunks."""
    R = prepare_rules(glob)
    parts = []
    offset = 0
    total = glob["total"]
    for chunk in pd.read_csv(path, chunksize=CHUNK_ROWS, low_memory=False):
        chunk = chunk.reset_index(drop=True)
        parts.append(analyse_chunk(chunk, offset, R, model, am))
        offset += len(chunk)
        bar.progress(min(offset / total, 1.0), text=f"Checking rows: {offset:,} of {total:,}")
    return pd.concat(parts, ignore_index=True)


def single_rules(rec, F):
    """Rules that can be checked from one record (no need for other records)."""
    def val(key):
        if not F[key]:
            return None
        v = pd.to_numeric(rec[F[key]], errors="coerce").iloc[0]
        return None if pd.isna(v) else float(v)

    pk, syn, by = val("packets"), val("syn"), val("bytes")
    proto = str(rec[F["protocol"]].iloc[0]).lower() if F["protocol"] else ""
    t, why = "", []
    if pk and syn is not None and pk >= SINGLE_SYN_MIN_PACKETS and syn / pk >= 0.8:
        t = "DDoS / flood"
        why.append(f"{syn:.0f} of {pk:.0f} packets are SYN requests ({syn / pk:.0%}), "
                   f"the pattern of a SYN flood")
    if proto in ("icmp", "1", "1.0") and pk and pk >= SINGLE_ICMP_MIN_PACKETS:
        t = t or "DDoS / flood"
        why.append(f"{pk:.0f} ICMP packets in one record, the pattern of an ICMP flood")
    if by and by >= SINGLE_BYTES_LIMIT:
        t = t or "Data exfiltration"
        why.append(f"{by:,.0f} bytes in one record, far above a typical single transfer")
    return t, why


def analyse_single(rec, model):
    """Checks one typed record. Returns (result_row, note)."""
    rec = rec.reset_index(drop=True)
    F = {k: find_field(rec.columns, k) for k in ALIASES}
    rule_t, rule_w = single_rules(rec, F)

    note = ""
    ml_pred, ml_expl = np.array(["Normal"], dtype=object), [""]
    if model is not None:
        needed = list(model["spec"].keys())
        given = [c for c in needed if c in rec.columns]
        ml_pred, ml_expl = ml_predict(model, rec)      # missing fields get typical values
        if len(given) < len(needed):
            note = (f"Only {len(given)} of {len(needed)} model features were given. The missing ones "
                    f"were filled with typical values, so the ML verdict is less certain. "
                    f"Add more fields for a stronger check.")
    else:
        note = "No trained model yet, so only the rules were used. Upload a labelled dataset to train one."

    d = decide(rule_t, rule_w, ml_pred[0], ml_expl[0], False, 0.0)
    src = rec[F["src_ip"]].astype(str).iloc[0] if F["src_ip"] else "unknown"
    return finish(1, src, d), note


def build_plan(result):
    """Auto mitigation: one line per valid source address."""
    cols = ["Source_IP", "Attacks", "Worst_Severity", "Attack_Types", "Mitigation"]
    att = result[result["Verdict"] == "ATTACK"]
    rows = []
    for src, g in att.groupby("Source_IP"):
        if not valid_ip(src):
            continue
        worst = max(g["Severity"], key=lambda s: SEVERITY_RANK.get(s, 0))
        rows.append({"Source_IP": src, "Attacks": len(g), "Worst_Severity": worst,
                     "Attack_Types": ", ".join(sorted(set(g["Attack_Type"]))),
                     "Mitigation": " | ".join(sorted(set(g["Prevention"])))})
    plan = pd.DataFrame(rows, columns=cols).sort_values("Attacks", ascending=False)
    skipped = int(sum(1 for s in att["Source_IP"] if not valid_ip(s)))
    return plan, skipped


# ---------------------------------------------------------------------------
# Dataset tab
# ---------------------------------------------------------------------------

def show_dataset_results(run):
    result, plan, skipped = run["result"], run["plan"], run["skipped"]
    attacks = result[result["Verdict"] == "ATTACK"]
    n_att = len(attacks)

    st.markdown("### Summary")
    cards([
        ("Rows in file", f"{run['total']:,}", "#e2e8f0"),
        ("Rows checked", f"{len(result):,}", "#e2e8f0"),
        ("Attacks", f"{n_att:,}", "#ff9f1c"),
        ("Safe", f"{len(result) - n_att:,}", "#06d6a0"),
        ("Critical", f"{int((result['Severity'] == 'Critical').sum()):,}", "#ff4d6d"),
    ])
    st.caption("Every row of the file was checked.")

    if run["label"]:
        st.success(f"Attack types come from the label column '{run['label']}'.")
    else:
        if run["note"]:
            st.warning(run["note"])
        st.info("No usable label column, so attack types come from rule checks and anomaly detection. "
                "Attacks matching neither appear as 'Unknown anomaly'.")

    if n_att:
        l, r = st.columns(2)
        with l:
            st.markdown("**Attack types**")
            st.bar_chart(attacks["Attack_Type"].value_counts())
        with r:
            st.markdown("**Severity**")
            st.bar_chart(attacks["Severity"].value_counts())

    st.markdown("### Results")
    only_attacks = st.checkbox("Show attacks only", value=True, key="only_attacks")
    view = attacks if only_attacks else result
    cols_show = ["Row", "Verdict", "Attack_Type", "Severity"]
    st.dataframe(style(view[cols_show].head(MAX_SHOW)), use_container_width=True)
    if len(view) > MAX_SHOW:
        st.caption(f"Showing the first {MAX_SHOW:,} of {len(view):,} rows. "
                   "The download below has all of them.")
    st.download_button("Download full results (CSV)", result.to_csv(index=False),
                       "ids_results.csv", "text/csv")

    st.markdown("### Explain a row")
    if n_att == 0:
        st.success("No attacks found in the file.")
    else:
        first_att = int(attacks["Row"].iloc[0])
        row_no = int(st.number_input("Type a row number from the Results table",
                                     min_value=int(result["Row"].min()),
                                     max_value=int(result["Row"].max()),
                                     value=first_att, step=1, key="row_pick"))
        rec = result.loc[result["Row"] == row_no].iloc[0]
        if rec["Verdict"] == "ATTACK":
            ml = None
            if run.get("model") is not None:
                with st.spinner("Computing SHAP and LIME for this row..."):
                    ml = explain_ml(run["model"], read_row(run["path"], row_no))
            else:
                st.caption("SHAP and LIME need a trained model. Upload a dataset with a label column.")
            explain_card(rec, ml)
        else:
            st.success(f"Row {row_no} is SAFE. Type the number of an attack row to see its explanation.")

    st.markdown("### Auto mitigation (by source)")
    if plan.empty:
        st.success("No mitigation needed for a valid source address.")
    else:
        st.dataframe(style(plan.head(MAX_SHOW)), use_container_width=True)
    if skipped:
        st.caption(f"{skipped:,} attack rows have no valid source address (such as 0.0.0.0) "
                   "and are not listed here.")


def dataset_tab():
    uploaded = st.file_uploader("Upload network traffic CSV", type=["csv"], key="data_csv")
    if uploaded is None:
        st.info("Upload a dataset CSV to check every row.")
        return
    key = ("upload", uploaded.name, uploaded.size)

    if st.button("Run analysis", type="primary", key="run_data"):
        try:
            with st.status("Analysing dataset...", expanded=True) as status:
                os.makedirs(UPLOAD_DIR, exist_ok=True)
                path = os.path.join(UPLOAD_DIR, uploaded.name)
                if not os.path.exists(path) or os.path.getsize(path) != uploaded.size:
                    status.write("Saving the file...")
                    with open(path, "wb") as f:
                        f.write(uploaded.getbuffer())

                status.write("Reading the whole file (step 1 of 2).")
                bar = st.progress(0.0, text="Starting...")
                glob = scan_file(path, bar)
                bar.empty()

                model, note = None, None
                am = None
                sample = glob["sample"]
                if glob["label"]:
                    status.write(f"Label column '{glob['label']}' found: training the model on "
                                 f"{len(sample):,} sampled rows.")
                    try:
                        model = train_model(sample, glob["label"])
                        save_model(model, uploaded.name)
                    except ValueError as err:
                        note = str(err)
                if model is None:
                    am = fit_anomaly(sample)

                status.write("Checking every row (step 2 of 2).")
                bar2 = st.progress(0.0, text="Starting...")
                result = analyse_whole_file(path, glob, model, am, bar2)
                bar2.empty()

                plan, skipped = build_plan(result)
                status.update(label="Analysis complete", state="complete", expanded=False)

            st.session_state["run"] = {
                "key": key, "total": glob["total"],
                "label": glob["label"] if model else None,
                "note": note, "result": result, "plan": plan, "skipped": skipped,
                "model": model, "path": path,
            }
        except Exception as err:
            st.error(f"Could not analyse this file: {err}")
            return

    run = st.session_state.get("run")
    if not run or run["key"] != key:
        st.info("Click **Run analysis** to scan this file.")
        return
    show_dataset_results(run)


# ---------------------------------------------------------------------------
# Single input tab (typed fields only)
# ---------------------------------------------------------------------------

def parse_fields(text):
    fields = {}
    for line in text.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            if k.strip():
                fields[k.strip()] = v.strip()
    return fields


def single_tab():
    st.markdown("Check one input, for example one client request or one traffic record. "
                "Type its fields below, one per line as `name: value`.")

    model = None
    if os.path.exists(MODEL_PATH):
        model = load_saved_model(MODEL_PATH, os.path.getmtime(MODEL_PATH))

    typed = st.text_area("Type the fields, one per line as  name: value", height=200,
                         key="single_text",
                         placeholder="ip.src_host: 10.0.0.5\nproto: tcp\npackets: 400\n"
                                     "syn_flag_count: 380\nbytes: 25000")

    if st.button("Check this input", type="primary", key="check_single"):
        fields = parse_fields(typed)
        if not fields:
            st.error("Type at least one line in the form  name: value  and try again.")
        else:
            try:
                with st.spinner("Checking the input..."):
                    rec = pd.DataFrame([fields])
                    result, note = analyse_single(rec, model)
                st.session_state["single"] = {"row": result, "fields": rec, "note": note}
            except Exception as err:
                st.error(f"Could not check this input: {err}")

    res = st.session_state.get("single")
    if not res:
        return
    if res.get("note"):
        st.warning(res["note"])
    row = res["row"]
    st.markdown("### Result")
    verdict_color = "#ff4d6d" if row["Verdict"] == "ATTACK" else "#06d6a0"
    cards([
        ("Verdict", row["Verdict"], verdict_color),
        ("Attack type", row["Attack_Type"], "#e2e8f0"),
        ("Severity", row["Severity"], SEVERITY_COLOR.get(row["Severity"], "#e2e8f0")),
    ])
    ml = None
    if row["Verdict"] == "ATTACK" and model is not None:
        with st.spinner("Computing SHAP and LIME..."):
            ml = explain_ml(model, res["fields"])
    explain_card(row, ml)
    with st.expander("Fields checked"):
        st.dataframe(res["fields"], hide_index=True, use_container_width=True)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    st.set_page_config(page_title="IDS | Intrusion Detection System", page_icon="🛡️", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>INTRUSION DETECTION SYSTEM</h1></div>', unsafe_allow_html=True)

    tab_data, tab_single = st.tabs(["Dataset analysis", "Single input check"])
    with tab_data:
        dataset_tab()
    with tab_single:
        single_tab()
