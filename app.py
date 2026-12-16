import re
import streamlit as st
import pandas as pd
import joblib
import ijson
import base64
import requests
import torch
import os
import glob
import hashlib
import html
from datetime import datetime, timezone
from transformers import DistilBertModel, DistilBertTokenizer
from difflib import SequenceMatcher
from transformers import AutoModel, AutoTokenizer
from email import policy
from email.parser import BytesParser
import mimetypes
from html.parser import HTMLParser
from email.utils import parseaddr, parsedate_to_datetime

APP_DIR = os.path.dirname(os.path.abspath(__file__))

def assemble_weights(model_dir: str = APP_DIR, out_filename: str = "model.safetensors") -> str:
    out_path = os.path.join(model_dir, out_filename)
    part_paths = sorted(
        glob.glob(os.path.join(model_dir, f"{out_filename}.part*")),
        key=lambda p: int(p.rsplit(".part", 1)[-1])
    )

    if part_paths:
        expected_size = sum(os.path.getsize(p) for p in part_paths)
        if not os.path.exists(out_path) or os.path.getsize(out_path) != expected_size:
            temp_path = out_path + ".tmp"
            with open(temp_path, "wb") as out:
                for p in part_paths:
                    with open(p, "rb") as inp:
                        while True:
                            buf = inp.read(1024 * 1024 * 8)
                            if not buf:
                                break
                            out.write(buf)
            os.replace(temp_path, out_path)

    if not os.path.exists(out_path):
        raise FileNotFoundError(f"Missing {out_path} and no split part files found in {model_dir}.")

    return out_path

@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(APP_DIR, "phishing_ensemble_model.pkl"))
    selector = joblib.load(os.path.join(APP_DIR, "selector.pkl"))
    selector_mi = joblib.load(os.path.join(APP_DIR, "selector_mi.pkl"))
    all_cols = pd.Index(pd.read_csv(os.path.join(APP_DIR, "x_columns_only.csv"))["feature"])

    assemble_weights(APP_DIR, "model.safetensors")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(APP_DIR)
    ft_model = AutoModel.from_pretrained(APP_DIR).to(device)
    ft_model.eval()

    return model, selector, selector_mi, all_cols, tokenizer, ft_model, device

model, selector, selector_mi, all_cols, tokenizer, ft_model, device = load_artifacts()

def classify_email(subject, email_body, contains_attachment, attachment_type, day_of_week, hour, device_type, email_client):
    # Calculate text metrics dynamically
    email_length = len(subject) + len(email_body)
    word_count = len((subject + " " + email_body).split())
    reading_time_minutes = word_count / 200.0
    num_links = len(re.findall(r'https?://[^\s]+|www\.[^\s]+', email_body))
    num_special_characters = sum(1 for c in (subject + email_body) if not c.isalnum() and not c.isspace())
    num_uppercase_words = sum(1 for w in (subject + email_body).split() if w.isupper())
    contains_link = 1 if num_links > 0 else 0

    sample = {
        'subject': subject, 'email_body': email_body,
        'contains_link': contains_link, 'contains_attachment': 1 if contains_attachment else 0,
        'attachment_type': attachment_type, 'email_length': email_length,
        'word_count': word_count, 'reading_time_minutes': reading_time_minutes,
        'num_links': num_links, 'num_special_characters': num_special_characters,
        'num_uppercase_words': num_uppercase_words, 'day_of_week': day_of_week,
        'hour': hour, 'device_type': device_type, 'email_client': email_client
    }

    df_s = pd.get_dummies(pd.DataFrame([sample]), drop_first=True)
    tabular_cols = [c for c in all_cols if not c.startswith(("bert_", "ft_bert_"))]
    df_s = df_s.reindex(columns=tabular_cols, fill_value=0)

    text = [(subject + " " + email_body).strip()]
    inputs = tokenizer(
        text, padding=True, truncation=True, max_length=256, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        b_emb = ft_model(**inputs).last_hidden_state[:, 0, :].cpu().numpy()

    b_df = pd.DataFrame(b_emb, columns=[f"ft_bert_{i}" for i in range(b_emb.shape[1])])

    X_raw_combined = pd.concat([df_s.reset_index(drop=True), b_df], axis=1)

    if hasattr(selector, "feature_names_in_"):
        X_raw_combined = X_raw_combined.reindex(
            columns=list(selector.feature_names_in_), fill_value=0
        )
    else:
        X_raw_combined = X_raw_combined.reindex(columns=all_cols, fill_value=0)

    X_var_filtered = selector.transform(X_raw_combined)
    X_sample = selector_mi.transform(X_var_filtered)

    probs = model.predict_proba(X_sample)[0]
    return probs[1]

def check_virustotal_links(urls):
    """Returns (confirmed_malicious, had_error).
    Only flags when at least MIN_MALICIOUS_ENGINES engines say 'malicious'.
    404 (URL never seen) is not an error and not a detection."""
    try:
        headers = {"x-apikey": st.secrets["VIRUSTOTAL_API_KEY"]}
    except Exception:
        return False, True            # no key found -> show the warning instead of crashing
    had_error = False

    for url in urls:
        url_id = base64.urlsafe_b64encode(url.encode()).decode().rstrip("=")
        endpoint = f"https://www.virustotal.com/api/v3/urls/{url_id}"
        try:
            response = requests.get(endpoint, headers=headers, timeout=5)
        except Exception:
            had_error = True
            continue

        if response.status_code == 200:
            stats = (response.json().get("data", {})
                     .get("attributes", {}).get("last_analysis_stats", {}))
            if stats.get("malicious", 0) >= MIN_MALICIOUS_ENGINES:
                return True, had_error
        elif response.status_code != 404:
            had_error = True          # rate limit, bad key, server error

    return False, had_error

MIN_MALICIOUS_ENGINES = 2   # set to 1 while testing, raise later to cut false positives
DOMAIN_RE = re.compile(r"^(?=.{4,253}$)([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")

def normalize_domain(raw: str):
    d = raw.strip().lower()
    if "@" in d:
        d = d.split("@")[-1]
    d = d.removeprefix("https://").removeprefix("http://").split("/")[0]
    return d if DOMAIN_RE.match(d) else None      # None = not a valid domain

@st.cache_data(ttl=3600, show_spinner=False)
def _vt_domain_lookup(domain: str):
    resp = requests.get(
        f"https://www.virustotal.com/api/v3/domains/{domain}",
        headers={"x-apikey": st.secrets["VIRUSTOTAL_API_KEY"]},
        timeout=5,
    )
    if resp.status_code == 200:
        attrs = resp.json().get("data", {}).get("attributes", {})
        return attrs.get("last_analysis_stats", {})
    if resp.status_code == 404:
        return {}                                  # VirusTotal has never seen it
    raise RuntimeError(f"VirusTotal returned {resp.status_code}")

def check_virustotal_domain(domain: str):
    """Returns (number of engines that flagged it, had_error)."""
    try:
        stats = _vt_domain_lookup(domain)
    except Exception:
        return 0, True
    return stats.get("malicious", 0), False

MAX_HASH_LOOKUPS = 3   # free VirusTotal keys allow about 4 requests a minute

@st.cache_data(ttl=3600, show_spinner=False)
def _vt_file_lookup(sha256: str):
    """Looks a file up by its hash only. The file itself is never uploaded."""
    resp = requests.get(
        f"https://www.virustotal.com/api/v3/files/{sha256}",
        headers={"x-apikey": st.secrets["VIRUSTOTAL_API_KEY"]},
        timeout=5,
    )
    if resp.status_code == 200:
        attrs = resp.json().get("data", {}).get("attributes", {})
        return attrs.get("last_analysis_stats", {})
    if resp.status_code == 404:
        return None                                # VirusTotal has never seen this file
    raise RuntimeError(f"VirusTotal returned {resp.status_code}")

def check_virustotal_hash(sha256: str):
    """Returns (engines that flagged it, known to VirusTotal, had_error)."""
    try:
        stats = _vt_file_lookup(sha256)
    except Exception:
        return 0, False, True
    if stats is None:
        return 0, False, False
    return stats.get("malicious", 0), True, False

def defang_domain(domain: str) -> str:
    return domain.replace(".", "[.]")

BRANDS = ["paypal", "microsoft", "google", "amazon", "netflix",
          "facebook", "linkedin", "outlook", "canadapost"]

def lookalike_brand(domain: str):
    """Simple heuristic: the domain's main label resembles a known brand."""
    label = domain.split(".")[-2]
    for brand in BRANDS:
        if label == brand:
            continue
        if brand in label or SequenceMatcher(None, label, brand).ratio() >= 0.8:
            return brand
    return None

PHONE_RE = re.compile(r"\+?\d[\d\s().-]{8,}\d")

def attack_url(tid: str) -> str:
    return "https://attack.mitre.org/techniques/" + tid.replace(".", "/") + "/"

def defang_url(u: str) -> str:
    return u.replace("http", "hxxp").replace(".", "[.]")

# ---------- MITRE ATT&CK data, loaded from MITRE's STIX 2.1 dataset ----------
ATTACK_STIX_URL = ("https://raw.githubusercontent.com/mitre-attack/attack-stix-data/"
                   "master/enterprise-attack/enterprise-attack.json")
STAGE_ORDER = (
    "resource-development",
    "initial-access",
    "defense-evasion",
    "execution"
)
def _clean(text: str, limit: int = 450) -> str:
    text = re.sub(r"\(Citation:[^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = text.strip().split("\n\n")[0]
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."

@st.cache_data(ttl=7 * 24 * 3600, show_spinner="Loading MITRE ATT&CK data...")
def load_attack_data():
    techs, tactics, course_names, mitigates, version = {}, {}, {}, [], None
    with requests.get(ATTACK_STIX_URL, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        resp.raw.decode_content = True
        for obj in ijson.items(resp.raw, "objects.item"):      # streams one object at a time
            kind = obj.get("type")
            ref = next((r for r in obj.get("external_references", [])
                        if r.get("source_name") == "mitre-attack"), {})
            if kind == "attack-pattern":
                if (ref.get("external_id")
                        and not obj.get("revoked") and not obj.get("x_mitre_deprecated")):
                    techs[ref["external_id"]] = {
                        "stix_id": obj["id"],
                        "name": obj["name"],
                        "description": _clean(obj.get("description", "")),
                        "phases": [p["phase_name"] for p in obj.get("kill_chain_phases", [])],
                    }
            elif kind == "x-mitre-tactic":
                tactics[obj["x_mitre_shortname"]] = {"name": obj["name"], "id": ref.get("external_id", "")}
            elif kind == "course-of-action":
                course_names[obj["id"]] = obj["name"]
            elif kind == "relationship" and obj.get("relationship_type") == "mitigates":
                mitigates.append((obj["source_ref"], obj["target_ref"]))
            elif kind == "x-mitre-collection":
                version = obj.get("x_mitre_version")
    by_target = {}
    for source, target in mitigates:
        if source in course_names:
            by_target.setdefault(target, set()).add(course_names[source])
    for t in techs.values():
        t["mitigations"] = sorted(by_target.get(t["stix_id"], []))
    return {"techniques": techs, "tactics": tactics, "version": version}


def build_findings(
    text, urls, has_attachment, attachment_type,
    domain, domain_hits, attachment_results=None
):
    findings = []

    # Only map T1583.001 on a confirmed VirusTotal flag, not a lookalike alone.
    if domain and domain_hits >= MIN_MALICIOUS_ENGINES:
        findings.append((
            "T1583.001",
            f"Sender domain {defang_domain(domain)} flagged by "
            f"{domain_hits} engines"
        ))

    risky = [r for r in (attachment_results or [])
        if r["risk"] in ("Medium", "High")]
    if has_attachment and risky:
        names = ", ".join(f"'{r['filename']}' ({r['risk']} risk)" for r in risky)
        findings.append((
            "T1566.001",
            f"Suspicious attachment filename(s): {names}"
        ))

    for result in attachment_results or []:
        if "T1036.007" in result["mitre"]:
            findings.append((
                "T1036.007",
                f"Potential double-extension disguise in "
                f"'{result['filename']}'"
        ))

    if urls:
        shown = ", ".join(defang_url(u) for u in urls[:3])
        findings.append(("T1566.002", f"{len(urls)} link(s): {shown}"))
        findings.append((
            "T1204.001",
            "Potential outcome if the recipient clicks a malicious link"
        ))

    if PHONE_RE.search(text) and re.search(
        r"\b(call|phone|hotline)\b", text, re.I
    ):
        findings.append(("T1566.004", "Phone number plus a call-to-action"))

    return findings


def show_attack_section(findings):

    try:
        data = load_attack_data()
    except Exception:
        data = None
        st.warning("Couldn't load MITRE ATT&CK data right now. Only technique IDs are shown.")

    if not findings:
        st.info(
            "No specific MITRE ATT&CK technique could be tied to this email's "
            "content (no supported link, attachment, or phone evidence). "
            "The flag came from the overall wording and style of the email."
        )
        t = data["techniques"].get("T1566") if data else None
        if t:
            st.markdown(f"**General context: [T1566 {t['name']}]({attack_url('T1566')})**")
            st.write(t["description"])
            if t["mitigations"]:
                st.caption("MITRE mitigations: " + ", ".join(t["mitigations"]))
            st.caption("Background only. This is not a detected technique for this email.")
        return

    if not data:
        for tid, evidence in findings:
            st.markdown(f"[{tid}]({attack_url(tid)})")
            st.text(evidence)
        return

    techs, tactics = data["techniques"], data["tactics"]
    stages = {s: [] for s in STAGE_ORDER}
    for tid, evidence in findings:                       # stage comes from MITRE's data
        for phase in techs.get(tid, {}).get("phases", []):
            if phase in stages:
                stages[phase].append((tid, evidence))

    active_stages = [s for s in STAGE_ORDER if stages[s]]   # hide empty tactics
    if active_stages:
        cols = st.columns(len(active_stages))
        for col, stage in zip(cols, active_stages):
            tac = tactics.get(stage, {"name": stage.replace("-", " ").title(), "id": ""})
            with col:
                st.markdown(f"**{tac['name']}**  \n`{tac['id']}`")
                for tid, evidence in stages[stage]:
                    st.error(f"[{tid}]({attack_url(tid)}) {techs[tid]['name']}")
                    st.text(evidence)                    # st.text: email-derived text is never rendered as markdown

    st.markdown("**About these techniques (from MITRE ATT&CK)**")
    for tid, _ in findings:
        t = techs.get(tid)
        if t:
            st.markdown(f"**{tid} {t['name']}**")
            st.write(t["description"])
            if t["mitigations"]:
                st.caption("MITRE mitigations: " + ", ".join(t["mitigations"]))
    ver = f" v{data['version']}" if data.get("version") else ""
    st.caption(f"Source: MITRE ATT&CK Enterprise{ver} (STIX 2.1). The technique mapping is inferred from "
               "the email's contents, not confirmed attacker behavior. The Execution stage shows what would "
               "happen if the recipient interacts with the email.")


# ---------- Defense advice: MITRE D3FEND (loaded at runtime) + plain steps ----------
# D3FEND links defensive techniques to ATT&CK techniques through shared "digital artifacts"
# (Email, URL, file ...). Aruka downloads MITRE's published D3FEND ontology (MIT licence),
# caches it for a week, and works out the defenses for each detected technique itself, so new
# D3FEND content shows up without a code change. MITRE labels these links inferred/experimental.
# If the download or parse fails, a small offline fallback table is used (see below).
D3FEND_TTL_URL = ("https://raw.githubusercontent.com/d3fend/d3fend-ontology/"
                  "develop/src/ontology/d3fend-protege.ttl")
D3FEND_TACTIC_ORDER = ("Detect", "Isolate", "Harden", "Evict", "Restore", "Deceive", "Model")
D3_MAX_PER_TACTIC = 6
_D3_META = {"enables", "kb-reference", "implemented-by", "d3fend-id", "date"}   # bookkeeping, not artifacts
_D3_IGNORE = {"TechniqueReference", "dateTime", "string", "Procedure", "Access", "OffensiveTactic", "DigitalArtifact", "Artifact",
              "DigitalInformationBearer", "Thing"} | set(D3FEND_TACTIC_ORDER)


@st.cache_data(ttl=7 * 24 * 3600, show_spinner="Loading MITRE D3FEND data...")
def load_d3fend_data(source=D3FEND_TTL_URL):
    """Return {'defs': {...}, 'off': {...}} reduced from the D3FEND ontology."""
    from rdflib import Graph, Namespace, RDF, RDFS, OWL, BNode, URIRef
    if source.startswith("http"):
        r = requests.get(source, timeout=60)
        r.raise_for_status()
        text = r.text
    else:
        with open(source, encoding="utf-8") as f:
            text = f.read()
    g = Graph()
    g.parse(data=text, format="turtle")
    D = Namespace("http://d3fend.mitre.org/ontologies/d3fend.owl#")
    local = lambda u: str(u).split("#")[-1]

    def restrictions(c):
        out = []
        for o in g.objects(c, RDFS.subClassOf):
            if isinstance(o, BNode) and (o, RDF.type, OWL.Restriction) in g:
                p = g.value(o, OWL.onProperty)
                f = g.value(o, OWL.someValuesFrom)
                if p is not None and isinstance(f, URIRef):
                    out.append((local(p), local(f)))
        return out

    parents_cache, anc_cache = {}, {}

    def parents(c):
        if c not in parents_cache:
            parents_cache[c] = [o for o in g.objects(c, RDFS.subClassOf) if isinstance(o, URIRef)]
        return parents_cache[c]

    def ancestors(c):
        if c not in anc_cache:
            seen, stack = set(), list(parents(c))
            while stack:
                x = stack.pop()
                if x not in seen:
                    seen.add(x)
                    stack.extend(parents(x))
            anc_cache[c] = seen
        return anc_cache[c]

    def inherited(c):
        res = []
        for k in [c, *ancestors(c)]:
            res += restrictions(k)
        return res

    def usable(name):
        return name not in _D3_IGNORE and not re.fullmatch(r"TA\d+", name)

    defs = {}
    for c in g.subjects(D["d3fend-id"], None):
        rest = inherited(c)
        tactic = next((f for p, f in rest if p == "enables" and f in D3FEND_TACTIC_ORDER), None)
        if not tactic:
            continue
        arts = sorted({f for p, f in rest if p not in _D3_META and usable(f)})
        d3id = str(g.value(c, D["d3fend-id"]))
        definition = str(g.value(c, D["definition"]) or "").strip()
        defs[d3id] = {"name": str(g.value(c, RDFS.label)), "tactic": tactic, "cls": local(c),
                      "definition": definition, "artifacts": arts}

    off = {}
    for c in g.subjects(D["attack-id"], None):
        tid = str(g.value(c, D["attack-id"]))
        arts = set()
        for p, f in inherited(c):
            if p not in _D3_META and usable(f):
                arts.add(f)
        off[tid] = sorted(arts)
    direct = {tid: list(arts) for tid, arts in off.items()}
    # expand each offensive artifact with its own ancestors (Email -> its parent classes)
    name_to_uri = {local(u): u for u in {s for s in g.subjects(RDFS.subClassOf, None) if isinstance(s, URIRef)}}
    for tid, arts in off.items():
        full = set(arts)
        for a in arts:
            u = name_to_uri.get(a)
            if u is not None:
                full |= {local(x) for x in ancestors(u) if usable(local(x))}
        off[tid] = sorted(full)
    return {"defs": defs, "off": off, "direct": direct}


# Offline fallback, used only if the live data can't be loaded. Technique -> D3FEND IDs.
D3_FALLBACK = {
    "T1566.001": ("D3-FH", "D3-FA", "D3-DA", "D3-CQ", "D3-CF", "D3-EF", "D3-ER", "D3-SRA", "D3-SMRA"),
    "T1566.002": ("D3-UA", "D3-URA", "D3-HD", "D3-EF", "D3-OTF", "D3-ER", "D3-SRA", "D3-SMRA"),
    "T1204.001": ("D3-UA", "D3-HD", "D3-IAA", "D3-OTF", "D3-EF"),
}
D3_FALLBACK_INFO = {
    "D3-FH": ("File Hashing", "Detect", "FileHashing"), "D3-FA": ("File Analysis", "Detect", "FileAnalysis"),
    "D3-DA": ("Dynamic Analysis", "Detect", "DynamicAnalysis"), "D3-UA": ("URL Analysis", "Detect", "URLAnalysis"),
    "D3-URA": ("URL Reputation Analysis", "Detect", "URLReputationAnalysis"),
    "D3-HD": ("Homoglyph Detection", "Detect", "HomoglyphDetection"),
    "D3-IAA": ("Identifier Activity Analysis", "Detect", "IdentifierActivityAnalysis"),
    "D3-SRA": ("Sender Reputation Analysis", "Detect", "SenderReputationAnalysis"),
    "D3-SMRA": ("Sender MTA Reputation Analysis", "Detect", "SenderMTAReputationAnalysis"),
    "D3-EF": ("Email Filtering", "Isolate", "EmailFiltering"), "D3-CQ": ("Content Quarantine", "Isolate", "ContentQuarantine"),
    "D3-CF": ("Content Filtering", "Isolate", "ContentFiltering"),
    "D3-OTF": ("Outbound Traffic Filtering", "Isolate", "OutboundTrafficFiltering"),
    "D3-ER": ("Email Removal", "Evict", "EmailRemoval"),
}

# Only the first sentence of D3FEND's definition is shown.
def _first_sentence(text, limit=170):
    text = " ".join(text.split())
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    s = m.group(1) if m else text
    return s if len(s) <= limit else s[:limit - 1].rstrip() + "…"


def get_defenses(tids):
    """Return (rows, uncovered_tids, source). Each row: id, name, tactic, cls, meaning, techs, score."""
    try:
        data = load_d3fend_data()
        source = "live"
        defs, off, direct = data["defs"], data["off"], data["direct"]
        by_id = {}
        covered = set()
        for tid in tids:
            tart = set(off.get(tid, []))
            for d3id, d in defs.items():
                matched = tart & set(d["artifacts"])
                if matched:
                    covered.add(tid)
                    row = by_id.setdefault(d3id, {
                        "id": d3id, "name": d["name"], "tactic": d["tactic"], "cls": d["cls"],
                        "meaning": _first_sentence(d["definition"]), "techs": [], "matched": set(), "direct": set(),
                        "n_art": max(len(d["artifacts"]), 1)})
                    row["techs"].append(tid)
                    row["matched"] |= matched
                    row["direct"] |= matched & set(direct.get(tid, []))
        rows = list(by_id.values())
        for r in rows:
            # precision: how much of the defense's own scope this email's artifacts cover
            # matching the technique's own artifacts (Email, URL...) beats matching only through
            # a broad parent class (NetworkTraffic...), so specific defenses rank first
            r["score"] = (1 + len(r["direct"]) / r["n_art"]) if r["direct"] else len(r["matched"]) / r["n_art"] / 10
    except Exception:
        source = "fallback"
        rows, covered, by_id = [], set(), {}
        for tid in tids:
            for d3id in D3_FALLBACK.get(tid, ()):
                name, tactic, cls = D3_FALLBACK_INFO[d3id]
                covered.add(tid)
                row = by_id.setdefault(d3id, {"id": d3id, "name": name, "tactic": tactic, "cls": cls,
                                              "meaning": "", "techs": [], "score": 1})
                row["techs"].append(tid)
        rows = list(by_id.values())
    uncovered = [t for t in tids if t not in covered]
    return rows, uncovered, source


# Plain-language advice for an everyday person, keyed by technique.
NOW_STEPS = {
    "T1566.002": [
        "Don't click the links in this email. If you already did, close the page without typing anything, and change the password for any account you use on that site.",
        "If you need to check something, type the company's website address into your browser yourself.",
    ],
    "T1566.001": [
        "Don't open the attachment. If you already did, disconnect from the internet, run a full antivirus scan, and don't type any passwords until it's clean.",
        "Never click 'Enable content' or 'Enable macros', even if the file asks you to.",
    ],
    "T1036.007": [
        "The attachment's name hides what kind of file it really is (like 'invoice.pdf.exe'). Delete it without opening it.",
    ],
    "T1583.001": [
        "The sender's address comes from a domain flagged as malicious. Block the sender and mark the email as spam or phishing.",
    ],
    "T1566.004": [
        "Don't call the number in the email. Look up the company's real number on its official website or your card and call that instead.",
        "Never read out codes or install apps for someone who contacted you first.",
    ],
}
ALWAYS_STEPS = [
    "Don't reply or forward it. Delete it, or use 'Report phishing' in your email app.",
    "If you already entered a password or card details, change that password now, turn on two-step verification, and call your bank if it was a card.",
]
COMPANY_STEP = ("At work or school, report it to your IT or security team (forward it as an attachment) "
                "and tell them right away if you opened a file or entered a password.")
_HOST_RE = re.compile(r"^(?=.{4,253}$)([a-z0-9-]{1,63}\.)+[a-z][a-z0-9-]{1,62}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def build_block_rules(sender_domain, urls, hashes):
    """Ready-to-paste rule snippets from what Aruka found. Inputs are validated before use."""
    from urllib.parse import urlparse
    hosts = []
    for u in urls or []:
        try:
            h = (urlparse(u).hostname or "").lower()
        except ValueError:
            continue
        if _HOST_RE.match(h) and h not in hosts:
            hosts.append(h)
    hosts = hosts[:10]
    sd = (sender_domain or "").lower()
    sd = sd if _HOST_RE.match(sd) else None
    hs = [h.lower() for h in (hashes or []) if _SHA_RE.match(h.lower())]
    rules = {}
    if sd or hosts or hs:
        m365 = []
        if sd:
            m365.append(f'New-TenantAllowBlockListItems -ListType Sender -Block -Entries "{sd}" -NoExpiration')
        if hosts:
            m365.append('New-TenantAllowBlockListItems -ListType Url -Block -Entries '
                        + ",".join(f'"{h}"' for h in hosts) + " -NoExpiration")
        if hs:
            m365.append('New-TenantAllowBlockListItems -ListType FileHash -Block -Entries '
                        + ",".join(f'"{h}"' for h in hs) + " -NoExpiration")
        rules["Microsoft 365 (Exchange Online PowerShell)"] = "\n".join(m365)
    if sd:
        rules["Postfix (sender_access, then run postmap)"] = f"{sd} REJECT Blocked: sender domain flagged as malicious"
    if sd or hosts:
        rpz = []
        for h in ([sd] if sd else []) + hosts:
            rpz += [f"{h} CNAME .", f"*.{h} CNAME ."]
        rules["DNS response policy zone (RPZ)"] = "\n".join(rpz)
    return rules


def _d3_line(r):
    meaning = f": {r['meaning']}" if r.get("meaning") else ""
    return f"- [**{r['name']}** ({r['id']})](https://d3fend.mitre.org/technique/d3f:{r['cls']}/){meaning}"


PHISHING_TECHNIQUE = "T1566"                       # ATT&CK's Phishing; its sub-techniques are found in the data
D3_SHOWN_TACTICS = ("Detect", "Isolate", "Harden", "Evict")
D3_PER_TACTIC = 3
D3_GENERAL_MAX = 5
PREVENT_TIP = ("To avoid this next time: turn on two-step verification and check where a link goes "
               "before you click it.")


def _attack_name(tid):
    try:
        return load_attack_data()["techniques"].get(tid, {}).get("name", "")
    except Exception:
        return ""


def what_to_do_steps(findings):
    """Short, plain-language advice: 2 steps, a prevention tip and a work/school line."""
    specific = []
    for tid, _ in findings:
        for step in NOW_STEPS.get(tid, []):
            if step not in specific:
                specific.append(step)
    return (specific[:1] + ALWAYS_STEPS)[:2] + [PREVENT_TIP, COMPANY_STEP]


def _phishing_family():
    try:
        off = load_d3fend_data()["off"]
        fam = sorted(t for t in off if t.startswith(PHISHING_TECHNIQUE + "."))
    except Exception:
        fam = sorted(t for t in D3_FALLBACK if t.startswith(PHISHING_TECHNIQUE + "."))
    return fam


def show_defense_section(findings, rule_ctx=None):
    """MITRE D3FEND box: defenses paired with the ATT&CK techniques found (or general phishing)."""
    tids = [tid for tid, _ in findings]
    fallback_used = False
    st.caption("For IT/security teams and the curious. D3FEND is MITRE's catalogue of defensive "
               "techniques, linked to ATT&CK techniques.")

    if tids:
        no_data = []
        for tid in tids:
            rows, uncovered, source = get_defenses([tid])
            fallback_used = fallback_used or source == "fallback"
            if uncovered:
                no_data.append(tid)
                continue
            st.markdown(f"#### [{tid}]({attack_url(tid)}) {_attack_name(tid)}")
            for tac in D3_SHOWN_TACTICS:
                group = sorted((r for r in rows if r["tactic"] == tac),
                               key=lambda r: (-round(r["score"], 3), -len(r["techs"]), r["name"]))
                if group:
                    st.markdown(f"**{tac}**")
                    for r in group[:D3_PER_TACTIC]:
                        st.markdown(_d3_line(r))
        if no_data:
            st.caption("D3FEND has no specific defenses linked to " + ", ".join(no_data)
                       + ". See the ATT&CK mitigations in the other box.")
    else:
        fam = _phishing_family()
        rows, _, source = get_defenses(fam)
        fallback_used = source == "fallback"
        st.markdown(f"#### General phishing ([{PHISHING_TECHNIQUE}]({attack_url(PHISHING_TECHNIQUE)}) "
                    f"{_attack_name(PHISHING_TECHNIQUE)})")
        st.caption("No specific technique was detected, so these are the defenses D3FEND links to phishing emails in general.")
        rows = [r for r in rows if r["tactic"] in ("Detect", "Isolate")]
        # general phishing: favour defenses on the data types most phishing sub-techniques share
        # (Email, URL...), not ones that only match through a broad parent class
        try:
            direct = load_d3fend_data()["direct"]
            freq = {}
            for t in fam:
                for art in direct.get(t, []):
                    freq[art] = freq.get(art, 0) + 1
        except Exception:
            freq = {}
        rows.sort(key=lambda r: (-sum(freq.get(x, 0) for x in r.get("direct", ())) / r.get("n_art", 1),
                                 -len(r["techs"]), r["name"]))
        for r in rows[:D3_GENERAL_MAX]:
            st.markdown(_d3_line(r))

    if fallback_used:
        st.warning("Couldn't load the live D3FEND data, so a short offline list is shown instead.")

    rules = build_block_rules(**(rule_ctx or {}))
    if rules:
        st.markdown("#### Ready-to-paste block rules")
        st.caption("Built from what was found in this email. Review before deploying: remove any "
                   "legitimate domains, and check the syntax against your own mail gateway.")
        for label, text in rules.items():
            st.caption(label)
            st.code(text, language=None)

    st.caption("Source: MITRE D3FEND ontology (MIT licence). D3FEND's links to ATT&CK are inferred "
               "from shared data types and are marked experimental by MITRE.")


DANGEROUS_EXTENSIONS = {
    ".exe", ".scr", ".com", ".bat", ".cmd",
    ".ps1", ".vbs", ".vbe", ".js", ".jse",
    ".wsf", ".hta", ".lnk", ".pif", ".msi",
    ".reg", ".dll", ".cpl"
}

ARCHIVE_EXTENSIONS = {
    ".zip", ".rar", ".7z", ".iso", ".img"
}

DECOY_EXTENSIONS = {
    ".pdf", ".doc", ".docx", ".xls", ".xlsx",
    ".ppt", ".pptx", ".jpg", ".jpeg", ".png", ".txt"
}

SUSPICIOUS_KEYWORDS = [
    "urgent", "action required", "payment", "invoice",
    "overdue", "refund", "payroll", "salary", "tax",
    "password", "verify", "account suspended",
    "account locked", "voicemail", "voice message",
    "missed call", "shared document", "secure document",
    "fax", "scan", "delivery", "shipment",
    "purchase order", "remittance"
]


def analyze_attachment_filename(filename, file_info=None):
    filename = filename.strip()
    lower_name = filename.lower()
    base_name = os.path.basename(lower_name)

    result = {
        "filename": filename,
        "score": 0,
        "risk": "Low",
        "indicators": [],
        "recommendation": "",
        "mitre": []
    }

    if not filename:
        return result

    parts = base_name.split(".")
    extensions = ["." + part for part in parts[1:] if part]
    final_extension = os.path.splitext(base_name)[1]

    # 1. Double extension, e.g. invoice.pdf.exe
    if len(extensions) >= 2:
        if (extensions[-2] in DECOY_EXTENSIONS
                and extensions[-1] in DANGEROUS_EXTENSIONS):
            result["score"] += 5
            result["indicators"].append(
                f"Double extension detected: {extensions[-2]} followed by "
                f"{extensions[-1]}. This may disguise the actual file type."
            )
            result["mitre"].append("T1036.007")

    # 2. Executable or script file extension
    if final_extension in DANGEROUS_EXTENSIONS:
        result["score"] += 4
        result["indicators"].append(
            f"Executable or script extension detected: {final_extension}"
        )

    # 3. Archive file
    elif final_extension in ARCHIVE_EXTENSIONS:
        result["score"] += 1
        result["indicators"].append(
            f"Compressed/archive file detected: {final_extension}. "
            "Its contents have not been inspected."
        )

    # 4. Common phishing-related filename wording
    matched_keywords = [
        keyword for keyword in SUSPICIOUS_KEYWORDS
        if keyword in lower_name
    ]

    if matched_keywords:
        result["score"] += min(len(matched_keywords), 2)
        result["indicators"].append(
            "Potential phishing-related wording: "
            + ", ".join(matched_keywords)
        )

    # 5. Unusual filename patterns
    if re.search(r"(.)\1{5,}", base_name):
        result["score"] += 1
        result["indicators"].append(
            "Filename contains an unusually long repeated character sequence."
        )

    if len(filename) > 100:
        result["score"] += 1
        result["indicators"].append("Unusually long filename.")

    # 6. What the file actually is (only for files read from an uploaded .eml)
    if file_info:
        result["sha256"] = file_info["sha256"]
        result["detected"] = file_info["detected"]
        for key in ("vt_hits", "vt_known", "vt_error", "vt_skipped"):
            result[key] = file_info.get(key)
        if file_info["disguised"]:
            result["score"] += 5
            result["indicators"].append(
                f"The file's contents look like {file_info['detected']}, "
                "which does not match its filename extension."
            )
        if (file_info.get("vt_hits") or 0) >= MIN_MALICIOUS_ENGINES:
            result["score"] += 6
            result["indicators"].append(
                f"VirusTotal flags this file as malicious ({file_info['vt_hits']} engines)."
            )

    # Risk level is a heuristic, not a malware probability.
    if result["score"] >= 5:
        result["risk"] = "High"
        result["recommendation"] = (
            "Treat this attachment as suspicious. Do not open or run it "
            "until its legitimacy has been independently verified."
        )
    elif result["score"] >= 2:
        result["risk"] = "Medium"
        result["recommendation"] = (
            "Verify the sender and confirm that you were expecting this "
            "attachment before opening it."
        )
    else:
        result["risk"] = "Low"
        result["recommendation"] = (
            "No strong filename-based warning was detected. This does not "
            "guarantee that the attachment is safe."
        )

    return result


def show_attachment_results(results):
    if not results:
        return

    st.markdown('<div class="res-label">Attachment details</div>', unsafe_allow_html=True)

    for result in results:
        st.markdown(f"**{result['filename']}**")

        if result["risk"] == "High":
            st.error(f"High Filename Risk — Score: {result['score']}")
        elif result["risk"] == "Medium":
            st.warning(f"Medium Filename Risk — Score: {result['score']}")
        else:
            st.success(f"Low Filename risk — Score: {result['score']}")

        if result["indicators"]:
            st.markdown("**Indicators Detected:**")
            for indicator in result["indicators"]:
                st.write(f"- {indicator}")
        else:
            st.write("No suspicious filename patterns detected.")

        if result.get("sha256"):
            st.markdown("**File check** (read from the .eml; the file is never opened or uploaded):")
            st.write(f"- The file's contents look like {result['detected']}.")
            hits = result.get("vt_hits") or 0
            if result.get("vt_error"):
                st.write("- VirusTotal couldn't check this file's hash.")
            elif result.get("vt_skipped"):
                st.write(f"- VirusTotal lookup skipped (limit of {MAX_HASH_LOOKUPS} files per email).")
            elif not result.get("vt_known"):
                st.write("- VirusTotal has never seen this file. That does not mean it is safe.")
            elif hits >= MIN_MALICIOUS_ENGINES:
                st.write(f"- VirusTotal: flagged as malicious by {hits} engines.")
            elif hits:
                st.write(f"- VirusTotal: {hits} detection, below the {MIN_MALICIOUS_ENGINES}-engine threshold.")
            else:
                st.write("- VirusTotal knows this file and has no detections.")
            st.code(result["sha256"], language=None)

        st.markdown(f"**Recommendation:** {result['recommendation']}")
        st.divider()


def extract_features(subject, body, has_attachment, att_type, day, hr, device, client):
    full_text = f"{subject} {body}".strip() if subject else body.strip()
    
    # Text metric calculations
    email_length = len(body)
    
    # Count words based exclusively on the email body content
    body_words = body.split() if body else []
    word_count = len(body_words)
    
    reading_time_minutes = round(word_count / 200, 2)
    
    # Link detection
    urls = re.findall(r'https?://[^\s]+|www\.[^\s]+', full_text)
    num_links = len(urls)
    contains_link = 1 if num_links > 0 else 0
    
    # Attachment mappings (converting boolean checkbox to 1/0)
    att_flag = 1 if has_attachment else 0
    final_att_type = att_type if has_attachment else 'None'
    
    # Character and casing stats
    num_special_characters = len(re.findall(r'[^a-zA-Z0-9\s]', full_text))
    num_uppercase_words = sum(1 for w in body_words if w.isupper() and len(w) > 1)
    
    # Build the feature dictionary
    sample = {
        'subject': subject,
        'email_body': body,
        'contains_link': contains_link,
        'contains_attachment': att_flag,
        'attachment_type': final_att_type,
        'email_length': email_length,
        'word_count': word_count,
        'reading_time_minutes': reading_time_minutes,
        'num_links': num_links,
        'num_special_characters': num_special_characters,
        'num_uppercase_words': num_uppercase_words,
        'day_of_week': day,
        'hour': hr,
        'device_type': device,
        'email_client': client
    }
    
    return sample

LOGO_PATH = os.path.join(APP_DIR, "phishing_logo.png")
st.set_page_config(
    page_title="Aruka: Phishing Email Detector",
    page_icon=LOGO_PATH if os.path.exists(LOGO_PATH) else "🎣",
    layout="wide",
)

st.markdown(
    """
    <style>
        [data-testid="stAppViewContainer"],
        .stApp {
            background-color: #e9edf2 !important;
        }
        [data-testid="stHeader"] {
            background: transparent !important;
        }
        [data-testid="stSidebar"] {
            background-color: rgba(198, 206, 214, 0.90) !important;
            backdrop-filter: blur(6px) !important;
            -webkit-backdrop-filter: blur(6px) !important;
            border-right: 1px solid rgba(15, 23, 42, 0.14) !important;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }

        /* Frosted pond-tinted cards */
        [class*="st-key-card_"] {
            background-color: rgba(222, 240, 244, 0.84) !important;
            backdrop-filter: blur(8px) !important;
            -webkit-backdrop-filter: blur(8px) !important;
            border: 1px solid rgba(255, 255, 255, 0.55) !important;
            outline: none !important;
            border-radius: 16px !important;
            padding: 1.25rem 1.4rem !important;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.10) !important;
            margin-bottom: 1rem;
        }

        /* Transparent inner wrappers inside cards so white strips don't appear */
        [class*="st-key-card_"] > div,
        [class*="st-key-card_"] [data-testid="stVerticalBlock"],
        [class*="st-key-card_"] [data-testid="stVerticalBlockBorderWrapper"],
        [class*="st-key-card_"] [data-testid="stHorizontalBlock"],
        [class*="st-key-card_"] [data-testid="stColumn"],
        [class*="st-key-card_"] [data-testid="stElementContainer"],
        [class*="st-key-card_"] [data-testid="stMarkdownContainer"],
        [class*="st-key-card_"] [data-testid="stRadio"] > div {
            background-color: transparent !important;
            background: transparent !important;
            border: none !important;
            outline: none !important;
            box-shadow: none !important;
        }

        /* Primary button ("Analyze Email") in #115240 */
        [data-testid="stBaseButton-primary"],
        button[kind="primary"] {
            background-color: #115240 !important;
            border-color: #115240 !important;
            color: #ffffff !important;
        }
        [data-testid="stBaseButton-primary"]:hover,
        button[kind="primary"]:hover {
            background-color: #0d3f31 !important;
            border-color: #0d3f31 !important;
            color: #ffffff !important;
        }

        /* Active radio button indicator in #115240 */
        [data-testid="stRadio"] [role="radio"][aria-checked="true"] > div:first-child,
        [data-testid="stRadio"] input:checked + div {
            background-color: #115240 !important;
            border-color: #115240 !important;
        }
        [data-testid="stRadio"] [role="radio"][aria-checked="true"] > div:first-child > div {
            background-color: #ffffff !important;
        }

        /* Inset inputs */
        [data-testid="stTextInput"] input,
        [data-testid="stTextArea"] textarea {
            background-color: rgba(243, 245, 248, 0.95) !important;
            color: #1f2937 !important;
            border: 1px solid #dfe4ec !important;
            border-radius: 10px !important;
        }
        [data-testid="stSelectbox"] > div > div {
            background-color: rgba(243, 245, 248, 0.95) !important;
            color: #1f2937 !important;
            border-radius: 10px !important;
        }

        /* Required red asterisk label */
        .req-label {
            font-size: 0.875rem;
            font-weight: 400;
            color: #31333f;
            margin-bottom: 0.25rem;
            line-height: 1.4;
        }
        .req-star {
            color: #d93025;
            font-weight: 600;
        }

        /* Empty results placeholder blends directly into the frosted card */
        .empty-results-box {
            background-color: transparent !important;
            border: none !important;
            padding: 2rem 1rem;
            text-align: center;
            color: #4b5563;
            margin-top: 0.5rem;
        }
        .empty-results-icon {
            font-size: 2rem;
            line-height: 1;
            margin-bottom: 0.6rem;
        }
        .empty-results-title {
            font-size: 1.05rem;
            font-weight: 600;
            color: #1f2937;
            margin-bottom: 0.3rem;
        }
        .empty-results-sub {
            font-size: 0.9rem;
            color: #6b7280;
            margin: 0;
        }

        footer,
        [data-testid="stFooter"],
        [data-testid="stStatusWidget"] {
            visibility: hidden !important;
            display: none !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

def get_base64_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode()

FISH_BORDER_PATH = os.path.join(APP_DIR, "fish_border.png")

if os.path.exists(FISH_BORDER_PATH):
    fish_b64 = get_base64_image(FISH_BORDER_PATH)
    st.markdown(
        f"""
        <style>
            [data-testid="stFileUploaderDropzone"] {{
                position: relative !important;
                display: flex !important;
                flex-direction: row !important;
                align-items: center !important;
                justify-content: flex-start !important;
                width: 100% !important;
                max-width: 330px !important;
                margin-right: auto !important;
                min-height: 155px !important;
                padding: 10px !important;
                margin-bottom: 18px !important;
                background-color: #f3f5f8 !important;
                border: none !important;
                border-radius: 12px !important;
            }}

            [data-testid="stFileUploaderDropzoneInstructions"] {{
                display: none !important;
            }}

            [data-testid="stFileUploaderDropzone"] button {{
                transform: translate(142px, 0px) scale(0.9) !important;
                margin: 0 !important;
                z-index: 2 !important;
            }}

            [data-testid="stFileUploaderDropzone"]::after {{
                content: "";
                position: absolute;
                inset: 0;
                pointer-events: none;
                z-index: 1;
                background-image: url("data:image/png;base64,{fish_b64}");
                background-size: 275px auto;
                background-position: 28px center;
                background-repeat: no-repeat;
                mix-blend-mode: multiply;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )

HEADER_LOGO_PATH = os.path.join(APP_DIR, "flying_fish.png")
LOGO_HEIGHT_REM = 1.95     # wordmark height; about the cap height of the 2.25rem title
LOGO_NUDGE_REM = 0.0       # nudge the logo down (+) or up (-) if it still looks off by a hair


@st.cache_data(show_spinner=False)
def load_header_logo_b64(path):
    """Crop empty margins (transparent or plain background) off the logo so its words, not its padding,
    line up with the title text. Falls back to the original file if Pillow can't process it."""
    try:
        import io
        from PIL import Image, ImageChops
        im = Image.open(path).convert("RGBA")
        alpha = im.getchannel("A")
        if alpha.getextrema()[0] < 250:                       # has real transparency
            bbox = alpha.point(lambda v: 255 if v > 10 else 0).getbbox()
        else:                                                 # opaque: crop the background colour
            bg = Image.new("RGBA", im.size, im.getpixel((0, 0)))
            bbox = ImageChops.difference(im, bg).convert("L").point(lambda v: 255 if v > 24 else 0).getbbox()
        if bbox:
            im = im.crop(bbox)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return get_base64_image(path)


_header_logo = ""
if os.path.exists(HEADER_LOGO_PATH):
    _header_logo = (f'<img src="data:image/png;base64,{load_header_logo_b64(HEADER_LOGO_PATH)}" alt="Aruka" '
                    f'style="height: {LOGO_HEIGHT_REM}rem; width: auto; display: block; '
                    f'position: relative; top: {LOGO_NUDGE_REM}rem;" />')

with st.container(border=True, key="card_header"):
    st.markdown(
        f"""
        <div style="display: flex; align-items: baseline; gap: 0.6rem; flex-wrap: wrap; margin: 0 0 0.6rem 0;">
            {_header_logo}
            <h1 style="margin: 0; padding: 0; font-size: 2.25rem; font-weight: 700; color: #1f2937; line-height: 1;">
                Phishing Email Detector
            </h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "Think your email might be phishing? Input the email's information in the provided fields to find out!"
    )

SAMPLES = {
    "Fake bank alert": "URGENT: Your account suspended. Verify your account now: "
                       "http://192.168.4.7/login or lose access IMMEDIATELY. "
                       "Confirm your password.",
    "Fake invoice": "Hi, please see the attached invoice.zip and click here "
                    "http://bit.ly/3xYz to confirm your payment details.",
    "Normal email": "Hey, are we still on for lunch tomorrow? "
                    "I'll book the table for noon.",
}



MAX_EML_BYTES = 5 * 1024 * 1024
MAX_BODY_CHARS = 100_000


class _HTMLToText(HTMLParser):
    """HTML -> plain text. Drops script/style but KEEPS every http(s) href."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.links, self._skip = [], [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "a":
            href = (dict(attrs).get("href") or "").strip()
            if href.lower().startswith(("http://", "https://")):
                self.links.append(href)
        elif tag in ("br", "p", "div", "tr", "li"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)

    def text(self):
        t = re.sub(r"[ \t\r\f\v]+", " ", "".join(self.parts))
        return re.sub(r"\n\s*\n+", "\n\n", t).strip()


def _aligned(d1: str, d2: str) -> bool:
    d1, d2 = d1.lower(), d2.lower()
    return d1 == d2 or d1.endswith("." + d2) or d2.endswith("." + d1)


_SPF_OK = {"pass", "fail", "softfail", "neutral", "none", "temperror", "permerror"}
_DKIM_OK = {"pass", "fail", "neutral", "none", "policy", "temperror", "permerror"}
_DMARC_OK = {"pass", "fail", "none", "bestguesspass", "temperror", "permerror"}
_POLICY_OK = {"none", "quarantine", "reject"}


def _auth_value(ar: str, mech: str, allowed: set) -> str:
    m = re.search(rf"\b{mech}=([a-z]+)", ar, re.I)
    v = m.group(1).lower() if m else ""
    return v if v in allowed else ("missing" if not m else "unknown")


def analyze_email_headers(msg, sender_domain: str):
    """Advisory header checks. Returns {"auth": [(level, text)], "notes": [(level, text)], "ok": [names]}.
    level is pass / fail / warn / info. Only problems become notes; everything that looks
    consistent is collapsed into the short "ok" list. Strings are fixed text, allowlisted
    tokens, or defanged [\\w.-] domains."""
    auth, notes, ok = [], [], []
    ar = str(msg.get("authentication-results") or "")   # topmost one

    if not ar:
        notes.append(("info", "No Authentication-Results header found, so SPF, DKIM and DMARC "
                              "can't be shown for this email."))
    else:
        spf = _auth_value(ar, "spf", _SPF_OK)
        dkim = _auth_value(ar, "dkim", _DKIM_OK)
        dmarc = _auth_value(ar, "dmarc", _DMARC_OK)

        for name, val in (("SPF", spf), ("DKIM", dkim), ("DMARC", dmarc)):
            if val == "pass":
                auth.append(("pass", f"{name}: pass"))
            elif val in ("fail", "softfail", "permerror"):
                auth.append(("fail", f"{name}: {val}"))
            else:
                auth.append(("info", f"{name}: {val}"))

        m = re.search(r"\bp=([a-z]+)", ar, re.I)
        if dmarc != "pass" and m and m.group(1).lower() in _POLICY_OK:
            notes.append(("info", f"The sender domain's DMARC policy is p={m.group(1).lower()}. That is the "
                                  "domain owner's instruction for mail that fails, not this email's result."))

        if sender_domain:
            mismatch = checked = False
            m = re.search(r"smtp\.mailfrom=(?:[^@\s;]*@)?([\w.-]+)", ar, re.I)
            if spf == "pass" and m:
                checked = True
                if not _aligned(m.group(1), sender_domain):
                    mismatch = True
                    notes.append(("warn", f"SPF passed for a different domain "
                                          f"({defang_domain(m.group(1).lower())}) than the From domain."))
            m = re.search(r"header\.d=([\w.-]+)", ar, re.I)
            if dkim == "pass" and m:
                checked = True
                if not _aligned(m.group(1), sender_domain):
                    mismatch = True
                    notes.append(("warn", f"DKIM passed for a different domain "
                                          f"({defang_domain(m.group(1).lower())}) than the From domain."))
            if checked and not mismatch:
                ok.append("SPF/DKIM domains")

    # Reply-To
    _, reply_addr = parseaddr(str(msg.get("reply-to") or ""))
    if sender_domain:
        if "@" not in reply_addr:
            ok.append("Reply-To")
        else:
            rd = reply_addr.rsplit("@", 1)[-1].lower()
            if re.fullmatch(r"[\w.-]+", rd):
                if _aligned(rd, sender_domain):
                    ok.append("Reply-To")
                else:
                    notes.append(("warn", f"Replies go to a different domain ({defang_domain(rd)}) "
                                          "than the sender."))

    # Return-Path (a different one is normal for newsletters, so it is only a gray note)
    _, rp_addr = parseaddr(str(msg.get("return-path") or ""))
    if sender_domain and "@" in rp_addr:
        rpd = rp_addr.rsplit("@", 1)[-1].lower()
        if re.fullmatch(r"[\w.-]+", rpd):
            if _aligned(rpd, sender_domain):
                ok.append("Return-Path")
            else:
                notes.append(("info", f"Return-Path uses a different domain ({defang_domain(rpd)}). "
                                      "That is common for newsletters and mailing services."))

    # Display name
    disp, _ = parseaddr(str(msg.get("from") or ""))
    disp_l = disp.lower()
    display_issue = False
    m = re.search(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)", disp_l)
    if m and sender_domain and not _aligned(m.group(1), sender_domain):
        notes.append(("warn", f"The display name contains an email address on a different domain "
                              f"({defang_domain(m.group(1))})."))
        display_issue = True
    for brand in BRANDS:
        if brand in disp_l and sender_domain and brand not in sender_domain:
            notes.append(("warn", f"The display name mentions '{brand}', but the sender domain doesn't."))
            display_issue = True
            break
    if sender_domain and not display_issue:
        ok.append("display name")

    return {"auth": auth, "notes": notes, "ok": ok}


# First bytes of common file types: (signature, plain-English label, allowed extensions or None).
# For executables, a filename extension outside the allowed set means the file is disguised.
_PE_EXTS = {".exe", ".dll", ".scr", ".com", ".cpl", ".sys", ".ocx", ".pif"}
_ELF_EXTS = {"", ".elf", ".bin", ".so", ".out"}
FILE_SIGNATURES = [
    (b"MZ", "a Windows executable (EXE/DLL)", _PE_EXTS),
    (b"\x7fELF", "a Linux executable", _ELF_EXTS),
    (b"%PDF", "a PDF document", None),
    (b"PK\x03\x04", "a ZIP-based file (ZIP, DOCX, XLSX, JAR or APK)", None),
    (b"Rar!", "a RAR archive", None),
    (b"7z\xbc\xaf\x27\x1c", "a 7-Zip archive", None),
    (b"\xd0\xcf\x11\xe0", "an old Office document (DOC, XLS, PPT) or an MSI installer", None),
    (b"\xff\xd8\xff", "a JPEG image", None),
    (b"\x89PNG", "a PNG image", None),
    (b"GIF8", "a GIF image", None),
]


def inspect_attachment_bytes(name: str, data: bytes):
    """Hash an attachment and read its first bytes. The file is never written, run or uploaded."""
    detected, disguised = "an unrecognised file type", False
    ext = os.path.splitext(name.lower())[1]
    for sig, label, allowed in FILE_SIGNATURES:
        if data.startswith(sig):
            detected = label
            disguised = allowed is not None and ext not in allowed
            break
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
        "detected": detected,
        "disguised": disguised,
    }


def parse_eml(data: bytes):
    """Parse an .eml fully in memory. Never writes, runs or uploads the file."""
    msg = BytesParser(policy=policy.default).parsebytes(data)

    subject = str(msg.get("subject") or "").strip()

    _, from_addr = parseaddr(str(msg.get("from") or ""))
    sender_domain = from_addr.rsplit("@", 1)[-1].strip().lower() if "@" in from_addr else ""
    if not re.fullmatch(r"[\w.-]+", sender_domain or "x"):
        sender_domain = ""

    plain_parts, html_parts, attachments, files = [], [], [], {}
    for part in msg.walk():
        if part.is_multipart():
            continue
        disposition = part.get_content_disposition()
        filename = part.get_filename()
        if disposition == "attachment" or (filename and disposition != "inline"):
            att_name = (filename or "(unnamed)").strip()
            attachments.append(att_name)
            payload = part.get_payload(decode=True)
            if payload:
                files[att_name] = inspect_attachment_bytes(att_name, payload)
            continue
        if disposition == "inline" and filename:      # inline image etc.
            continue
        ctype = part.get_content_type()
        try:
            if ctype == "text/plain":
                plain_parts.append(part.get_content())
            elif ctype == "text/html":
                html_parts.append(part.get_content())
        except Exception:
            pass

    html_links, html_text = [], ""
    if html_parts:
        conv = _HTMLToText()
        conv.feed("\n".join(html_parts))
        html_text, html_links = conv.text(), conv.links

    body = "\n".join(p.strip() for p in plain_parts if p and p.strip()).strip() or html_text

    # Make link targets visible to VirusTotal, the link counter and ATT&CK mapping
    missing = [u for u in dict.fromkeys(html_links) if u not in body]
    if missing:
        body += "\n\nLinks found in the email:\n" + "\n".join(missing)
    body = body[:MAX_BODY_CHARS]

    day = hour = None
    try:
        dt = parsedate_to_datetime(str(msg.get("date")))
        day, hour = dt.strftime("%A"), dt.hour       # local time as written in the header
    except Exception:
        pass

    return {
        "subject": subject or "(no subject)",
        "body": body,
        "sender_domain": sender_domain,
        "attachments": attachments,
        "files": files,
        "day": day,
        "hour": hour,
        "header_results": analyze_email_headers(msg, sender_domain),
    }


def _show_row(level, text):
    if level == "pass":
        st.success(text)
    elif level == "fail":
        st.error(text)
    elif level == "warn":
        st.warning(text)
    else:
        st.info(text)


def show_header_results(result):
    if result["auth"]:
        cols = st.columns(len(result["auth"]))
        for col, (level, text) in zip(cols, result["auth"]):
            with col:
                _show_row(level, text)
    for level, text in result["notes"]:
        _show_row(level, text)
    if result["ok"]:
        st.success("Consistent with the sender: " + ", ".join(result["ok"]) + ".")
    st.caption(
        "Advisory only: these checks never change the verdict, and a mail server's results can be "
        "forged if the email wasn't delivered through a trusted server."
    )


def req_label(text: str):
    st.markdown(
        f'<div class="req-label">{text} <span class="req-star">*</span></div>',
        unsafe_allow_html=True,
    )


def clear_email_text():
    st.session_state["manual_subject"] = ""
    st.session_state["manual_body"] = ""
hour_options = {
        "12:00 AM (Midnight)": 0, "1:00 AM": 1, "2:00 AM": 2, "3:00 AM": 3,
        "4:00 AM": 4, "5:00 AM": 5, "6:00 AM": 6, "7:00 AM": 7,
        "8:00 AM": 8, "9:00 AM": 9, "10:00 AM": 10, "11:00 AM": 11,
        "12:00 PM (Noon)": 12, "1:00 PM": 13, "2:00 PM": 14, "3:00 PM": 15,
        "4:00 PM": 16, "5:00 PM": 17, "6:00 PM": 18, "7:00 PM": 19,
        "8:00 PM": 20, "9:00 PM": 21, "10:00 PM": 22, "11:00 PM": 23,
    }
TOGGLE_CSS = """
<style>
    /* Segmented toggle: Manual Input | Drag & Drop. The selected side fills with the accent color. */
    .st-key-input_mode_toggle [data-testid="stRadio"] > div[role="radiogroup"] {
        display: flex !important;
        flex-direction: row !important;
        gap: 0 !important;
        width: 100% !important;
        max-width: 300px !important;
        padding: 4px !important;
        border-radius: 12px !important;
        background-color: rgba(15, 23, 42, 0.10) !important;
    }
    .st-key-input_mode_toggle [data-testid="stRadio"] label {
        flex: 1 1 0 !important;
        justify-content: center !important;
        margin: 0 !important;
        padding: 0.5rem 0.75rem !important;
        border-radius: 9px !important;
        cursor: pointer;
        transition: background-color 0.15s ease;
    }
    .st-key-input_mode_toggle, .st-key-input_mode_toggle [data-testid="stRadio"] { width: 100% !important; }
    .st-key-input_mode_toggle [data-testid="stRadio"] label p { white-space: nowrap; }
    .st-key-input_mode_toggle [data-testid="stRadio"] [role="radiogroup"] > div { flex: 1 1 0 !important; }
    .st-key-input_mode_toggle [data-testid="stRadio"] label[data-testid="stRadioOption"] { width: 100% !important; }
    .st-key-input_mode_toggle [data-testid="stRadio"] label[data-testid="stRadioOption"] > div {
        width: 100% !important; justify-content: center !important;
    }
    /* hide the round radio indicator */
    .st-key-input_mode_toggle [data-testid="stRadio"] label[data-testid="stRadioOption"] > div > div:first-child {
        display: none !important;
    }
    .st-key-input_mode_toggle [data-testid="stRadio"] label p {
        text-align: center; width: 100%; font-weight: 600; color: #374151 !important;
    }
    .st-key-input_mode_toggle [data-testid="stRadio"] label:has(input:checked) {
        background-color: #115240 !important;
    }
    .st-key-input_mode_toggle [data-testid="stRadio"] label:has(input:checked) p { color: #ffffff !important; }
    .st-key-input_mode_toggle [data-testid="stRadio"] label:not(:has(input:checked)):hover {
        background-color: rgba(15, 23, 42, 0.08) !important;
    }
</style>
"""
st.markdown(TOGGLE_CSS, unsafe_allow_html=True)

with st.container(border=True, key="card_inputs"):
    # Header row: Subheader on the left, Clear Text button on the top-right
    header_col, btn_col = st.columns([6, 1], vertical_alignment="center")
    with header_col:
        st.subheader("Email Inputs")
    with btn_col:
        st.button(
            "Clear Text",
            on_click=clear_email_text,
            use_container_width=True,
        )

    input_mode = st.radio(
        "Input Method",
        ["Manual Input", "Drag & Drop"],
        horizontal=True,
        label_visibility="collapsed",
        key="input_mode_toggle",
    )

    subject = ""
    email_body = ""
    sender_domain = ""
    header_results = None
    eml_files = {}

    if input_mode == "Manual Input":
        req_label("Enter Email Subject Line")
        subject = st.text_input(
            "Enter Email Subject Line",
            placeholder="e.g., URGENT: Verify your account",
            label_visibility="collapsed",
            key="manual_subject",
        )

        req_label("Enter Email Content")
        email_body = st.text_area(
            "Enter Email Content",
            height=220,
            placeholder="e.g., Your account has been locked until further notice.",
            label_visibility="collapsed",
            key="manual_body",
        )

        sender_domain = st.text_input(
            "Sender Email Domain (Optional)",
            placeholder="e.g. paypa1-secure.com",
        )
    else:
        req_label("Upload .eml File (5 MB Limit)")
        uploaded_eml = st.file_uploader(
            "Upload .eml File (5 MB Limit)",
            type=["eml"],
            label_visibility="collapsed",
        )
        if uploaded_eml is None:
            st.session_state.pop("_eml_sig", None)
        else:
            raw = uploaded_eml.getvalue()
            parsed = None
            if len(raw) > MAX_EML_BYTES:
                st.error("That file is larger than 5 MB, so it wasn't read.")
            else:
                try:
                    parsed = parse_eml(raw)
                except Exception:
                    st.error("Couldn't read that .eml file.")

            if parsed:
                subject, email_body = parsed["subject"], parsed["body"]
                sender_domain = parsed["sender_domain"]
                header_results = parsed["header_results"]
                eml_files = parsed["files"]

                # Prefill the widgets once per newly uploaded file
                sig = (uploaded_eml.name, len(raw))
                if st.session_state.get("_eml_sig") != sig:
                    st.session_state["_eml_sig"] = sig
                    st.session_state["contains_attachment"] = bool(parsed["attachments"])
                    st.session_state["attachment_names"] = "\n".join(parsed["attachments"])
                    ext = os.path.splitext(parsed["attachments"][0])[1].lower().lstrip(".") if parsed["attachments"] else ""
                    st.session_state["attachment_type_sel"] = ext if ext in ["pdf", "docx", "zip", "exe"] else "pdf"
                    if parsed["day"]:
                        st.session_state["day_of_week_sel"] = parsed["day"]
                    if parsed["hour"] is not None:
                        st.session_state["hour_sel"] = next(
                            k for k, v in hour_options.items() if v == parsed["hour"]
                        )

                st.success("Email file loaded. Its subject, content and sender are read automatically.")
                if not email_body.strip():
                    st.warning("No readable text was found in this email, so the analysis may be limited.")

    contains_attachment = st.toggle("Email contains a File Attachment", key="contains_attachment")

    attachment_type = "None"
    attachment_filenames = []

    if contains_attachment:
        req_label("Provide the file type for one of the Attachment(s)")
        attachment_type = st.selectbox(
            "Provide the file type for one of the Attachment(s)",
            ["pdf", "docx", "zip", "exe"],
            key="attachment_type_sel",
            label_visibility="collapsed",
        )

        req_label("Attachment Filenames (One Per Line)")
        filenames_input = st.text_area(
            "Attachment Filenames (One Per Line)",
            key="attachment_names",
            placeholder="Invoice.pdf.exe\nPayment_Confirmation.zip\nReport.docx",
            height=100,
            help="Enter the attachment names exactly as they appear in the email.",
            label_visibility="collapsed",
        )

        attachment_filenames = [n.strip() for n in filenames_input.splitlines() if n.strip()]


    col1, col2, col3, col4 = st.columns(4)
    with col1:
        req_label("Day of Week Sent")
        day_of_week = st.selectbox(
            "Day of Week Sent",
            ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
            key="day_of_week_sel",
            label_visibility="collapsed",
        )
    with col2:
        req_label("Hour Sent")
        selected_hour_label = st.selectbox(
            "Hour Sent",
            list(hour_options.keys()),
            key="hour_sel",
            label_visibility="collapsed",
        )
        hour = hour_options[selected_hour_label]
    with col3:
        req_label("Device Received On")
        device_type = st.selectbox(
            "Device Received On",
            ["Laptop", "Desktop", "Mobile", "Tablet"],
            label_visibility="collapsed",
        )
    with col4:
        req_label("Email Client")
        email_client = st.selectbox(
            "Email Client Received On",
            ["Thunderbird", "Gmail", "Apple Mail", "Yahoo Mail", "Outlook"],
            label_visibility="collapsed",
        )


def result_bar(p_phish: float, title: str = None):
    p_phish = max(0.0, min(1.0, p_phish))
    phish_pct = p_phish * 100
    legit_pct = 100 - phish_pct
    if title is None:
        title = (
            f"{phish_pct:.1f}% Phishing Probability"
            if p_phish >= 0.5
            else f"{legit_pct:.1f}% Legitimacy Probability"
        )
    # The winning side goes first (on the left)
    segments = [("Phishing", phish_pct, "#d93025"), ("Legitimate", legit_pct, "#1e8e3e")]
    if p_phish < 0.5:
        segments.reverse()
    (left_name, left_pct, left_color), (right_name, right_pct, right_color) = segments
    st.markdown(f"#### {title}")
    st.markdown(
        f"""<div style="display:flex;height:26px;border-radius:8px;overflow:hidden;">
<div style="width:{left_pct:.1f}%;background:{left_color};"></div>
<div style="width:{right_pct:.1f}%;background:{right_color};"></div>
</div>
<div style="display:flex;justify-content:space-between;font-size:13px;margin-top:4px;">
<span>{left_name} {left_pct:.1f}%</span><span>{right_name} {right_pct:.1f}%</span>
</div>""",
        unsafe_allow_html=True,
    )


def render_empty_results_placeholder(validation_msg: str = None):
    if validation_msg:
        st.error(validation_msg)
    st.markdown(
        """
        <div class="empty-results-box">
            <div class="empty-results-icon">✉️</div>
            <div class="empty-results-title">No Analysis Performed Yet</div>
            <p class="empty-results-sub">Click <strong>Analyze Email</strong> above to check the email for phishing indicators and view results here.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


REVIEW_THRESHOLD = 0.35

# ---------- Results dashboard (cards) ----------
RESULT_CARD_CSS = """
<style>
    /* Result cards sit inside the results panel, whose inner wrappers are made transparent */
    [class*="st-key-card_"] [class*="st-key-res_"] {
        background-color: rgba(255, 255, 255, 0.78) !important;
        border: 1px solid rgba(15, 23, 42, 0.08) !important;
        border-radius: 14px !important;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.06) !important;
        padding: 1rem 1.1rem !important;
        height: 100%;
    }
    /* Cards in the same row share one height */
    [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(> [class*="st-key-res_"]) {
        flex: 1 1 auto;
    }
    .res-list { margin: 0; padding-left: 1.1rem; font-size: 0.9rem; color: #1f2937; }
    .res-list li { margin: 0 0 0.45rem; line-height: 1.45; }
    .res-list li:last-child { margin-bottom: 0; }
    .res-label { font-size: 0.8rem; font-weight: 600; color: #6b7280; text-transform: uppercase;
                 letter-spacing: 0.04em; margin-bottom: 0.35rem; }
    .res-verdict { display: flex; align-items: center; gap: 0.75rem; }
    .res-verdict-text { font-size: 1.45rem; font-weight: 700; line-height: 1.2; }
    .res-verdict-sub { font-size: 0.88rem; color: #4b5563; margin-top: 0.4rem; }
    .res-kv { display: flex; justify-content: space-between; gap: 0.75rem; font-size: 0.88rem;
              padding: 0.28rem 0; border-bottom: 1px solid rgba(15, 23, 42, 0.06); }
    .res-kv:last-child { border-bottom: none; }
    .res-kv span:first-child { color: #6b7280; white-space: nowrap; }
    .res-kv span:last-child { color: #1f2937; font-weight: 600; text-align: right; overflow-wrap: anywhere; }
    .res-optional { font-size: 0.8rem; font-weight: 600; color: #6b7280; text-transform: uppercase;
                    letter-spacing: 0.04em; margin: 0.6rem 0 0.2rem; }
</style>
"""

VERDICTS = {
    "malicious":    ("Dangerous",       "#c5221f", "VirusTotal flagged part of this email as malicious."),
    "phishing":     ("Likely phishing", "#c5221f", "The AI model thinks this email is phishing."),
    "inconclusive": ("Suspicious",      "#b06000", "The model isn't confident. Review this email carefully."),
    "safe":         ("Looks safe",      "#137333", "No phishing signs found. That isn't a guarantee."),
}


def _card_label(text):
    st.markdown(f'<div class="res-label">{text}</div>', unsafe_allow_html=True)


def _kv_rows(rows):
    st.markdown(
        "".join(f'<div class="res-kv"><span>{html.escape(k)}</span><span>{html.escape(str(v))}</span></div>'
                for k, v in rows),
        unsafe_allow_html=True,
    )


def show_results_dashboard(r):
    st.markdown(RESULT_CARD_CSS, unsafe_allow_html=True)
    p = r["phishing_prob"]
    if r["vt_confirmed"]:
        state = "malicious"
    elif p >= 0.5:
        state = "phishing"
    elif p >= REVIEW_THRESHOLD:
        state = "inconclusive"
    else:
        state = "safe"
    label, color, sub = VERDICTS[state]

    if r["is_flagged"]:
        steps = what_to_do_steps(r["findings"])
    elif state == "inconclusive":
        steps = ["Don't click links or open attachments until you've confirmed with the sender "
                 "another way, like a known phone number.", PREVENT_TIP]
    else:
        steps = ["No action needed, but stay careful with unexpected requests for money, "
                 "passwords or codes.", PREVENT_TIP]

    # Row 1: verdict | what to do | summary
    c1, c2, c3 = st.columns([1, 1.45, 1.15])
    with c1:
        with st.container(key="res_verdict"):
            _card_label("Result")
            st.markdown(
                f'<div class="res-verdict"><span class="res-verdict-text" style="color:{color};">{label}</span></div>'
                f'<div class="res-verdict-sub">{sub}</div>',
                unsafe_allow_html=True,
            )
    with c2:
        with st.container(key="res_todo"):
            _card_label("What to do")
            st.markdown('<ul class="res-list">' + "".join(f"<li>{html.escape(x)}</li>" for x in steps)
                        + "</ul>", unsafe_allow_html=True)
    with c3:
        with st.container(key="res_summary"):
            _card_label("Summary")
            hdr = r["headers"]
            auth = (", ".join(t.replace(": ", " ") for _, t in hdr["auth"])
                    if hdr and hdr["auth"] else "Not checked")
            n_att = len(r["attachments"])
            _kv_rows([
                ("Sender domain", defang_domain(r["domain"]) if r["domain"] else "Not provided"),
                ("Links found", len(r["urls"])),
                ("Attachments", n_att if n_att else ("Yes" if r["has_attachment"] else "None")),
                ("Authentication", auth),
                ("Source", ".eml file" if r["from_eml"] else "Manual entry"),
                ("Scanned", datetime.now(timezone.utc).strftime("%b %d, %Y %H:%M UTC")),
            ])

    # Row 2: phishing likelihood, full width
    with st.container(key="res_likelihood"):
        _card_label("Phishing likelihood")
        if r["vt_confirmed"]:
            result_bar(1.0, title="Flagged by VirusTotal")
            st.caption(f"The AI model alone rated it {p * 100:.1f}% phishing. VirusTotal takes priority.")
        else:
            result_bar(p)

    if r["domain_invalid"]:
        st.warning("The sender domain entered isn't a valid domain, so it wasn't checked.")
    if r["vt_failed"]:
        st.warning(
            f"VirusTotal couldn't check {', '.join(r['vt_failed'])} (rate limit, network issue or missing "
            "API key). Those checks were skipped, so the result above doesn't include them."
        )

    if r["attachments"]:
        with st.container(key="res_attachments"):
            show_attachment_results(r["attachments"])


with st.container(border=True, key="card_results"):
    res_header_col, res_btn_col = st.columns([6, 1], vertical_alignment="center")
    with res_header_col:
        st.subheader("Analysis Results")
    with res_btn_col:
        analyze_clicked = st.button("Analyze Email", type="primary", use_container_width=True)

    progress_slot = st.empty()

    if not analyze_clicked:
        render_empty_results_placeholder()
    elif not subject.strip() and not email_body.strip():
        render_empty_results_placeholder("⚠️ Please enter a subject line and email content, and double-check your other inputs!")
    elif not subject.strip():
        render_empty_results_placeholder("⚠️ Please enter a subject line, and double-check your other inputs!")
    elif not email_body.strip():
        render_empty_results_placeholder("⚠️ Please enter email content, and double-check your other inputs!")
    else:
        with progress_slot.container():
            progress_bar = st.progress(10, text="Extracting links, attachments, and sender domain...")

            combined_text = f"{subject} {email_body}"
            extracted_urls = [
                u.rstrip(".,;:)]}>\"'")
                for u in re.findall(r"https?://[^\s]+|www\.[^\s]+", combined_text)
            ]

            progress_bar.progress(35, text="Checking links, sender domain and attachments with VirusTotal...")
            if extracted_urls:
                vt_flagged, link_error = check_virustotal_links(extracted_urls[:5])
            else:
                vt_flagged, link_error = False, False

            domain = normalize_domain(sender_domain) if sender_domain.strip() else None
            domain_hits, domain_error = check_virustotal_domain(domain) if domain else (0, False)
            domain_flagged = domain_hits >= MIN_MALICIOUS_ENGINES

            attachment_results = []
            file_flagged = False
            file_error = False
            hash_lookups = 0
            for name in attachment_filenames:
                info = eml_files.get(name)
                file_info = None
                if info:
                    file_info = dict(info)
                    if hash_lookups < MAX_HASH_LOOKUPS:
                        hash_lookups += 1
                        hits, known, err = check_virustotal_hash(info["sha256"])
                        file_info.update(vt_hits=hits, vt_known=known, vt_error=err)
                        file_error = file_error or err
                        file_flagged = file_flagged or hits >= MIN_MALICIOUS_ENGINES
                    else:
                        file_info["vt_skipped"] = True
                attachment_results.append(analyze_attachment_filename(name, file_info))

            progress_bar.progress(75, text="Running phishing classification model...")
            phishing_prob = classify_email(
                subject,
                email_body,
                contains_attachment,
                attachment_type,
                day_of_week,
                hour,
                device_type,
                email_client,
            )

            progress_bar.progress(100, text="Finalizing analysis results...")

        # Remove the loading bar once all checks and model inference finish
        progress_slot.empty()

        vt_confirmed = vt_flagged or domain_flagged or file_flagged
        is_flagged = vt_confirmed or phishing_prob >= 0.5
        findings = build_findings(
            combined_text, extracted_urls, contains_attachment, attachment_type,
            domain, domain_hits, attachment_results,
        )

        show_results_dashboard({
            "phishing_prob": phishing_prob, "vt_confirmed": vt_confirmed, "is_flagged": is_flagged,
            "findings": findings, "urls": extracted_urls, "vt_flagged": vt_flagged, "link_error": link_error,
            "domain": domain, "domain_hits": domain_hits, "domain_flagged": domain_flagged,
            "domain_error": domain_error, "domain_invalid": bool(sender_domain.strip()) and domain is None,
            "attachments": attachment_results, "has_attachment": contains_attachment,
            "headers": header_results if input_mode == "Drag & Drop" else None,
            "from_eml": input_mode == "Drag & Drop",
            "vt_failed": [label for label, bad in (
                ("the sender domain", domain_error), ("some links", link_error), ("an attachment", file_error),
            ) if bad],
        })

        if is_flagged or (input_mode == "Drag & Drop" and header_results is not None):
            st.markdown('<div class="res-optional">Optional information</div>', unsafe_allow_html=True)

        if is_flagged:
            with st.expander("MITRE ATT&CK details"):
                show_attack_section(findings)
            with st.expander("MITRE D3FEND framework"):
                rule_ctx = {
                    "sender_domain": domain if domain_flagged else None,
                    "urls": extracted_urls,
                    "hashes": [r["sha256"] for r in attachment_results
                               if r.get("sha256") and (r.get("vt_hits") or 0) >= MIN_MALICIOUS_ENGINES],
                }
                show_defense_section(findings, rule_ctx)
        if input_mode == "Drag & Drop" and header_results is not None:
            with st.expander("Email Header Details (from the .eml file)"):
                show_header_results(header_results)

with st.sidebar:
    st.header("User Guide")
    st.markdown(
        "1. **Enter Email Subject Line:** Type or paste the email's subject line (required).\n"
        "2. **Enter Email Content:** Paste the full email body and keep any links intact (required; short texts under 5 words may limit analysis).\n"
        "3. **Sender Email Domain (optional):** Enter the sender's email address (e.g., `paypa1-secure.com`) to check reputation and lookalike brands.\n"
        "4. **File Attachment options (optional):** Select *Email contains a File Attachment* to choose a file type (`pdf`, `docx`, `zip`, `exe`) and list attachment filenames (one per line).\n"
        "5. **Email & context details:** Select the *Day of Week Sent*, *Hour Sent*, *Device Received On*, and *Email Client Received On*.\n"
        "6. **Analyze Email:** Click **Analyze Email** to run the phishing check and view results."
    )

    st.divider()
    st.header("Results Analysis")
    st.markdown(
        "- *Virustotal Database Check:* The sender domain and all links in the email are checked against a Virustotal database. If the sender domain or any links are found to be malicious, the email returns as phishing probability 100% every time.\n"
        "- *Phishing Probability:* An email with phishing probability of 50% or more is classified as phishing.\n"
        "- *Filename Analysis:* If attachments and their filenames are provided, filename analysis will provide recommendations depending on if the filename seems malicious or not."
        "- *MITRE ATT&CK details / MITRE D3FEND framework:* For advanced users. If an email is detected as phishing, these dropdowns explain the attack techniques found and the defenses MITRE D3FEND links to each one."
    )

    st.divider()
    st.header("Disclaimers")
    st.markdown(
        "- *No Guarantees:* Results are informational and do not guarantee an email is safe or malicious. Users should always use their own judgement before interacting with an email.\n"
        "- *External Connections:* External lookups (such as VirusTotal or MITRE data) may be incomplete or unavailable.\n"
        "- *Copy Paste Guidlines:* While pasting text into the tool, avoid clicking on any links from the email or downloading any attachments. These actions are not required to use the detector."
    )

LOGO_PATH = os.path.join(APP_DIR, "phishing_logo.png")
BG_IMAGE_PATH = os.path.join(APP_DIR, "backgroundwhite.jpg")

bg_css = "background-color: #e9edf2 !important;"
if os.path.exists(BG_IMAGE_PATH):
    bg_b64 = get_base64_image(BG_IMAGE_PATH)
    mime_type, _ = mimetypes.guess_type(BG_IMAGE_PATH)
    if not mime_type:
        mime_type = "image/jpeg"
    bg_css = f"""
        background-image: url("data:{mime_type};base64,{bg_b64}") !important;
        background-size: cover !important;
        background-position: center !important;
        background-repeat: no-repeat !important;
        background-attachment: fixed !important;
    """

st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Agrave+Pro&display=swap');

        html, body, [data-testid="stAppViewContainer"], .stApp,
        h1, h2, h3, h4, h5, h6, p, label, li,
        input, textarea, select, button,
        [data-baseweb="select"], [data-baseweb="input"], [data-baseweb="textarea"],
        [data-testid="stMarkdownContainer"] * {{
            font-family: 'Agrave Pro', sans-serif !important;
            {bg_css}
        }}

        /* Adjust font sizes by +0.5px across text, labels, inputs, and buttons */
        html, body, [data-testid="stAppViewContainer"], .stApp,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stWidgetLabel"] label,
        [data-testid="stRadio"] label,
        [data-testid="stCheckbox"] label,
        [data-testid="stTextInput"] input,
        [data-testid="stTextArea"] textarea,
        [data-testid="stSelectbox"] > div > div,
        button {{
            font-size: calc(1em + 0.5px) !important;
        }}

        /* Prevent background image from repeating on inner text/input elements */
        h1, h2, h3, h4, h5, h6, p, label, li,
        input, textarea, select, button,
        [data-baseweb="select"], [data-baseweb="input"], [data-baseweb="textarea"],
        [data-testid="stMarkdownContainer"] * {{
            background-image: none !important;
        }}

        /* Keep Material icons from turning into text */
        [data-testid="stIconMaterial"],
        .material-symbols-rounded,
        .material-icons {{
            font-family: 'Material Symbols Rounded', 'Material Icons' !important;
            font-size: 1.25rem !important;
        }}

        [data-testid="stHeader"] {{
            background: transparent !important;
        }}
        [data-testid="stSidebar"] {{
            background-color: rgba(175, 185, 195, 0.90) !important;
            backdrop-filter: blur(6px) !important;
            -webkit-backdrop-filter: blur(6px) !important;
            border-right: 1px solid rgba(15, 23, 42, 0.14) !important;
        }}
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }}

        /* Frosted pond-tinted cards */
        [class*="st-key-card_"] {{
            background-color: rgba(222, 240, 244, 0.84) !important;
            backdrop-filter: blur(8px) !important;
            -webkit-backdrop-filter: blur(8px) !important;
            border: 1px solid rgba(255, 255, 255, 0.55) !important;
            outline: none !important;
            border-radius: 16px !important;
            padding: 1.25rem 1.4rem !important;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.10) !important;
            margin-bottom: 1rem;
        }}

        /* Transparent inner wrappers inside cards so white strips don't appear */
        [class*="st-key-card_"] > div,
        [class*="st-key-card_"] [data-testid="stVerticalBlock"],
        [class*="st-key-card_"] [data-testid="stVerticalBlockBorderWrapper"],
        [class*="st-key-card_"] [data-testid="stHorizontalBlock"],
        [class*="st-key-card_"] [data-testid="stColumn"],
        [class*="st-key-card_"] [data-testid="stElementContainer"],
        [class*="st-key-card_"] [data-testid="stMarkdownContainer"],
        [class*="st-key-card_"] [data-testid="stRadio"] > div {{
            background-color: transparent !important;
            background: transparent !important;
            border: none !important;
            outline: none !important;
            box-shadow: none !important;
        }}

        /* High-contrast text for readability over frosted/sidebar surfaces */
        [data-testid="stSidebar"],
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] li,
        [data-testid="stSidebar"] label,
        [class*="st-key-card_"] p,
        [class*="st-key-card_"] li,
        [class*="st-key-card_"] label,
        .req-label,
        .empty-results-sub {{
            color: #0f172a !important;
        }}

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [class*="st-key-card_"] h1,
        [class*="st-key-card_"] h2,
        [class*="st-key-card_"] h3,
        .empty-results-title {{
            color: #0a362a !important;
        }}

        /* Primary button ("Analyze Email") in #115240 with crisp white text */
        [data-testid="stBaseButton-primary"],
        button[kind="primary"] {{
            background-color: #115240 !important;
            border-color: #115240 !important;
            color: #ffffff !important;
        }}
        [data-testid="stBaseButton-primary"] *,
        button[kind="primary"] * {{
            color: #ffffff !important;
        }}
        [data-testid="stBaseButton-primary"]:hover,
        button[kind="primary"]:hover {{
            background-color: #0d3f31 !important;
            border-color: #0d3f31 !important;
            color: #ffffff !important;
        }}
        [data-testid="stBaseButton-primary"]:hover *,
        button[kind="primary"]:hover * {{
            color: #ffffff !important;
        }}

        /* Toggle slider ("Email contains a File Attachment") in #115240 when active */
        [data-testid="stCheckbox"] input[type="checkbox"]:checked + div,
        [data-testid="stCheckbox"] input[type="checkbox"]:checked ~ div,
        [data-testid="stCheckbox"] [role="switch"][aria-checked="true"] > div:first-child,
        [data-testid="stCheckbox"] [role="checkbox"][aria-checked="true"] > div:first-child {{
            background-color: #115240 !important;
            border-color: #115240 !important;
        }}
        [data-testid="stCheckbox"] input[type="checkbox"]:checked + div > div,
        [data-testid="stCheckbox"] input[type="checkbox"]:checked ~ div > div,
        [data-testid="stCheckbox"] [role="switch"][aria-checked="true"] > div:first-child > div,
        [data-testid="stCheckbox"] [role="checkbox"][aria-checked="true"] > div:first-child > div {{
            background-color: #ffffff !important;
        }}
        [data-testid="stCheckbox"] [aria-checked="true"] [style*="rgb(255, 75, 75)"],
        [data-testid="stCheckbox"] [aria-checked="true"] [style*="#ff4b4b"],
        [data-testid="stCheckbox"] [aria-checked="true"] [style*="#FF4B4B"],
        [data-testid="stCheckbox"] [aria-checked="true"] [style*="rgb(246, 51, 102)"],
        [data-testid="stCheckbox"] [aria-checked="true"] [style*="#f63366"] {{
            background-color: #115240 !important;
            border-color: #115240 !important;
        }}
        [data-testid="stCheckbox"] input[type="checkbox"] {{
            accent-color: #115240 !important;
        }}

        /* Keep inputs, textareas, and selectboxes legible */
        [data-testid="stTextInput"] input,
        [data-testid="stTextArea"] textarea {{
            background-color: rgba(243, 245, 248, 0.95) !important;
            color: #0f172a !important;
            border: 1px solid #dfe4ec !important;
            border-radius: 10px !important;
        }}
        [data-testid="stSelectbox"] > div > div {{
            background-color: rgba(243, 245, 248, 0.95) !important;
            color: #0f172a !important;
            border-radius: 10px !important;
        }}

        /* Required red asterisk label */
        .req-label {{
            font-size: 0.9375rem !important;
            font-weight: 500;
            margin-bottom: 0.25rem;
            line-height: 1.4;
        }}
        .req-star {{
            color: #d93025;
            font-weight: 700;
        }}

        /* Empty results placeholder blends directly into the frosted card */
        .empty-results-box {{
            background-color: transparent !important;
            border: none !important;
            padding: 2rem 1rem;
            text-align: center;
            color: #0f172a;
            margin-top: 0.5rem;
        }}
        .empty-results-icon {{
            font-size: 2.25rem;
            line-height: 1;
            margin-bottom: 0.6rem;
        }}
        .empty-results-title {{
            font-size: 1.0625rem !important;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }}
        .empty-results-sub {{
            font-size: 0.9rem !important;
            margin: 0;
        }}

        footer,
        [data-testid="stFooter"],
        [data-testid="stStatusWidget"] {{
            visibility: hidden !important;
            display: none !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)