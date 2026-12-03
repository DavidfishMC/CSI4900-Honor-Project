import re
import streamlit as st
import pandas as pd
from src.detector import load_model
import joblib
import ijson
import base64
@@ -12,9 +11,11 @@
from transformers import DistilBertModel, DistilBertTokenizer
from difflib import SequenceMatcher
from transformers import AutoModel, AutoTokenizer
import tempfile
from email import policy
from email.parser import BytesParser
import mimetypes
from html.parser import HTMLParser
from email.utils import parseaddr, parsedate_to_datetime

APP_DIR = os.path.dirname(os.path.abspath(__file__))

@@ -779,60 +780,193 @@ def get_base64_image(image_path: str) -> str:
}


def save_and_parse_eml(uploaded_file):
    tmp_path = None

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
    """Advisory header checks -> [(level, text)], level in pass/fail/warn/info.
    Strings are fixed text, allowlisted tokens, or defanged [\\w.-] domains."""
    out = []
    ar = str(msg.get("authentication-results") or "")   # topmost one

    if not ar:
        out.append(("info", "No Authentication-Results header found, so SPF, DKIM and DMARC "
                            "results can't be shown for this email."))
    else:
        spf = _auth_value(ar, "spf", _SPF_OK)
        dkim = _auth_value(ar, "dkim", _DKIM_OK)
        dmarc = _auth_value(ar, "dmarc", _DMARC_OK)

        for name, val in (("SPF", spf), ("DKIM", dkim), ("DMARC", dmarc)):
            if val == "pass":
                out.append(("pass", f"{name}: pass"))
            elif val in ("fail", "softfail", "permerror"):
                out.append(("fail", f"{name}: {val}"))
            else:
                out.append(("info", f"{name}: {val}"))

        m = re.search(r"\bp=([a-z]+)", ar, re.I)
        if m and m.group(1).lower() in _POLICY_OK:
            out.append(("info", f"DMARC policy is p={m.group(1).lower()}. That is the sender domain "
                                "owner's instruction for mail that fails, not this email's result."))

        if sender_domain:
            m = re.search(r"smtp\.mailfrom=(?:[^@\s;]*@)?([\w.-]+)", ar, re.I)
            if spf == "pass" and m and not _aligned(m.group(1), sender_domain):
                out.append(("warn", f"SPF passed for a different domain ({defang_domain(m.group(1).lower())}) "
                                    "than the From domain."))
            m = re.search(r"header\.d=([\w.-]+)", ar, re.I)
            if dkim == "pass" and m and not _aligned(m.group(1), sender_domain):
                out.append(("warn", f"DKIM passed for a different domain ({defang_domain(m.group(1).lower())}) "
                                    "than the From domain."))

    _, reply_addr = parseaddr(str(msg.get("reply-to") or ""))
    if "@" in reply_addr and sender_domain:
        rd = reply_addr.rsplit("@", 1)[-1].lower()
        if re.fullmatch(r"[\w.-]+", rd) and not _aligned(rd, sender_domain):
            out.append(("warn", f"Replies go to a different domain ({defang_domain(rd)}) than the sender."))

    disp, _ = parseaddr(str(msg.get("from") or ""))
    disp_l = disp.lower()
    m = re.search(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)", disp_l)
    if m and sender_domain and not _aligned(m.group(1), sender_domain):
        out.append(("warn", f"The display name contains an email address on a different domain "
                            f"({defang_domain(m.group(1))})."))
    for brand in BRANDS:
        if brand in disp_l and sender_domain and brand not in sender_domain:
            out.append(("warn", f"The display name mentions '{brand}', but the sender domain doesn't."))
            break

    return out


def parse_eml(data: bytes):
    """Parse an .eml fully in memory. Never writes, runs or uploads the file."""
    msg = BytesParser(policy=policy.default).parsebytes(data)

    subject = str(msg.get("subject") or "").strip()

    _, from_addr = parseaddr(str(msg.get("from") or ""))
    sender_domain = from_addr.rsplit("@", 1)[-1].strip().lower() if "@" in from_addr else ""
    if not re.fullmatch(r"[\w.-]+", sender_domain or "x"):
        sender_domain = ""

    plain_parts, html_parts, attachments = [], [], []
    for part in msg.walk():
        if part.is_multipart():
            continue
        disposition = part.get_content_disposition()
        filename = part.get_filename()
        if disposition == "attachment" or (filename and disposition != "inline"):
            attachments.append((filename or "(unnamed)").strip())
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
        with tempfile.NamedTemporaryFile(delete=False, suffix=".eml") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        with open(tmp_path, "rb") as f:
            msg = BytesParser(policy=policy.default).parse(f)

        parsed_subject = (msg.get("subject") or "").strip()

        from_header = msg.get("from") or ""
        parsed_domain = ""
        if "@" in from_header:
            parsed_domain = from_header.split("@")[-1].strip().strip(">").strip()

        body_parts = []
        parsed_attachments = []

        if msg.is_multipart():
            for part in msg.walk():
                disposition = part.get_content_disposition()
                filename = part.get_filename()
                if disposition == "attachment" or filename:
                    if filename:
                        parsed_attachments.append(filename.strip())
                    continue
                ctype = part.get_content_type()
                if ctype == "text/plain":
                    try:
                        body_parts.append(part.get_content())
                    except Exception:
                        pass
                elif ctype == "text/html" and not body_parts:
                    try:
                        html_txt = re.sub(r"<[^>]+>", " ", part.get_content())
                        body_parts.append(re.sub(r"\s+", " ", html_txt).strip())
                    except Exception:
                        pass
        else:
            try:
                body_parts.append(msg.get_content())
            except Exception:
                pass
        dt = parsedate_to_datetime(str(msg.get("date")))
        day, hour = dt.strftime("%A"), dt.hour       # local time as written in the header
    except Exception:
        pass

    return {
        "subject": subject or "(no subject)",
        "body": body,
        "sender_domain": sender_domain,
        "attachments": attachments,
        "day": day,
        "hour": hour,
        "header_results": analyze_email_headers(msg, sender_domain),
    }


        parsed_body = "\n".join(p.strip() for p in body_parts if p and p.strip()).strip()
        return parsed_subject, parsed_body, parsed_domain, parsed_attachments
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
def show_header_results(results):
    for level, text in results:
        if level == "pass":
            st.success(text)
        elif level == "fail":
            st.error(text)
        elif level == "warn":
            st.warning(text)
        else:
            st.info(text)
    st.caption(
        "Advisory only: these checks never change the verdict. The receiving mail server writes "
        "these results and they can be forged if the mail wasn't delivered through a trusted server. "
        "The app reads the results; it does not re-verify DNS records or signatures."
    )


def req_label(text: str):
@@ -845,7 +979,14 @@ def req_label(text: str):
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
with st.container(border=True, key="card_inputs"):
    # Header row: Subheader on the left, Clear Text button on the top-right
    header_col, btn_col = st.columns([6, 1], vertical_alignment="center")
@@ -868,15 +1009,15 @@ def clear_email_text():
    subject = ""
    email_body = ""
    sender_domain = ""
    eml_attachments = []
    header_results = None

    if input_mode == "Manual Input":
        req_label("Enter Email Subject Line")
        subject = st.text_input(
            "Enter Email Subject Line",
            placeholder="e.g., URGENT: Verify your account",
            label_visibility="collapsed",
            key="manual_subject",  # <-- Links this box to clear_email_text()
            key="manual_subject",
        )

        req_label("Enter Email Content")
@@ -885,92 +1026,99 @@ def clear_email_text():
            height=220,
            placeholder="e.g., Your account has been locked until further notice.",
            label_visibility="collapsed",
            key="manual_body",     # <-- Links this box to clear_email_text()
            key="manual_body",
        )

        sender_domain = st.text_input(
            "Sender Email Domain (Optional)",
            placeholder="e.g. paypa1-secure.com",
        )
    else:
        req_label("Upload .eml File (200 MB Limit)")
        req_label("Upload .eml File (5 MB Limit)")
        uploaded_eml = st.file_uploader(
            "Upload .eml File (200 MB Limit)",
            "Upload .eml File (5 MB Limit)",
            type=["eml"],
            label_visibility="collapsed",
        )
        if uploaded_eml is not None:
            subject, email_body, sender_domain, eml_attachments = save_and_parse_eml(uploaded_eml)
            st.caption(
                f"Loaded `{uploaded_eml.name}` — Subject: **{subject or '(none)'}** | "
                f"Sender domain: **{sender_domain or '(none)'}** | "
                f"Attachments found: **{len(eml_attachments)}**"
            )

    email = f"Subject: {subject}\n\n{email_body}" if subject else email_body

    contains_attachment = st.toggle(
        "Email contains a File Attachment",
        value=bool(eml_attachments) if input_mode == "Drag & Drop" else False,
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
        default_att_names = "\n".join(eml_attachments) if (input_mode == "Drag & Drop" and eml_attachments) else ""
        default_att_type = "pdf"
        if eml_attachments:
            ext = os.path.splitext(eml_attachments[0])[1].lower().lstrip(".")
            if ext in ["pdf", "docx", "zip", "exe"]:
                default_att_type = ext

        req_label("Provide the file type for one of the Attachment(s)")
        attachment_type = st.selectbox(
            "Provide the file type for one of the Attachment(s)",
            ["pdf", "docx", "zip", "exe"],
            index=["pdf", "docx", "zip", "exe"].index(default_att_type),
            key="attachment_type_sel",
            label_visibility="collapsed",
        )

        req_label("Attachment Filenames (One Per Line)")
        filenames_input = st.text_area(
            "Attachment Filenames (One Per Line)",
            value=default_att_names,
            key="attachment_names",
            placeholder="Invoice.pdf.exe\nPayment_Confirmation.zip\nReport.docx",
            height=100,
            help="Enter the attachment names exactly as they appear in the email.",
            label_visibility="collapsed",
        )

        attachment_filenames = [
            name.strip()
            for name in filenames_input.splitlines()
            if name.strip()
        ]
        attachment_filenames = [n.strip() for n in filenames_input.splitlines() if n.strip()]

    hour_options = {
        "12:00 AM (Midnight)": 0, "1:00 AM": 1, "2:00 AM": 2, "3:00 AM": 3,
        "4:00 AM": 4, "5:00 AM": 5, "6:00 AM": 6, "7:00 AM": 7,
        "8:00 AM": 8, "9:00 AM": 9, "10:00 AM": 10, "11:00 AM": 11,
        "12:00 PM (Noon)": 12, "1:00 PM": 13, "2:00 PM": 14, "3:00 PM": 15,
        "4:00 PM": 16, "5:00 PM": 17, "6:00 PM": 18, "7:00 PM": 19,
        "8:00 PM": 20, "9:00 PM": 21, "10:00 PM": 22, "11:00 PM": 23,
    }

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
@@ -1146,6 +1294,9 @@ def render_empty_results_placeholder(validation_msg: str = None):
                    attachment_results,
                )
                show_attack_section(findings)
        if input_mode == "Drag & Drop" and header_results is not None:
            with st.expander("Email Header Details (from the .eml file)"):
                show_header_results(header_results)

with st.sidebar:
    st.header("User Guide")
@@ -1174,24 +1325,10 @@ def render_empty_results_placeholder(validation_msg: str = None):
        "- *External Connections:* External lookups (such as VirusTotal or MITRE data) may be incomplete or unavailable.\n"
        "- *Copy Paste Guidlines:* While pasting text into the tool, avoid clicking on any links from the email or downloading any attachments. These actions are not required to use the detector."
    )
    
import mimetypes

LOGO_PATH = os.path.join(APP_DIR, "phishing_logo.png")
BG_IMAGE_PATH = os.path.join(APP_DIR, "fish_background.png")

st.set_page_config(
    page_title="Aruka: Phishing Email Detector",
    page_icon=LOGO_PATH if os.path.exists(LOGO_PATH) else "🎣",
    layout="wide",
)


def get_base64_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode()


bg_css = "background-color: #e9edf2 !important;"
if os.path.exists(BG_IMAGE_PATH):
    bg_b64 = get_base64_image(BG_IMAGE_PATH)
@@ -1209,14 +1346,14 @@ def get_base64_image(image_path: str) -> str:
st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Share+Tech&display=swap');
        @import url('https://fonts.googleapis.com/css2?family=Agrave+Pro&display=swap');

        html, body, [data-testid="stAppViewContainer"], .stApp,
        h1, h2, h3, h4, h5, h6, p, label, li,
        input, textarea, select, button,
        [data-baseweb="select"], [data-baseweb="input"], [data-baseweb="textarea"],
        [data-testid="stMarkdownContainer"] * {{
            font-family: 'Share Tech', sans-serif !important;
            font-family: 'Agrave Pro', sans-serif !important;
            {bg_css}
        }}