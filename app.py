import json
import os
from pathlib import Path
import re
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

BASE_DIR = Path(__file__).parent
DEFAULT_DATA_FILE = BASE_DIR / "ai_challan_dataset.json"
DEFAULT_PORTAL_URL = "https://echallan.parivahan.gov.in"
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def _get_secret_value(key: str) -> str:
    try:
        val = st.secrets.get(key)
        if isinstance(val, str):
            return val.strip().strip('"').strip("'")
    except (StreamlitSecretNotFoundError, KeyError, FileNotFoundError, AttributeError):
        pass
    return ""


ADMIN_PIN = _get_secret_value("ADMIN_PIN") or os.getenv("ADMIN_PIN", "2026")

st.set_page_config(
    page_title="AI E-Challan Management System",
    page_icon="🚗",
    layout="wide",
)

# Dark civic-tech styling with high contrast across cards, inputs, and chat
st.markdown(
    """
    <style>
        .stApp, [data-testid="stAppViewContainer"] {
            background-color: #0B0F17 !important;
            color: #F8FAFC !important;
        }
        [data-testid="stHeader"] {
            background-color: #0B0F17 !important;
        }
        [data-testid="stSidebar"], [data-testid="stSidebar"] > div {
            background-color: #111827 !important;
            border-right: 1px solid #1F2937 !important;
        }
        .hero-card {
            background: #111827;
            border: 1px solid #1F2937;
            border-left: 4px solid #E11D48;
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 14px;
        }
        .hero-title {
            font-size: 1.75rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0 0 4px 0;
        }
        .hero-sub {
            font-size: 0.92rem;
            color: #94A3B8;
            margin: 0;
        }
        [data-testid="stMetric"] {
            background-color: #111827 !important;
            border: 1px solid #1F2937 !important;
            border-radius: 12px;
            padding: 14px 16px;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #111827 !important;
            border: 1px solid #1F2937 !important;
            border-radius: 12px !important;
            padding: 10px 14px;
            margin-bottom: 10px;
        }
        .stButton > button[kind="primary"],
        button[data-testid="stBaseButton-primaryFormSubmit"] {
            background-color: #E11D48 !important;
            color: #FFFFFF !important;
            border: 1px solid #E11D48 !important;
            font-weight: 600 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def normalize_plate(text: str) -> str:
    return "".join(ch for ch in (text or "").upper() if ch.isalnum())


def contains_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097F" for ch in (text or ""))


def resolve_hidden_api_key() -> str:
    """Loads API key server-side from secrets or env; never exposed in UI."""
    for secret_key in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = _get_secret_value(secret_key)
        if val:
            return val
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        cleaned = (os.getenv(env_name) or "").strip().strip('"').strip("'")
        if cleaned:
            return cleaned
    return ""


def to_english_display(text: str, model_name: str = DEFAULT_GEMINI_MODEL) -> str:
    cleaned = (text or "").strip()
    if not cleaned or not contains_devanagari(cleaned):
        return cleaned

    api_key = resolve_hidden_api_key()
    if api_key and genai is not None and types is not None:
        try:
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(
                model=model_name,
                contents=f"Translate or rewrite strictly in natural English:\n{cleaned}",
                config=types.GenerateContentConfig(temperature=0.0),
            )
            out = (getattr(resp, "text", None) or "").strip()
            if out and not contains_devanagari(out):
                return out
        except Exception:
            pass
    return cleaned


@st.cache_data(show_spinner=False)
def load_dataset(path_str: str, mtime: float) -> dict:
    _ = mtime
    p = Path(path_str)
    if not p.exists():
        p = DEFAULT_DATA_FILE
    if not p.exists():
        return {
            "schema_version": "ai-guidance-v1",
            "dataset_label": "Empty Fallback Dataset",
            "official_portal_url": DEFAULT_PORTAL_URL,
            "guidance_playbooks": {},
            "vehicles": [],
        }
    return json.loads(p.read_text(encoding="utf-8"))


def get_active_dataset(custom_path: str) -> tuple[dict, str]:
    candidate = Path((custom_path or "").strip() or str(DEFAULT_DATA_FILE))
    target = candidate if candidate.exists() else DEFAULT_DATA_FILE
    mtime = target.stat().st_mtime if target.exists() else 0.0
    return load_dataset(str(target), mtime), str(target)


def smart_local_guide(
    question: str,
    vehicle_obj: dict | None,
    all_vehicles: list[dict],
    playbooks: dict,
    portal_url: str,
) -> str:
    q = (question or "").strip()
    ql = q.lower()

    mentioned_vehicle = vehicle_obj
    plate_tokens = re.findall(r"[A-Za-z]{2}\d{1,2}[A-Za-z]{1,3}\d{3,4}", q.upper())
    if plate_tokens:
        target_plate = normalize_plate(plate_tokens[0])
        found = next(
            (v for v in all_vehicles if normalize_plate(v.get("vehicle_number", "")) == target_plate),
            None,
        )
        if found:
            mentioned_vehicle = found

    if re.fullmatch(r"(hi|hello|hey|yo|good morning|good afternoon|good evening)[!. ]*", ql):
        active_label = mentioned_vehicle.get("vehicle_number") if mentioned_vehicle else "none selected"
        return (
            f"Hello! I am your AI E-Challan & Traffic Guide (active vehicle: **{active_label}**). "
            "Ask about pending fines, court challans, disputes, Virtual Court/Lok Adalat steps, "
            "or general traffic rules."
        )

    if any(k in ql for k in ("what can you do", "help", "features", "how does this work")):
        return (
            "I can help with:\n"
            "- **Vehicle lookups:** Totals, pending/court/paid challans, offenses, dates, and RTO offices.\n"
            "- **Cross-vehicle stats:** Comparing unpaid balances across the loaded dataset.\n"
            "- **Disputes & courts:** Wrong-plate camera challans, Virtual Court, and Lok Adalat basics.\n"
            f"- **Portal checks:** Official verification guidance at {portal_url}."
        )

    if any(k in ql for k in ("all vehicles", "every vehicle", "compare", "highest", "most expensive", "dataset")):
        if not all_vehicles:
            return "No vehicles are loaded in the active dataset."
        rows = []
        for v in all_vehicles:
            chs = v.get("challans", [])
            unpaid = sum(float(c.get("amount_inr", 0)) for c in chs if c.get("status") != "Paid")
            rows.append((v.get("vehicle_number", "N/A"), len(chs), unpaid, v.get("rto_office", "N/A")))
        highest = max(rows, key=lambda r: r[2])
        summary = "\n".join(
            f"- **{num}** ({rto}): {cnt} challan(s), ₹{unpaid:,.0f} unpaid"
            for num, cnt, unpaid, rto in rows
        )
        return (
            f"Dataset overview ({len(rows)} vehicles):\n{summary}\n"
            f"Highest unpaid balance: **{highest[0]}** (₹{highest[2]:,.0f})."
        )

    if mentioned_vehicle:
        v_num = mentioned_vehicle.get("vehicle_number", "N/A")
        v_class = mentioned_vehicle.get("vehicle_class", "N/A")
        rto = mentioned_vehicle.get("rto_office", "N/A")
        challans = mentioned_vehicle.get("challans", [])

        pending = [c for c in challans if c.get("status") == "Pending"]
        court = [c for c in challans if c.get("status") == "Court"]
        paid = [c for c in challans if c.get("status") == "Paid"]
        unpaid_total = sum(float(c.get("amount_inr", 0)) for c in challans if c.get("status") != "Paid")
        all_total = sum(float(c.get("amount_inr", 0)) for c in challans)

        if any(k in ql for k in ("court", "lok adalat", "judge", "magistrate")):
            if court:
                lines = [
                    f"- **{c.get('challan_number')}** ({c.get('offense')}, ₹{float(c.get('amount_inr', 0)):,.0f} on {c.get('date')} at {c.get('location')})"
                    for c in court
                ]
                steps = playbooks.get("Court", {}).get("steps", [])
                steps_txt = "\n".join(f"  - {s}" for s in steps)
                return (
                    f"Court-referred challans for **{v_num}** ({rto}):\n"
                    + "\n".join(lines)
                    + (f"\nRecommended actions:\n{steps_txt}" if steps_txt else "")
                    + f"\nVerify on {portal_url}."
                )
            return f"**{v_num}** has no court-referred challans in the current dataset."

        if any(k in ql for k in ("paid", "receipt", "settled")):
            if paid:
                lines = [
                    f"- **{c.get('challan_number')}** ({c.get('offense')}, ₹{float(c.get('amount_inr', 0)):,.0f} on {c.get('date')})"
                    for c in paid
                ]
                return f"Paid challans for **{v_num}**:\n" + "\n".join(lines)
            return f"**{v_num}** has no paid challans recorded in the dataset."

        if any(k in ql for k in ("total", "amount", "fine", "pay", "payment", "due", "pending", "balance")):
            breakdown = ", ".join(
                f"{c.get('challan_number')}: ₹{float(c.get('amount_inr', 0)):,.0f} ({c.get('status')})"
                for c in challans
            ) or "none"
            return (
                f"For **{v_num}** ({v_class}, {rto}):\n"
                f"- **Pending:** {len(pending)} | **Court:** {len(court)} | **Paid:** {len(paid)}\n"
                f"- **Unpaid total:** ₹{unpaid_total:,.0f} (All records: ₹{all_total:,.0f})\n"
                f"- **Items:** {breakdown}\n"
                f"Confirm live status before paying at {portal_url}."
            )

        if any(k in ql for k in ("offense", "violation", "why", "reason", "detail", "summary", "list", "challan", "rto", "class")):
            if not challans:
                return f"No challans are listed for **{v_num}** in the active dataset."
            items = [
                f"- **{c.get('challan_number')}**: {c.get('offense')} — ₹{float(c.get('amount_inr', 0)):,.0f} "
                f"[{c.get('status')}] on {c.get('date')} ({c.get('location')}). Hint: {c.get('ai_hint', 'N/A')}"
                for c in challans
            ]
            return f"Challan records for **{v_num}** ({v_class}, {rto}):\n" + "\n".join(items)

    if any(k in ql for k in ("wrong", "dispute", "fake", "contest", "grievance", "not me", "mistake")):
        return (
            "If a challan looks incorrect or belongs to another vehicle:\n"
            "1. Save screenshots of the challan number, timestamp, location, and camera evidence.\n"
            "2. Collect proof of actual location (FASTag logs, GPS/trip history, parking/toll/service receipts).\n"
            f"3. Check grievance/dispute options on {portal_url} or contact the issuing traffic police/RTO.\n"
            "4. If forwarded to Virtual Court, track the case status instead of assuming normal checkout."
        )

    if "virtual court" in ql or "lok adalat" in ql:
        return (
            "- **Virtual Court:** Online traffic court flow where eligible challans can be contested or settled digitally.\n"
            "- **Lok Adalat:** Periodic dispute-resolution sittings where eligible pending/court challans can be resolved.\n"
            f"Always confirm your challan number on {portal_url} and official notices."
        )

    active_plate = vehicle_obj.get("vehicle_number") if vehicle_obj else "none selected"
    return (
        f"Here is a direct guide answer for **{q}** (active vehicle: **{active_plate}**):\n"
        f"- Verify live challans, photos, and receipts on {portal_url}.\n"
        "- Ask about totals, court items, disputes, or mention a plate such as `HR26DK1234`, `RJ14CV8821`, or `DL10AB1234`.\n"
        "- For open-ended generative answers, configure a valid server-side `GEMINI_API_KEY` in `.streamlit/secrets.toml` or environment variables."
    )


def _build_gemini_contents(
    question: str,
    vehicle_obj: dict | None,
    all_vehicles: list[dict],
    playbooks: dict,
    chat_history: list[dict],
) -> list[types.Content]:
    contents: list[types.Content] = []
    for msg in chat_history[-8:]:
        role = "user" if msg.get("role") == "user" else "model"
        raw_text = (msg.get("content") or "").split("\n\n`Mode:")[0].strip()
        if raw_text:
            contents.append(
                types.Content(role=role, parts=[types.Part.from_text(text=raw_text)])
            )

    compact_vehicles = [
        {
            "vehicle_number": v.get("vehicle_number"),
            "rto_office": v.get("rto_office"),
            "challans_count": len(v.get("challans", [])),
            "unpaid_inr": sum(
                float(c.get("amount_inr", 0))
                for c in v.get("challans", [])
                if c.get("status") != "Paid"
            ),
        }
        for v in all_vehicles
    ]
    context_block = (
        f"Active vehicle dataset record: {json.dumps(vehicle_obj)}\n"
        f"All vehicles summary: {json.dumps(compact_vehicles)}\n"
        f"Guidance playbooks: {json.dumps(playbooks)}\n"
    )
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=f"{context_block}Current user question: {question}")],
        )
    )
    return contents


def ask_ai_guide(
    question: str,
    vehicle_obj: dict | None,
    all_vehicles: list[dict],
    playbooks: dict,
    chat_history: list[dict],
    model_name: str = DEFAULT_GEMINI_MODEL,
    portal_url: str = DEFAULT_PORTAL_URL,
) -> tuple[str, str]:
    api_key = resolve_hidden_api_key()

    if api_key and genai is not None and types is not None:
        system_msg = (
            "You are an AI Traffic & E-Challan Guide inside a vehicle management app. "
            "Answer ALL user questions accurately and concisely—whether about the active vehicle, "
            "cross-vehicle dataset stats, Virtual Court/Lok Adalat, disputes, traffic laws, or "
            "general knowledge. Reply ONLY in clear, natural English. "
            f"Never invent fake payment links; only reference {portal_url} for official challan checks/payments."
        )
        try:
            client = genai.Client(api_key=api_key)
            contents = _build_gemini_contents(
                question, vehicle_obj, all_vehicles, playbooks, chat_history
            )
            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_msg,
                    temperature=0.3,
                ),
            )
            text = (getattr(resp, "text", None) or "").strip()
            if text and contains_devanagari(text):
                fix_resp = client.models.generate_content(
                    model=model_name,
                    contents=f"Rewrite this strictly in clear English:\n{text}",
                    config=types.GenerateContentConfig(temperature=0.0),
                )
                rewritten = (getattr(fix_resp, "text", None) or "").strip()
                if rewritten and not contains_devanagari(rewritten):
                    text = rewritten
            if text:
                return text, "AI Guide (Live)"
        except Exception:
            pass

    return (
        smart_local_guide(question, vehicle_obj, all_vehicles, playbooks, portal_url),
        "AI Guide (Dataset + Rules)",
    )


# Session state initialization
st.session_state.setdefault("admin_unlocked", False)
st.session_state.setdefault("history", [])
st.session_state.setdefault("chat", [])
st.session_state.setdefault("active_plate", "HR26DK1234")

with st.sidebar:
    st.header("Dataset & Admin")
    dataset_input = st.text_input("Dataset JSON Path", value=str(DEFAULT_DATA_FILE))
    data, resolved_dataset_path = get_active_dataset(dataset_input)
    enforce_en_display = st.checkbox("Force English display on dataset text", value=True)

    st.divider()
    if not st.session_state["admin_unlocked"]:
        pin = st.text_input("Admin PIN (Only You)", type="password")
        if st.button("Unlock History & Dataset View", use_container_width=True):
            if pin == ADMIN_PIN:
                st.session_state["admin_unlocked"] = True
                st.rerun()
            else:
                st.error("Incorrect PIN")
    else:
        if st.button("Lock Admin", use_container_width=True):
            st.session_state["admin_unlocked"] = False
            st.rerun()
        st.subheader("Private Search History")
        if st.session_state["history"]:
            st.dataframe(st.session_state["history"][-15:], use_container_width=True, hide_index=True)
        else:
            st.caption("No lookups recorded yet.")
        st.subheader("Dataset Info")
        st.json(
            {
                "path": resolved_dataset_path,
                "schema": data.get("schema_version"),
                "label": data.get("dataset_label"),
                "vehicles_count": len(data.get("vehicles", [])),
            }
        )

portal_url = data.get("official_portal_url") or DEFAULT_PORTAL_URL
vehicles = data.get("vehicles", [])
playbooks = data.get("guidance_playbooks", {})

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">AI-Based Vehicle E-Challan Management System</div>
        <p class="hero-sub">
            Enter a registration number to inspect challans, read AI guidance, and open the official Parivahan portal.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.link_button("Open Official Parivahan Portal", portal_url)

tab_lookup, tab_chat = st.tabs(["Challan Lookup", "AI Guide Chat"])

with tab_lookup:
    col_in, col_btn = st.columns([4, 1])
    with col_in:
        plate_input = st.text_input(
            "Vehicle Number Plate",
            value=st.session_state["active_plate"],
            label_visibility="collapsed",
            placeholder="Enter plate (e.g., HR26DK1234)",
        )
    with col_btn:
        check_clicked = st.button("Check Challans", type="primary", use_container_width=True)

    plate = normalize_plate(plate_input)
    match = next(
        (v for v in vehicles if normalize_plate(v.get("vehicle_number", "")) == plate),
        None,
    )

    if check_clicked:
        st.session_state["active_plate"] = plate
        st.session_state["history"].append({"plate": plate, "found": bool(match)})

    if len(plate) < 6:
        st.error("Please enter a valid vehicle registration number (at least 6 alphanumeric characters).")
    elif not match:
        sample_plates = ", ".join(
            f"`{v.get('vehicle_number')}`" for v in vehicles[:4] if v.get("vehicle_number")
        )
        msg = f"`{plate}` was not found in the active dataset."
        if sample_plates:
            msg += f" Try: {sample_plates}."
        st.warning(msg)
    else:
        challans = match.get("challans", [])
        pending_amt = sum(float(c.get("amount_inr", 0)) for c in challans if c.get("status") == "Pending")
        pending_count = sum(1 for c in challans if c.get("status") == "Pending")

        m1, m2, m3 = st.columns(3)
        m1.metric("Vehicle", match.get("vehicle_number", plate))
        m2.metric("Pending Challans", pending_count)
        m3.metric("Pending Total (INR)", f"₹{pending_amt:,.0f}")

        st.info(
            f"Class: **{match.get('vehicle_class', 'N/A')}** · RTO: **{match.get('rto_office', 'N/A')}**"
        )

        for ch in challans:
            status = ch.get("status", "Pending")
            pb = playbooks.get(status, {})
            hint = ch.get("ai_hint", "")
            if enforce_en_display and hint:
                hint = to_english_display(hint, DEFAULT_GEMINI_MODEL)

            with st.container(border=True):
                top_l, top_r = st.columns([4, 1])
                top_l.markdown(
                    f"**{ch.get('challan_number', 'N/A')}** — {ch.get('offense', 'Violation')} (`{status}`)"
                )
                top_r.markdown(f"**₹{float(ch.get('amount_inr', 0)):,.0f}**")
                st.caption(f"Date: {ch.get('date', 'N/A')} · Location: {ch.get('location', 'N/A')}")
                if hint:
                    st.info(f"AI Hint: {hint}")
                if pb:
                    goal = pb.get("goal", "")
                    if enforce_en_display and goal:
                        goal = to_english_display(goal, DEFAULT_GEMINI_MODEL)
                    if goal:
                        st.write(f"**Goal:** {goal}")
                    for step in pb.get("steps", []):
                        step_txt = (
                            to_english_display(step, DEFAULT_GEMINI_MODEL)
                            if enforce_en_display
                            else step
                        )
                        st.write(f"- {step_txt}")
                    for q in pb.get("questions", []):
                        q_txt = (
                            to_english_display(q, DEFAULT_GEMINI_MODEL)
                            if enforce_en_display
                            else q
                        )
                        st.caption(f"Follow-up check: {q_txt}")

with tab_chat:
    active_match = next(
        (
            v
            for v in vehicles
            if normalize_plate(v.get("vehicle_number", ""))
            == normalize_plate(st.session_state["active_plate"])
        ),
        None,
    )

    hdr_l, hdr_r = st.columns([5, 1])
    hdr_l.subheader("AI Guide Chat (English)")
    if hdr_r.button("Clear Chat", use_container_width=True):
        st.session_state["chat"] = []
        st.rerun()

    chat_box = st.container(height=360, border=True)
    with chat_box:
        if not st.session_state["chat"]:
            st.caption("Ask anything about challans, court rules, disputes, or traffic laws.")
        for msg in st.session_state["chat"]:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

    with st.form("ai_guide_form", clear_on_submit=True):
        f_col, b_col = st.columns([5, 1])
        q_input = f_col.text_input(
            "Ask AI Guide",
            placeholder="Ask about challans, court rules, disputes, or traffic laws...",
            label_visibility="collapsed",
        )
        submitted = b_col.form_submit_button("Send", type="primary", use_container_width=True)

    if submitted and q_input.strip():
        question = q_input.strip()
        history_snapshot = list(st.session_state["chat"])
        st.session_state["chat"].append({"role": "user", "content": question})
        with st.spinner("Checking AI Guide..."):
            ans, mode = ask_ai_guide(
                question=question,
                vehicle_obj=active_match,
                all_vehicles=vehicles,
                playbooks=playbooks,
                chat_history=history_snapshot,
                model_name=DEFAULT_GEMINI_MODEL,
                portal_url=portal_url,
            )
        st.session_state["chat"].append({"role": "assistant", "content": f"{ans}\n\n`Mode: {mode}`"})
        st.rerun()