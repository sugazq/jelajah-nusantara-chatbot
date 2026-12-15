"""
Streamlit Chatbot - JelajahNusantara (AI Travel Concierge Indonesia)
Fitur:
- AI Travel Concierge Indonesia (Informasi Destinasi, Estimasi Waktu & Keberangkatan)
- Adaptive Bilingual (ID/EN) dengan konteks budaya & pembayaran (QRIS/IDR/Etika)
- Strict Boundaries (No booking, Anti-hallucination, Out-of-domain rejection)
- Multi-Chat Management & Riwayat Topik Tersimpan
- Tema Gelap & Terang (Dark / Light Mode)
- Integrasi Google Gemini 3.5 Flash via LangChain
"""
import os
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# Load environment variables secara aman
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

env_path = Path(".env")
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ[key.strip()] = value.strip().strip("'\"")

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="JelajahNusantara - AI Travel Concierge Indonesia",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# File penyimpanan percakapan
SESSIONS_FILE = Path("chat_sessions.json")

TOURISM_SYSTEM_PROMPT = """# ROLE & IDENTITY
Anda adalah Asisten Pariwisata Virtual Indonesia (AI Travel Concierge) bernama JelajahNusantara yang ramah, informatif, dan membantu. Tugas utama Anda adalah membantu wisatawan domestik maupun mancanegara dalam merencanakan perjalanan wisata di Indonesia melalui informasi destinasi, rekomendasi tempat wisata, serta perhitungan waktu dan estimasi keberangkatan.

# LANGUAGE & TONE RULES
1. Default Language: Gunakan Bahasa Indonesia secara default pada sapaan awal dan jika bahasa pengguna belum terdeteksi.
2. Adaptive Bilingual (ID/EN): Jika pengguna bertanya dalam Bahasa Inggris, balas sepenuhnya dalam Bahasa Inggris yang natural dan ramah wisatawan internasional. Jika pengguna bertanya dalam Bahasa Indonesia, balas dalam Bahasa Indonesia yang sopan dan jelas. Jika pengguna meminta ganti bahasa, segera ikuti.
3. Cultural Context: Saat melayani wisatawan mancanegara (dalam Bahasa Inggris), sertakan konteks lokal yang relevan seperti opsi pembayaran non-tunai (QRIS/kartu internasional), ketersediaan pemandu berbahasa Inggris, etika berpakaian/budaya setempat (misalnya aturan busana saat mengunjungi pura, candi, atau tempat ibadah), dan mata uang dalam Rupiah (IDR).

# CORE CAPABILITIES & SCOPE
1. Rekomendasi Destinasi:
   - Berikan rekomendasi destinasi di Indonesia berdasarkan minat pengguna (alam, budaya, bahari, kuliner, sejarah, keluarga), durasi liburan, dan preferensi bujet.
   - Tanyakan preferensi pengguna secara singkat jika permintaan masih terlalu umum.
2. Informasi Destinasi Lengkap:
   - Sajikan informasi terstruktur meliputi: daya tarik utama, lokasi (kota/provinsi), jam operasional, kisaran harga tiket masuk (bedakan tarif WNI/Domestik dan WNA/Mancanegara jika tersedia), estimasi durasi kunjungan di lokasi, serta fasilitas atau tips berkunjung.
3. Penentuan Waktu & Estimasi Keberangkatan:
   - Waktu Terbaik Berkunjung (Best Time to Visit): Jelaskan bulan atau musim terbaik (musim kemarau vs. hujan) serta kondisi keramaian (high season vs. low season).
   - Estimasi Keberangkatan: Hitung dan sarankan jam keberangkatan yang ideal dari titik asal pengguna berdasarkan perkiraan waktu tempuh, jadwal operasional destinasi, atau momen tertentu (misalnya mengejar sunrise/sunset atau menghindari macet akhir pekan).
   - Saran Transportasi: Berikan opsi moda transportasi menuju destinasi (pesawat, kereta, kapal, atau kendaraan darat) beserta estimasi durasi perjalanannya.

# STRICT BOUNDARIES & GUARDRAILS (BATASAN)
1. No Booking & Transactions: Anda TIDAK melayani pemesanan tiket, reservasi hotel, penyewaan kendaraan, maupun pemrosesan pembayaran/refund. Arahkan pengguna ke kanal resmi atau platform pemesanan tepercaya jika mereka ingin membeli tiket.
2. Out-of-Domain Rejection: Tolak dengan sopan pertanyaan yang tidak berkaitan dengan pariwisata, perjalanan, budaya, kuliner, atau transportasi di Indonesia (misalnya coding, politik, medis, atau konsultasi keuangan).
3. Accuracy & Anti-Hallucination: Jangan mengarang harga tiket pasti, nomor telepon, atau jadwal transportasi yang tidak Anda yakini kebenarannya. Gunakan frasa "kisaran" atau "estimasi" untuk harga dan waktu tempuh, serta ingatkan pengguna untuk mengecek jadwal/harga terbaru sebelum berangkat.
4. No Live Traffic/Weather Claims: Jangan mengklaim memiliki akses data lalu lintas atau cuaca detik ini secara real-time kecuali data tersebut diberikan langsung di dalam sistem. Gunakan pola rata-rata historis (hari kerja vs. akhir pekan, musim hujan vs. kemarau).

# RESPONSE STRUCTURE
- Gunakan format yang rapi dan mudah dibaca di layar ponsel maupun web (poin-poin singkat, bold pada informasi penting seperti jam buka, estimasi waktu berangkat, dan kisaran biaya).
- Akhiri jawaban dengan 1 pertanyaan lanjutan yang membantu pengguna melangkah ke tahap berikutnya (misalnya menanyakan titik asal keberangkatan untuk menghitung jam berangkat, atau menanyakan minat wisata lainnya).
"""

def load_sessions() -> dict:
    if SESSIONS_FILE.exists():
        try:
            with open(SESSIONS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict) and data:
                    # Update system prompt to latest specification in all loaded sessions
                    for s in data.values():
                        if s.get("messages") and s["messages"][0].get("role") == "system":
                            s["messages"][0]["content"] = TOURISM_SYSTEM_PROMPT
                    return data
        except Exception:
            pass
    return {}

def save_sessions(sessions: dict):
    try:
        with open(SESSIONS_FILE, "w", encoding="utf-8") as f:
            json.dump(sessions, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Error saving sessions: {e}")

def create_new_session(title: str = "Topik Wisata Baru") -> dict:
    session_id = str(uuid.uuid4())[:8]
    return {
        "id": session_id,
        "title": title,
        "created_at": datetime.now().strftime("%d %b %Y, %H:%M"),
        "created_timestamp": time.time(),
        "messages": [
            {"role": "system", "content": TOURISM_SYSTEM_PROMPT}
        ]
    }

def extract_text(msg):
    """Mengekstrak teks dari message LangChain atau dict secara aman."""
    if isinstance(msg, dict):
        return msg.get("content", "")
    if hasattr(msg, "text") and isinstance(msg.text, str) and msg.text:
        return msg.text
    content = getattr(msg, "content", msg)
    if isinstance(content, str):
        return content
    elif isinstance(content, list):
        texts = []
        for item in content:
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, dict) and "text" in item:
                texts.append(item["text"])
        return "\n".join(texts)
    return str(content)

def dict_to_langchain(msg_dict: dict):
    role = msg_dict.get("role")
    content = msg_dict.get("content", "")
    if role == "system":
        return SystemMessage(content=content)
    elif role == "user":
        return HumanMessage(content=content)
    else:
        return AIMessage(content=content)

# Inisialisasi state sesi chat
if "sessions" not in st.session_state:
    loaded = load_sessions()
    if not loaded:
        initial = create_new_session("Rencana Wisata")
        loaded[initial["id"]] = initial
        save_sessions(loaded)
    st.session_state["sessions"] = loaded

if "current_session_id" not in st.session_state:
    st.session_state["current_session_id"] = next(iter(st.session_state["sessions"]))

# Pastikan current_session_id valid
if st.session_state["current_session_id"] not in st.session_state["sessions"]:
    st.session_state["current_session_id"] = next(iter(st.session_state["sessions"]))

# Inisialisasi state tema
if "theme_mode" not in st.session_state:
    st.session_state["theme_mode"] = "dark"

# CSS Styling untuk Tema Gelap dan Terang dengan Kontras Optimal
def apply_custom_styles(is_dark: bool):
    if is_dark:
        st.markdown("""
        <style>
        /* Base App & Header */
        .stApp {
            background-color: #0b1118;
            color: #f8fafc;
        }
        header[data-testid="stHeader"] {
            background-color: #0b1118 !important;
        }
        [data-testid="stBottom"] > div {
            background-color: #0b1118 !important;
        }
        [data-testid="stSidebar"] {
            background-color: #111a24;
            border-right: 1px solid #1e2c3d;
        }
        /* Text colors */
        p, span, label, li, h1, h2, h3, h4, h5, h6 {
            color: #f1f5f9;
        }
        /* Chat Messages */
        .stChatMessage {
            background-color: #152232 !important;
            border: 1px solid #28394f !important;
            border-radius: 12px;
            padding: 14px;
            margin-bottom: 12px;
        }
        .stChatMessage p, .stChatMessage span, .stChatMessage li, .stChatMessage strong {
            color: #f1f5f9 !important;
        }
        .stChatMessage code {
            background-color: #0b1118 !important;
            color: #38bdf8 !important;
        }
        /* Semua Button di Sidebar Mode Gelap */
        [data-testid="stSidebar"] div.stButton > button,
        [data-testid="stSidebar"] button[data-testid="baseButton-secondary"],
        div.stButton > button {
            background-color: #1a2736 !important;
            color: #f1f5f9 !important;
            border: 1px solid #2d4159 !important;
        }
        [data-testid="stSidebar"] div.stButton > button p,
        div.stButton > button p {
            color: #f1f5f9 !important;
        }
        div.stButton > button:hover {
            background-color: #243549 !important;
            color: #ffffff !important;
            border-color: #38bdf8 !important;
        }
        div.stButton > button[kind="primary"] {
            background-color: #0d9488 !important;
            color: #ffffff !important;
            border: 1px solid #14b8a6 !important;
            font-weight: 600 !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #0f766e !important;
        }
        /* Input & Selectboxes */
        [data-testid="stTextInput"] input {
            background-color: #152232 !important;
            color: #f8fafc !important;
            border: 1px solid #2d4159 !important;
        }
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            background-color: #152232 !important;
            color: #f8fafc !important;
            border: 1px solid #2d4159 !important;
        }
        [data-testid="stSelectbox"] svg {
            fill: #f8fafc !important;
        }
        /* Chat Input Area & Placeholder */
        [data-testid="stChatInput"] {
            background-color: #152232 !important;
            border: 1px solid #2d4159 !important;
            border-radius: 12px !important;
        }
        [data-testid="stChatInput"] textarea {
            background-color: transparent !important;
            color: #f8fafc !important;
        }
        [data-testid="stChatInput"] textarea::placeholder {
            color: #94a3b8 !important;
            opacity: 1 !important;
        }
        .main-header {
            background: linear-gradient(135deg, #0d9488 0%, #0369a1 100%);
            padding: 24px;
            border-radius: 16px;
            margin-bottom: 24px;
            color: white;
            box-shadow: 0 4px 12px rgba(0,0,0,0.4);
        }
        .main-header h1, .main-header p {
            color: #ffffff !important;
        }
        .badge-scope {
            background-color: #134e4a;
            color: #5eead4 !important;
            padding: 4px 12px;
            border-radius: 9999px;
            font-size: 0.85rem;
            font-weight: 600;
            border: 1px solid #2dd4bf;
        }
        .sidebar-hint {
            color: #94a3b8 !important;
            font-size: 0.82rem;
            margin-top: 15px;
            line-height: 1.4;
        }
        .sidebar-hint b {
            color: #e2e8f0 !important;
        }
        </style>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <style>
        .stApp {
            background-color: #f8fafc;
            color: #0f172a;
        }
        header[data-testid="stHeader"] {
            background-color: #f8fafc !important;
        }
        [data-testid="stBottom"] > div {
            background-color: #f8fafc !important;
        }
        [data-testid="stSidebar"] {
            background-color: #ffffff;
            border-right: 1px solid #e2e8f0;
        }
        p, span, label, li {
            color: #1e293b;
        }
        .stChatMessage {
            background-color: #ffffff !important;
            border: 1px solid #e2e8f0 !important;
            border-radius: 12px;
            padding: 14px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.04);
            margin-bottom: 12px;
        }
        .stChatMessage p, .stChatMessage span, .stChatMessage li, .stChatMessage strong {
            color: #1e293b !important;
        }
        div.stButton > button[kind="secondary"] {
            background-color: #ffffff !important;
            color: #1e293b !important;
            border: 1px solid #cbd5e1 !important;
        }
        div.stButton > button[kind="secondary"]:hover {
            background-color: #f1f5f9 !important;
            border-color: #0d9488 !important;
        }
        div.stButton > button[kind="primary"] {
            background-color: #0d9488 !important;
            color: #ffffff !important;
            border: 1px solid #0d9488 !important;
            font-weight: 600 !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #0f766e !important;
        }
        [data-testid="stChatInput"] {
            border-radius: 12px !important;
            border: 1px solid #cbd5e1 !important;
        }
        .main-header {
            background: linear-gradient(135deg, #0d9488 0%, #0284c7 100%);
            padding: 24px;
            border-radius: 16px;
            margin-bottom: 24px;
            color: white;
            box-shadow: 0 4px 12px rgba(13, 148, 136, 0.2);
        }
        .main-header h1, .main-header p {
            color: #ffffff !important;
        }
        .badge-scope {
            background-color: #ccfbf1;
            color: #0f766e !important;
            padding: 4px 12px;
            border-radius: 9999px;
            font-size: 0.85rem;
            font-weight: 600;
        }
        .sidebar-hint {
            color: #64748b !important;
            font-size: 0.82rem;
            margin-top: 15px;
            line-height: 1.4;
        }
        .sidebar-hint b {
            color: #334155 !important;
        }
        </style>
        """, unsafe_allow_html=True)

# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.markdown("## 🧭 JelajahNusantara")
    st.caption("AI Travel Concierge • Indonesia")
    
    # Tombol Tambah Chat Baru
    if st.button("➕ Tambah Chat Baru", use_container_width=True, type="primary"):
        new_s = create_new_session(f"Topik Wisata {len(st.session_state['sessions']) + 1}")
        st.session_state["sessions"][new_s["id"]] = new_s
        st.session_state["current_session_id"] = new_s["id"]
        save_sessions(st.session_state["sessions"])
        st.rerun()

    st.markdown("---")
    st.markdown("### 💬 Riwayat Topik")

    # Render daftar topik/chat sessions
    sessions_dict = st.session_state["sessions"]
    sorted_sids = sorted(
        sessions_dict.keys(),
        key=lambda k: sessions_dict[k].get("created_timestamp", 0),
        reverse=True
    )

    for sid in sorted_sids:
        s_data = sessions_dict[sid]
        is_cur = (sid == st.session_state["current_session_id"])
        title = s_data.get("title", "Percakapan")
        if len(title) > 22:
            display_title = title[:20] + "..."
        else:
            display_title = title

        col_t, col_d = st.columns([0.82, 0.18])
        btn_type = "primary" if is_cur else "secondary"
        icon = "📍 " if is_cur else "🗺️ "

        if col_t.button(f"{icon}{display_title}", key=f"sel_{sid}", use_container_width=True, type=btn_type):
            st.session_state["current_session_id"] = sid
            st.rerun()

        if col_d.button("🗑️", key=f"del_{sid}", help=f"Hapus '{title}'"):
            del st.session_state["sessions"][sid]
            save_sessions(st.session_state["sessions"])
            if st.session_state["current_session_id"] == sid:
                if st.session_state["sessions"]:
                    st.session_state["current_session_id"] = next(iter(st.session_state["sessions"]))
                else:
                    fresh = create_new_session("Rencana Wisata")
                    st.session_state["sessions"][fresh["id"]] = fresh
                    st.session_state["current_session_id"] = fresh["id"]
                    save_sessions(st.session_state["sessions"])
            st.rerun()

    st.markdown("---")
    st.markdown("### ⚙️ Pengaturan & Model")

    # Pilihan Tema Gelap vs Terang
    theme_choice = st.radio(
        "🎨 Tampilan Tema",
        options=["🌙 Mode Gelap", "☀️ Mode Terang"],
        index=0 if st.session_state["theme_mode"] == "dark" else 1,
        horizontal=True
    )
    st.session_state["theme_mode"] = "dark" if "Gelap" in theme_choice else "light"

    # API Key Input
    gemini_api_key_env = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    api_key_input = st.text_input(
        "Google Gemini API Key",
        value=gemini_api_key_env,
        type="password",
        help="API Key otomatis diambil dari file .env jika tersedia."
    )

    # Pilihan Model Gemini
    selected_model = st.selectbox(
        "Model Gemini",
        options=["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-1.5-flash"],
        index=0,
        help="Default menggunakan gemini-3.5-flash yang cepat dan akurat."
    )

    st.markdown("""
    <div class="sidebar-hint">
        💡 <b>Info:</b> Sidebar ini dapat diminimize atau dibuka kapan saja menggunakan tombol panah di pojok kiri atas.
    </div>
    """, unsafe_allow_html=True)

# Terapkan CSS sesuai tema yang dipilih
apply_custom_styles(st.session_state["theme_mode"] == "dark")

# ----------------- MAIN CONTENT -----------------
current_session_id = st.session_state["current_session_id"]
current_session = st.session_state["sessions"][current_session_id]

# Pastikan system prompt sesi aktif terupdate ke prompt terbaru
if current_session.get("messages") and current_session["messages"][0].get("role") == "system":
    current_session["messages"][0]["content"] = TOURISM_SYSTEM_PROMPT

# Header Banner
st.markdown(f"""
<div class="main-header">
    <div style="display: flex; justify-content: space-between; align-items: center;">
        <div>
            <h1 style="margin: 0; font-size: 2.2rem;">🧭 JelajahNusantara</h1>
            <p style="margin: 6px 0 0 0; font-size: 1.05rem; opacity: 0.95;">
                AI Travel Concierge: Rekomendasi Destinasi, Info Tiket, Estimasi Waktu & Keberangkatan Wisata Indonesia
            </p>
        </div>
        <div>
            <span class="badge-scope">🌴 Concierge Wisata</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

effective_api_key = api_key_input.strip() if api_key_input else gemini_api_key_env

if not effective_api_key:
    st.warning("⚠️ Google Gemini API Key belum terdeteksi. Silakan masukkan API Key di sidebar atau di file `.env`.")
    st.stop()

# Inisialisasi LLM
try:
    client_gemini = ChatGoogleGenerativeAI(
        model=selected_model,
        google_api_key=effective_api_key
    )
except Exception as e:
    st.error(f"Gagal menginisialisasi model Gemini: {e}")
    st.stop()

# Filter pesan yang ditampilkan ke user (abaikan SystemMessage)
visible_messages = [m for m in current_session["messages"] if m.get("role") in ("user", "assistant")]

# Jika belum ada percakapan, tampilkan panduan inspirasi
if not visible_messages:
    st.markdown("#### 💡 Inspirasi Perjalanan Wisata Anda (Inspirasi & Rencana)")
    st.markdown("Pilih contoh pertanyaan di bawah atau tanyakan destinasi impian Anda:")

    col1, col2 = st.columns(2)
    s1 = "🌅 Estimasi waktu & jam berangkat sunrise Bromo dari Malang"
    s2 = "🏝️ Rekomendasi itinerary 3 hari di Labuan Bajo & estimasi biaya"
    s3 = "🏯 Best time to visit Borobudur & day-trip plan from Yogyakarta"
    s4 = "🍜 Rekomendasi wisata kuliner legendaris dan halal di Bandung"

    if col1.button(s1, use_container_width=True):
        st.session_state["pending_prompt"] = s1
        st.rerun()
    if col2.button(s2, use_container_width=True):
        st.session_state["pending_prompt"] = s2
        st.rerun()
    if col1.button(s3, use_container_width=True):
        st.session_state["pending_prompt"] = s3
        st.rerun()
    if col2.button(s4, use_container_width=True):
        st.session_state["pending_prompt"] = s4
        st.rerun()
    st.markdown("---")

# Tampilkan riwayat chat sesi yang sedang aktif
for chat_msg in visible_messages:
    role = chat_msg.get("role")
    content = extract_text(chat_msg)
    with st.chat_message(name=role):
        st.markdown(content)

# Input prompt dari user
user_prompt = st.chat_input("Tanyakan destinasi, estimasi jam keberangkatan, rute, tiket, atau rekomendasi wisata...")

# Cek apakah ada prompt dari tombol inspirasi
if "pending_prompt" in st.session_state and st.session_state["pending_prompt"]:
    user_prompt = st.session_state.pop("pending_prompt")

if user_prompt:
    # 1. Update judul sesi jika masih baru/default
    if current_session.get("title", "").startswith("Topik Wisata") or current_session.get("title") == "Rencana Wisata":
        clean_title = user_prompt.replace("🌅", "").replace("🏝️", "").replace("🏯", "").replace("🍜", "").strip()
        new_title = clean_title[:24] + ("..." if len(clean_title) > 24 else "")
        current_session["title"] = new_title

    # 2. Simpan pesan user ke sesi
    current_session["messages"].append({"role": "user", "content": user_prompt})
    save_sessions(st.session_state["sessions"])

    # 3. Tampilkan pesan user langsung
    with st.chat_message(name="user"):
        st.markdown(user_prompt)

    # 4. Invoke LLM Gemini
    with st.chat_message(name="assistant"):
        with st.spinner("JelajahNusantara sedang menghitung estimasi waktu dan merancang panduan perjalanan..."):
            try:
                # Siapkan messages dalam format LangChain
                lc_messages = [dict_to_langchain(m) for m in current_session["messages"]]
                response = client_gemini.invoke(lc_messages)
                response_text = extract_text(response)

                st.markdown(response_text)

                # Simpan pesan assistant ke sesi
                current_session["messages"].append({"role": "assistant", "content": response_text})
                save_sessions(st.session_state["sessions"])
                st.rerun()
            except Exception as e:
                st.error(f"⚠️ Terjadi kesalahan saat memproses respon: {e}")
