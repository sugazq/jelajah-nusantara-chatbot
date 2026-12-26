"""
Streamlit Chatbot - JelajahNusantara (AI Travel Concierge Indonesia)
Fitur:
- Landing Page Modern dengan Navbar Ceramic & Peta 3D Interaktif Indonesia
- AI Travel Concierge Indonesia (Destinasi, Rute, Tiket WNI/WNA, Estimasi Keberangkatan)
- Adaptive Bilingual (ID/EN) & Konteks Budaya/Pembayaran Lokal
- Multi-Chat Management, Pencarian Riwayat, Pin, Rename & Export PDF per Sesi
- Single Dark Ceramic Theme dengan Kustomisasi Warna Aksen RGB
- Auto-Fallback Model Gemini & Animasi Loading Camper Mengitari Bumi
- Kembali ke Beranda lewat Klik Logo/Judul Sidebar dengan Overlay Konfirmasi
"""
import base64
import colorsys
import html
import io
import json
import math
import os
import re
import time
import urllib.parse
import uuid
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image
from fpdf import FPDF
import streamlit as st
import streamlit.components.v1 as components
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

# File penyimpanan percakapan & aset ilustrasi
SESSIONS_FILE = Path("chat_sessions.json")
CAMPER_IMG_PATH = Path("assets/camper_world.png")
EMBLEM_IMG_PATH = Path("assets/logo_emblem.png")
LOGO_IMG_PATH = Path("assets/logo_camper.png")
USER_AVATAR_PATH = Path("assets/user_vacation.png")
BG_MAP_PATH = Path("assets/bg_indonesia_batik.jpg")

MODEL_OPTIONS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
]

ORIGIN_HUBS = {
    "Jakarta": {"lat": -6.20, "lon": 106.85},
    "Bandung": {"lat": -6.91, "lon": 107.61},
    "Yogyakarta": {"lat": -7.80, "lon": 110.36},
    "Surabaya": {"lat": -7.25, "lon": 112.75},
    "Malang": {"lat": -7.98, "lon": 112.63},
    "Denpasar (Bali)": {"lat": -8.65, "lon": 115.22},
    "Medan": {"lat": 3.59, "lon": 98.67},
    "Makassar": {"lat": -5.14, "lon": 119.43},
    "Balikpapan": {"lat": -1.24, "lon": 116.83},
}

DESTINATION_SPOTS = {
    "Yogyakarta & Borobudur": {"lat": -7.61, "lon": 110.20, "dur": "3D 2N", "mode": "Kereta / Pesawat", "tag": "Budaya & Sejarah"},
    "Bali (Ubud & Uluwatu)": {"lat": -8.51, "lon": 115.26, "dur": "4D 3N", "mode": "Pesawat / Ferry", "tag": "Bahari & Budaya"},
    "Gunung Bromo (Jawa Timur)": {"lat": -7.94, "lon": 112.95, "dur": "2D 1N", "mode": "Kereta + Jeep 4x4", "tag": "Alam & Sunrise"},
    "Labuan Bajo & Komodo (NTT)": {"lat": -8.49, "lon": 119.88, "dur": "3D 2N", "mode": "Pesawat + Phinisi", "tag": "Bahari & Eksotis"},
    "Raja Ampat (Papua Barat Daya)": {"lat": -0.45, "lon": 130.52, "dur": "5D 4N", "mode": "Pesawat + Speedboat", "tag": "Diving & Kepulauan"},
    "Danau Toba (Sumatera Utara)": {"lat": 2.68, "lon": 98.85, "dur": "3D 2N", "mode": "Pesawat + Darat", "tag": "Alam & Danau"},
    "Lombok & Mandalika (NTB)": {"lat": -8.89, "lon": 116.29, "dur": "3D 2N", "mode": "Pesawat / Fast Boat", "tag": "Pantai & Sirkuit"},
    "Bunaken (Sulawesi Utara)": {"lat": 1.62, "lon": 124.76, "dur": "3D 2N", "mode": "Pesawat + Perahu", "tag": "Snorkeling & Laut"},
    "Belitung (Bangka Belitung)": {"lat": -2.74, "lon": 107.63, "dur": "3D 2N", "mode": "Pesawat", "tag": "Pantai Granit"},
    "Kawah Ijen (Banyuwangi)": {"lat": -8.06, "lon": 114.24, "dur": "2D 1N", "mode": "Kereta / Pesawat", "tag": "Blue Fire & Kawah"},
    "Kepulauan Derawan (Kaltim)": {"lat": 2.28, "lon": 118.24, "dur": "4D 3N", "mode": "Pesawat + Speedboat", "tag": "Penyu & Laguna"},
    "Dataran Tinggi Dieng (Jateng)": {"lat": -7.21, "lon": 109.91, "dur": "2D 1N", "mode": "Kereta / Mobil", "tag": "Pegunungan & Candi"},
}

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="JelajahNusantara - AI Travel Concierge Indonesia",
    page_icon=str(EMBLEM_IMG_PATH) if EMBLEM_IMG_PATH.exists() else "🧭",
    layout="wide",
    initial_sidebar_state="expanded"
)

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


def get_tourism_system_prompt(lang: str = "id") -> str:
    """Mengembalikan system prompt sesuai bahasa pilihan pengguna (tetap adaptif ID/EN)."""
    if lang == "en":
        return TOURISM_SYSTEM_PROMPT.replace(
            "1. Default Language: Gunakan Bahasa Indonesia secara default pada sapaan awal dan jika bahasa pengguna belum terdeteksi.",
            "1. Default Language: Always respond in natural, friendly English by default unless the user explicitly writes in Indonesian or asks to switch to Indonesian.",
        )
    return TOURISM_SYSTEM_PROMPT


UI_TEXTS = {
    "id": {
        "brand_home_help": "Klik untuk kembali ke Beranda",
        "new_chat": "＋ Chat baru",
        "new_topic_prefix": "Topik Wisata",
        "default_session_title": "Rencana Wisata",
        "search_placeholder": "🔍 Cari riwayat topik...",
        "group_pinned": "Disematkan",
        "group_today": "Hari Ini",
        "group_earlier": "Sebelumnya",
        "no_search_match": "Tidak ada riwayat topik yang cocok.",
        "pop_help": "Opsi percakapan",
        "pop_export_pdf": "📤 Export PDF",
        "pop_pin": "📌 Sematkan",
        "pop_unpin": "📌 Lepas sematan",
        "pop_rename": "✏️ Ganti nama",
        "pop_delete": "🗑️ Hapus",
        "rename_new": "Nama baru",
        "rename_save": "Simpan",
        "rename_cancel": "Batal",
        "settings_expander": "⚙️ Pengaturan & Preferensi",
        "accent_label": "Warna Aksen (RGB)",
        "accent_help": "Pilih warna RGB untuk mengganti warna aksen aplikasi.",
        "quick_pick": "Pilihan cepat:",
        "preset_names": ["Ungu", "Biru", "Toska", "Hijau", "Pink"],
        "lang_label": "🌐 Bahasa / Language",
        "lang_help": "Pilih bahasa antarmuka aplikasi dan bahasa bawaan asisten AI.",
        "model_label": "Model Gemini",
        "model_help": "Otomatis beralih ke model cadangan bila kuota harian model penuh.",
        "footer_sub": "AI Travel Concierge • Bahasa Indonesia",
        "loader_new_chat": "Menyiapkan ruang percakapan baru",
        "loader_load_chat": "Memuat riwayat percakapan",
        "loader_pin": "Memperbarui sematan topik",
        "loader_delete": "Menghapus topik percakapan",
        "loader_rename": "Menyimpan nama topik",
        "loader_accent": "Menerapkan warna aksen pilihan Anda",
        "loader_preset_fmt": "Mengubah warna aksen ke {name}",
        "loader_lang": "Mengganti bahasa ke Bahasa Indonesia",
        "loader_model_fmt": "Mengaktifkan model {model}",
        "loader_home": "Kembali ke Beranda JelajahNusantara",
        "loader_prep_q": "Mempersiapkan pertanyaan wisata",
        "api_missing": "⚠️ Google Gemini API Key belum terdeteksi di file `.env`.",
        "hero_sub": "Halo, Traveler",
        "hero_main": "Mau jelajah ke mana hari ini?",
        "saved_prompts": "✨ Inspirasi wisata",
        "cards": [
            ("**🌅 Sunrise Bromo**\n\nEstimasi waktu tempuh & jam berangkat ideal dari Malang.", "🌅 Estimasi waktu & jam berangkat sunrise Bromo dari Malang"),
            ("**🏝️ Labuan Bajo 3H2M**\n\nRekomendasi itinerary 3 hari, aktivitas bahari & estimasi biaya.", "🏝️ Rekomendasi itinerary 3 hari di Labuan Bajo & estimasi biaya"),
            ("**🏯 Wisata Borobudur**\n\nWaktu terbaik ke Borobudur & rencana wisata harian dari Yogyakarta.", "🏯 Waktu terbaik ke Borobudur & rencana wisata harian dari Yogyakarta"),
        ],
        "footer_disclaimer": "JelajahNusantara • Info tiket & estimasi perjalanan bersifat kisaran, cek jadwal resmi sebelum berangkat.",
        "chat_input": "Tanyakan destinasi, jam berangkat, rute, atau rekomendasi wisata Indonesia...",
        "chat_loader": "JelajahNusantara sedang menyiapkan rekomendasi & estimasi perjalanan",
        "fallback_note_fmt": "_*(Catatan: kuota model sebelumnya sedang penuh, dijawab otomatis menggunakan `{model}`)*_",
        "err_quota": "⚠️ Kuota gratis (Free Tier) harian Gemini API sedang penuh untuk semua model. Silakan coba lagi setelah reset kuota atau gunakan API key dengan kuota aktif.",
        "err_generic": "⚠️ Terjadi kesalahan saat memproses respon:",
        "exit_warn": "Apakah Anda yakin ingin keluar dari mode <b>AI Concierge Chatbot</b>?",
        "exit_note": "Bila Anda keluar kembali ke halaman utama, <b>sesi percakapan saat ini akan hilang dan tidak tersimpan</b>.",
        "exit_stay": "Batal, Tetap di Chat",
        "exit_leave": "Ya, Keluar ke Beranda",
        "del_warn_fmt": "Apakah Anda yakin ingin menghapus sesi obrolan <b>\"{title}\"</b>?",
        "del_note": "Riwayat percakapan ini berisi <b>{count} pesan</b> dan akan <b>dihapus secara permanen</b>.",
        "del_cancel": "Batal",
        "del_confirm": "Ya, Hapus Sesi",
        "exp_warn_fmt": "Siap mengekspor percakapan <b>\"{title}\"</b> ke dokumen PDF.",
        "exp_note_fmt": "Nama file: <b>jelajah_{sid}.pdf</b> • Total pesan: <b>{count}</b>. Klik tombol di bawah untuk mengunduh salinan obrolan Anda.",
        "exp_cancel": "Tutup",
        "exp_download": "📥 Unduh File PDF",
        "exp_done_msg": "✅ File PDF berhasil disiapkan dan mulai diunduh.",
        "nav_beranda": "Beranda",
        "nav_destinasi": "Destinasi",
        "nav_fitur": "Fitur",
        "nav_tentang": "Tentang",
        "nav_cta": "✦ AI Concierge",
        "loader_open_tab_fmt": "Membuka halaman {label}",
        "loader_open_ai": "Membuka AI Travel Concierge",
        "lp_tag": "✦ Perencanaan perjalanan berbasis AI",
        "lp_hero_top": "Rencanakan Perjalanan Indonesia",
        "lp_hero_grad": "dengan AI",
        "lp_hero_sub": "Asisten perjalanan cerdas untuk destinasi, rute, estimasi keberangkatan, dan inspirasi wisata Indonesia.",
        "lp_cta_start": "Mulai Menjelajah →",
        "lp_cta_plan": "Lihat Rencana",
        "lp_loader_start": "Menyiapkan AI Concierge",
        "lp_loader_plan": "Menampilkan rencana destinasi",
        "lp_map_origin": "📍 Lokasi Awal",
        "lp_map_dest": "🔎 Cari / Pilih Destinasi",
        "lp_map_dest_help": "Ketik untuk mencari destinasi tujuan di Indonesia",
        "lp_loader_map_fmt": "Memetakan rute 3D ke {dest}",
        "lp_map_dist": "Jarak Udara",
        "lp_map_dur": "Estimasi Durasi",
        "lp_map_mode": "Moda Utama",
        "lp_map_tag": "Kategori",
        "lp_map_depart": "✦ Berangkat ke Chatbot →",
        "lp_map_prompt_fmt": (
            "Buatkan rencana perjalanan wisata dari {origin} menuju {dest}. "
            "Sertakan pilihan moda transportasi, estimasi waktu tempuh dan jam keberangkatan ideal, "
            "kisaran harga tiket masuk (WNI & WNA), serta rekomendasi itinerary {dur}."
        ),
        "lp_loader_depart_fmt": "Menyiapkan rute {origin} → {dest}",
        "feat_title": "Merencanakan liburan jadi mudah",
        "feat_sub": "Satu concierge AI untuk inspirasi, rute, dan estimasi perjalanan.",
        "features": [
            ("compass", "Penemuan Destinasi Cerdas", "Rekomendasi sesuai minat, durasi, dan anggaran perjalanan di seluruh Indonesia."),
            ("route", "Estimasi Rute & Keberangkatan", "Atur estimasi waktu tempuh, tarif tiket WNI/WNA, dan jam keberangkatan ideal."),
            ("bilingual", "AI Dwibahasa Adaptif", "Ngobrol secara alami dalam Bahasa Indonesia atau Bahasa Inggris lengkap dengan etika lokal."),
        ],
        "dest_title": "Jelajahi Destinasi Populer Nusantara",
        "dest_sub": "Pilih salah satu rencana di bawah untuk langsung berkonsultasi dengan AI Concierge.",
        "dest_cards": [
            ("**🌋 Gunung Bromo, Jawa Timur**\n\nEstimasi jam berangkat dari Malang untuk mengejar sunrise Pananjakan & kisaran biaya jeep.", "🌅 Estimasi waktu & jam berangkat sunrise Bromo dari Malang"),
            ("**🏝️ Labuan Bajo & Komodo, NTT**\n\nItinerary sailing trip 3H2M ke Pulau Padar, Pink Beach, dan rincian tiket masuk TN Komodo.", "🏝️ Rekomendasi itinerary 3 hari di Labuan Bajo & estimasi biaya"),
            ("**🏯 Candi Borobudur & Yogyakarta**\n\nMusim terbaik ke Borobudur, opsi transportasi lokal, dan tips wisata budaya.", "🏯 Waktu terbaik ke Borobudur & rencana wisata harian dari Yogyakarta"),
        ],
        "loader_dest_card": "Membuka AI Concierge untuk destinasi pilihan",
        "about_sub": "AI Travel Companion untuk memandu wisatawan domestik maupun mancanegara.",
        "about_p": "<b>JelajahNusantara</b> dirancang sebagai asisten pariwisata virtual yang membantu Anda merencanakan liburan di Indonesia secara cepat, terstruktur, dan aman—mulai dari memilih destinasi sesuai bujet, mengecek kisaran tiket masuk, hingga memperhitungkan jam keberangkatan terbaik.",
        "about_items": [
            "<b>Informasi Destinasi Terstruktur:</b> Daya tarik utama, lokasi, jam operasional, kisaran tarif tiket WNI &amp; WNA, dan tips berkunjung.",
            "<b>Perencanaan Waktu &amp; Rute:</b> Saran musim kunjungan terbaik, moda transportasi darat/laut/udara, serta estimasi jam keberangkatan.",
            "<b>Dwibahasa &amp; Konteks Budaya:</b> Adaptif Bahasa Indonesia &amp; Inggris dengan panduan mata uang IDR, pembayaran QRIS, dan etika budaya lokal.",
            "<b>Batasan Aman (Guardrails):</b> Fokus penuh pada pariwisata Indonesia tanpa melayani transaksi berbayar dan menjaga transparansi estimasi.",
        ],
        "about_btn": "✦ Masuk ke AI Concierge Sekarang",
        "faq_title": "Pertanyaan Umum (F&amp;Q)",
        "faq_sub": "Jawaban cepat seputar fitur, estimasi informasi, dan penggunaan JelajahNusantara.",
        "faq_items": [
            (
                "Apa saja yang bisa dibantu oleh JelajahNusantara?",
                "JelajahNusantara membantu merencanakan perjalanan wisata di Indonesia: rekomendasi destinasi sesuai minat dan bujet, pilihan transportasi, estimasi waktu tempuh dan jam keberangkatan ideal, kisaran tiket masuk (WNI &amp; WNA), hingga tips etika budaya lokal."
            ),
            (
                "Apakah saya bisa memesan tiket wisata atau hotel langsung di sini?",
                "Tidak. JelajahNusantara berfokus sebagai asisten perencanaan wisata berbasis AI dan tidak melayani pemesanan tiket, reservasi hotel, maupun transaksi pembayaran. Untuk pembelian resmi, silakan kunjungi situs atau mitra pemesanan tepercaya."
            ),
            (
                "Apakah harga tiket dan estimasi waktu perjalanan bersifat pasti?",
                "Informasi harga tiket, jam buka, dan durasi perjalanan yang ditampilkan bersifat kisaran/estimasi. Kami selalu menyarankan untuk mengecek kembali jadwal dan tarif resmi pengelola destinasi sebelum berangkat."
            ),
            (
                "Bahasa apa saja yang didukung oleh aplikasi ini?",
                "Antarmuka dan asisten AI mendukung Bahasa Indonesia serta Bahasa Inggris. Anda dapat mengganti bahasa melalui menu Pengaturan &amp; Preferensi di sidebar chatbot, atau langsung mengetik pertanyaan dalam bahasa pilihan Anda."
            ),
            (
                "Apakah sesi chat saya tetap tersimpan jika saya kembali ke Beranda?",
                "Selama di mode AI Concierge, topik chat tersimpan dan dapat disematkan, diganti namanya, atau diekspor ke PDF. Namun jika Anda menekan logo JelajahNusantara di sidebar dan mengonfirmasi keluar ke Beranda, sesi percakapan aktif saat itu akan dihapus dan tidak disimpan."
            ),
        ],
        "lp_footer": "JelajahNusantara • AI Travel Companion Indonesia • Info tiket & estimasi perjalanan bersifat kisaran.",
    },
    "en": {
        "brand_home_help": "Click to return to Home",
        "new_chat": "＋ New Chat",
        "new_topic_prefix": "Trip Topic",
        "default_session_title": "Travel Plan",
        "search_placeholder": "🔍 Search chat history...",
        "group_pinned": "Pinned",
        "group_today": "Today",
        "group_earlier": "Earlier",
        "no_search_match": "No matching chat history found.",
        "pop_help": "Conversation options",
        "pop_export_pdf": "📤 Export PDF",
        "pop_pin": "📌 Pin",
        "pop_unpin": "📌 Unpin",
        "pop_rename": "✏️ Rename",
        "pop_delete": "🗑️ Delete",
        "rename_new": "New name",
        "rename_save": "Save",
        "rename_cancel": "Cancel",
        "settings_expander": "⚙️ Settings & Preferences",
        "accent_label": "Accent Color (RGB)",
        "accent_help": "Choose an RGB color to customize the app accent color.",
        "quick_pick": "Quick presets:",
        "preset_names": ["Purple", "Blue", "Teal", "Green", "Pink"],
        "lang_label": "🌐 Bahasa / Language",
        "lang_help": "Choose the interface language and default AI assistant reply language.",
        "model_label": "Gemini Model",
        "model_help": "Automatically switches to a fallback model if daily quota is exhausted.",
        "footer_sub": "AI Travel Concierge • English",
        "loader_new_chat": "Preparing a new conversation workspace",
        "loader_load_chat": "Loading conversation history",
        "loader_pin": "Updating pinned status",
        "loader_delete": "Deleting conversation topic",
        "loader_rename": "Saving topic name",
        "loader_accent": "Applying your selected accent color",
        "loader_preset_fmt": "Changing accent color to {name}",
        "loader_lang": "Switching language to English",
        "loader_model_fmt": "Activating model {model}",
        "loader_home": "Returning to JelajahNusantara Home",
        "loader_prep_q": "Preparing travel prompt",
        "api_missing": "⚠️ Google Gemini API Key was not found in `.env`.",
        "hero_sub": "Hello, Traveler",
        "hero_main": "Where would you like to explore today?",
        "saved_prompts": "✨ Travel inspirations",
        "cards": [
            ("**🌅 Bromo Sunrise**\n\nEstimated travel time & ideal departure hour from Malang.", "🌅 Travel duration & ideal departure time for Bromo sunrise from Malang"),
            ("**🏝️ Labuan Bajo 3D2N**\n\nRecommended 3-day itinerary, marine activities & budget estimate.", "🏝️ Recommended 3-day Labuan Bajo itinerary & estimated costs"),
            ("**🏯 Borobudur Trip**\n\nBest time to visit Borobudur & day-trip plan from Yogyakarta.", "🏯 Best time to visit Borobudur & day-trip plan from Yogyakarta"),
        ],
        "footer_disclaimer": "JelajahNusantara • Ticket prices & travel times are estimates; verify official schedules before departing.",
        "chat_input": "Ask about Indonesian destinations, departure times, routes, or travel tips...",
        "chat_loader": "JelajahNusantara is preparing your travel recommendations & schedule estimates",
        "fallback_note_fmt": "_*(Note: previous model quota was full, answered automatically using `{model}`)*_",
        "err_quota": "⚠️ Daily Free Tier Gemini API quota is exhausted across models. Please try again after quota reset or use an active API key.",
        "err_generic": "⚠️ An error occurred while generating a response:",
        "exit_warn": "Are you sure you want to leave <b>AI Concierge Chatbot</b> mode?",
        "exit_note": "If you return to the landing page, <b>your current chat session will be lost and not saved</b>.",
        "exit_stay": "Cancel, Stay in Chat",
        "exit_leave": "Yes, Return Home",
        "del_warn_fmt": "Are you sure you want to delete the chat session <b>\"{title}\"</b>?",
        "del_note": "This conversation contains <b>{count} messages</b> and will be <b>permanently deleted</b>.",
        "del_cancel": "Cancel",
        "del_confirm": "Yes, Delete Session",
        "exp_warn_fmt": "Ready to export conversation <b>\"{title}\"</b> as a PDF document.",
        "exp_note_fmt": "File name: <b>jelajah_{sid}.pdf</b> • Total messages: <b>{count}</b>. Click below to download your chat transcript.",
        "exp_cancel": "Close",
        "exp_download": "📥 Download PDF File",
        "exp_done_msg": "✅ PDF file prepared and download started.",
        "nav_beranda": "Home",
        "nav_destinasi": "Destinations",
        "nav_fitur": "Features",
        "nav_tentang": "About",
        "nav_cta": "✦ AI Concierge",
        "loader_open_tab_fmt": "Opening {label} page",
        "loader_open_ai": "Opening AI Travel Concierge",
        "lp_tag": "✦ AI-powered travel planning",
        "lp_hero_top": "Plan Your Indonesia Journey",
        "lp_hero_grad": "with AI",
        "lp_hero_sub": "Smart travel concierge for Indonesian destinations, routes, departure estimates, and curated inspirations.",
        "lp_cta_start": "Start Exploring →",
        "lp_cta_plan": "View Plans",
        "lp_loader_start": "Preparing AI Concierge",
        "lp_loader_plan": "Showing destination plans",
        "lp_map_origin": "📍 Origin Hub",
        "lp_map_dest": "🔎 Search / Choose Destination",
        "lp_map_dest_help": "Type to search destinations across Indonesia",
        "lp_loader_map_fmt": "Mapping 3D route to {dest}",
        "lp_map_dist": "Air Distance",
        "lp_map_dur": "Est. Duration",
        "lp_map_mode": "Main Transport",
        "lp_map_tag": "Category",
        "lp_map_depart": "✦ Depart to Chatbot →",
        "lp_map_prompt_fmt": (
            "Please create a travel plan from {origin} to {dest} in English. "
            "Include transport options, estimated travel duration and ideal departure time, "
            "approximate entrance ticket fees (Domestic & International/WNA), and a {dur} itinerary."
        ),
        "lp_loader_depart_fmt": "Preparing route {origin} → {dest}",
        "feat_title": "Travel planning made effortless",
        "feat_sub": "One AI concierge for inspiration, routes, and departure timing.",
        "features": [
            ("compass", "Smart Destination Discovery", "Tailored recommendations matching your interests, trip length, and budget across Indonesia."),
            ("route", "Route & Departure Timing", "Estimate travel durations, WNI/WNA ticket ranges, and ideal departure hours."),
            ("bilingual", "Adaptive Bilingual AI", "Chat naturally in English or Indonesian with helpful local etiquette and payment tips."),
        ],
        "dest_title": "Explore Popular Indonesian Destinations",
        "dest_sub": "Select one of the trip ideas below to consult directly with the AI Concierge.",
        "dest_cards": [
            ("**🌋 Mount Bromo, East Java**\n\nIdeal departure hour from Malang to catch Penanjakan sunrise & jeep cost estimates.", "🌅 Travel duration & ideal departure time for Bromo sunrise from Malang"),
            ("**🏝️ Labuan Bajo & Komodo, NTT**\n\n3D2N sailing itinerary to Padar Island, Pink Beach & Komodo National Park fees.", "🏝️ Recommended 3-day Labuan Bajo itinerary & estimated costs"),
            ("**🏯 Borobudur Temple & Yogyakarta**\n\nBest season to visit Borobudur, local transport options & cultural dress-code tips.", "🏯 Best time to visit Borobudur & day-trip plan from Yogyakarta"),
        ],
        "loader_dest_card": "Opening AI Concierge for selected destination",
        "about_sub": "AI Travel Companion designed for domestic and international travelers.",
        "about_p": "<b>JelajahNusantara</b> is built as a virtual tourism assistant that helps you plan Indonesian trips quickly, clearly, and safely—from picking destinations within budget and checking ticket ranges to calculating the best departure times.",
        "about_items": [
            "<b>Structured Destination Guides:</b> Key highlights, locations, opening hours, Domestic &amp; International ticket ranges, and visiting tips.",
            "<b>Timing &amp; Route Planning:</b> Best season advice, air/sea/land transport options, and ideal departure hour estimates.",
            "<b>Bilingual &amp; Cultural Context:</b> Adaptive English &amp; Indonesian support with IDR currency tips, QRIS cashless info, and local etiquette.",
            "<b>Safe Guardrails:</b> Strictly focused on Indonesian tourism with zero paid booking claims and transparent cost estimates.",
        ],
        "about_btn": "✦ Enter AI Concierge Now",
        "faq_title": "Frequently Asked Questions (F&amp;Q)",
        "faq_sub": "Quick answers about features, travel estimates, and how JelajahNusantara works.",
        "faq_items": [
            (
                "What can JelajahNusantara help me with?",
                "JelajahNusantara helps plan trips across Indonesia: personalized destination ideas, transport options, travel duration and ideal departure estimates, approximate entrance ticket fees (Domestic &amp; International), and local cultural tips."
            ),
            (
                "Can I book tickets or hotels directly through JelajahNusantara?",
                "No. JelajahNusantara is strictly a virtual travel planning concierge and does not handle ticket bookings, hotel reservations, or payments. Please use official channels or trusted booking platforms for purchases."
            ),
            (
                "Are ticket prices and travel time estimates 100% exact?",
                "All ticket prices, opening hours, and travel durations provided are approximate estimates based on typical conditions. Always verify official schedules and tariffs before departing."
            ),
            (
                "Which languages are supported by the app and AI Concierge?",
                "Both the interface and AI Concierge support Indonesian and English. You can switch the default language inside Settings &amp; Preferences in the chatbot sidebar, or simply ask questions in either language."
            ),
            (
                "Is my current chat saved if I return to the Home page?",
                "Within Chatbot mode, conversation topics are stored locally so you can pin, rename, or export them to PDF. However, clicking the JelajahNusantara logo in the sidebar and confirming exit will discard the active session without saving it."
            ),
        ],
        "lp_footer": "JelajahNusantara • AI Travel Companion Indonesia • Ticket fees & travel durations are approximate estimates.",
    },
}


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Mengonversi warna hex (#RRGGBB) menjadi tuple RGB."""
    h = (hex_color or "#8B5CF6").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return (139, 92, 246)
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except ValueError:
        return (139, 92, 246)


def _mix_hex(hex1: str, hex2: str, ratio: float) -> str:
    """Mencampurkan dua warna hex dengan rasio 0.0..1.0."""
    r1, g1, b1 = _hex_to_rgb(hex1)
    r2, g2, b2 = _hex_to_rgb(hex2)
    r = max(0, min(255, int(r1 + (r2 - r1) * ratio)))
    g = max(0, min(255, int(g1 + (g2 - g1) * ratio)))
    b = max(0, min(255, int(b1 + (b2 - b1) * ratio)))
    return f"#{r:02X}{g:02X}{b:02X}"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> int:
    """Menghitung perkiraan jarak garis lurus (km) antar dua titik koordinat."""
    radius = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return int(round(2 * radius * math.asin(math.sqrt(a))))


def load_sessions(lang: str = "id") -> dict:
    """Memuat riwayat sesi percakapan dari chat_sessions.json."""
    if SESSIONS_FILE.exists():
        try:
            with open(SESSIONS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict) and data:
                    sys_prompt = get_tourism_system_prompt(lang)
                    for s in data.values():
                        if s.get("messages") and s["messages"][0].get("role") == "system":
                            s["messages"][0]["content"] = sys_prompt
                    return data
        except Exception:
            pass
    return {}


def save_sessions(sessions: dict):
    """Menyimpan riwayat sesi percakapan ke chat_sessions.json."""
    try:
        with open(SESSIONS_FILE, "w", encoding="utf-8") as f:
            json.dump(sessions, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Error saving sessions: {e}")


def create_new_session(title: str = "Rencana Wisata", lang: str = "id") -> dict:
    """Membuat struktur sesi chat baru."""
    session_id = str(uuid.uuid4())[:8]
    return {
        "id": session_id,
        "title": title,
        "created_at": datetime.now().strftime("%d %b %Y, %H:%M"),
        "created_timestamp": time.time(),
        "messages": [
            {"role": "system", "content": get_tourism_system_prompt(lang)}
        ]
    }


def extract_text(msg) -> str:
    """Mengekstrak teks dari message LangChain atau dict secara aman."""
    if isinstance(msg, dict):
        return msg.get("content", "")
    if hasattr(msg, "text") and isinstance(msg.text, str) and msg.text:
        return msg.text
    content = getattr(msg, "content", msg)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for item in content:
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, dict) and "text" in item:
                texts.append(item["text"])
        return "\n".join(texts)
    return str(content)


def dict_to_langchain(msg_dict: dict):
    """Mengonversi dict pesan ke objek LangChain Message."""
    role = msg_dict.get("role")
    content = msg_dict.get("content", "")
    if role == "system":
        return SystemMessage(content=content)
    if role == "user":
        return HumanMessage(content=content)
    return AIMessage(content=content)


def invoke_gemini_with_fallback(
    preferred_model: str,
    api_key: str,
    lc_messages: list
) -> tuple[str, str]:
    """Memanggil model Gemini dengan fallback otomatis jika terkena limit kuota 429 atau 404."""
    candidates = [preferred_model] + [m for m in MODEL_OPTIONS if m != preferred_model]
    last_err = None
    for idx, model_name in enumerate(candidates):
        try:
            client = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=api_key,
                max_retries=1,
            )
            resp = client.invoke(lc_messages)
            return extract_text(resp), model_name
        except Exception as exc:
            last_err = exc
            err_str = str(exc)
            is_retryable = any(
                code in err_str
                for code in ("429", "RESOURCE_EXHAUSTED", "404", "NOT_FOUND")
            )
            if not is_retryable or idx == len(candidates) - 1:
                raise
    raise last_err


def _sanitize_pdf_text(text: str) -> str:
    """Membersihkan markdown dan karakter di luar Latin-1 agar PDF cepat dan rapi."""
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    cleaned = re.sub(r"\*(.*?)\*", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]*)`", r"\1", cleaned)
    cleaned = re.sub(r"^#{1,6}\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*[-*]\s+", "- ", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.replace("•", "-").replace("–", "-").replace("—", "-")
    cleaned = cleaned.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    filtered = [ch for ch in cleaned if ord(ch) <= 0xFF]
    return re.sub(r"[ \t]+", " ", "".join(filtered)).strip()


@st.cache_data(show_spinner=False)
def _build_pdf_cached(title_raw: str, created_raw: str, messages_json: str) -> bytes:
    """Membuat dokumen PDF percakapan secara instan dengan font inti Helvetica."""
    messages = json.loads(messages_json)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    title = _sanitize_pdf_text(title_raw or "Percakapan JelajahNusantara")
    created = _sanitize_pdf_text(created_raw or "")

    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(109, 40, 217)
    pdf.cell(pdf.epw, 9, "JelajahNusantara - AI Travel Concierge", new_x="LMARGIN", new_y="NEXT")

    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(17, 24, 39)
    pdf.multi_cell(pdf.epw, 7, f"Topik: {title or 'Rencana Wisata'}", new_x="LMARGIN", new_y="NEXT")

    if created:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(107, 114, 128)
        pdf.cell(pdf.epw, 6, f"Dibuat pada: {created}", new_x="LMARGIN", new_y="NEXT")

    pdf.ln(2)
    pdf.set_draw_color(221, 214, 254)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(5)

    visible_msgs = [m for m in messages if m.get("role") in ("user", "assistant")]
    if not visible_msgs:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(107, 114, 128)
        pdf.multi_cell(pdf.epw, 6, "Belum ada percakapan pada topik ini.", new_x="LMARGIN", new_y="NEXT")
    else:
        for msg in visible_msgs:
            role = msg.get("role")
            speaker = "Traveler" if role == "user" else "JelajahNusantara"
            body = _sanitize_pdf_text(extract_text(msg))

            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 11)
            if role == "user":
                pdf.set_text_color(17, 24, 39)
            else:
                pdf.set_text_color(109, 40, 217)
            pdf.cell(pdf.epw, 7, speaker, new_x="LMARGIN", new_y="NEXT")

            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(31, 41, 55)
            for para in body.splitlines():
                line_text = para.strip()
                if line_text:
                    pdf.set_x(pdf.l_margin)
                    pdf.multi_cell(pdf.epw, 5.8, line_text, new_x="LMARGIN", new_y="NEXT")
                else:
                    pdf.ln(2.5)
            pdf.ln(4)

    return bytes(pdf.output())


def format_chat_export_pdf(session_data: dict) -> bytes:
    """Menyusun isi percakapan menjadi dokumen PDF siap unduh."""
    return _build_pdf_cached(
        session_data.get("title", "Percakapan JelajahNusantara"),
        session_data.get("created_at", ""),
        json.dumps(session_data.get("messages", []), ensure_ascii=False),
    )


@st.cache_data(show_spinner=False)
def get_image_base64(path_str: str) -> str:
    """Membaca file gambar dan mengembalikannya sebagai base64."""
    p = Path(path_str)
    if p.exists():
        return base64.b64encode(p.read_bytes()).decode("utf-8")
    return ""


@st.cache_data(show_spinner=False)
def get_recolored_camper_base64(path_str: str, accent_hex: str) -> str:
    """Mengubah warna aksen ungu pada ilustrasi camper mengikuti warna tema RGB."""
    p = Path(path_str)
    if not p.exists():
        return ""
    if (accent_hex or "#8B5CF6").strip().upper() == "#8B5CF6":
        return base64.b64encode(p.read_bytes()).decode("utf-8")

    tr, tg, tb = _hex_to_rgb(accent_hex)
    target_h, target_s, _ = colorsys.rgb_to_hsv(tr / 255.0, tg / 255.0, tb / 255.0)

    img = Image.open(p).convert("RGBA")
    arr = np.array(img, dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    diff = mx - mn

    s = np.where(mx > 0, diff / np.maximum(mx, 1e-6), 0.0)
    h = np.zeros_like(mx)
    m1 = (mx == r) & (diff > 1e-5)
    m2 = (mx == g) & (diff > 1e-5)
    m3 = (mx == b) & (diff > 1e-5)
    h[m1] = ((g[m1] - b[m1]) / diff[m1]) % 6.0
    h[m2] = ((b[m2] - r[m2]) / diff[m2]) + 2.0
    h[m3] = ((r[m3] - g[m3]) / diff[m3]) + 4.0
    h = h / 6.0

    mask = (h >= 0.62) & (h <= 0.88) & (s > 0.08)
    if np.any(mask):
        h_new = np.where(mask, target_h, h)
        s_new = np.where(mask, np.clip(s * (target_s / 0.52), 0.0, 1.0), s)

        hi = np.floor(h_new * 6.0) % 6
        f = (h_new * 6.0) - np.floor(h_new * 6.0)
        p_v = mx * (1.0 - s_new)
        q_v = mx * (1.0 - f * s_new)
        t_v = mx * (1.0 - (1.0 - f) * s_new)

        nr = np.select([hi == 0, hi == 1, hi == 2, hi == 3, hi == 4, hi == 5], [mx, q_v, p_v, p_v, t_v, mx])
        ng = np.select([hi == 0, hi == 1, hi == 2, hi == 3, hi == 4, hi == 5], [t_v, mx, mx, q_v, p_v, p_v])
        nb = np.select([hi == 0, hi == 1, hi == 2, hi == 3, hi == 4, hi == 5], [p_v, p_v, t_v, mx, mx, q_v])

        arr[:, :, 0] = np.where(mask, nr, r)
        arr[:, :, 1] = np.where(mask, ng, g)
        arr[:, :, 2] = np.where(mask, nb, b)

    out_img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGBA")
    buf = io.BytesIO()
    out_img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def get_camper_orbit_svg(size_px: int = 168, accent_hex: str = "#8B5CF6") -> str:
    """Menghasilkan SVG animasi mobil camper van yang berjalan mengelilingi bumi."""
    accent_light = _mix_hex(accent_hex, "#FFFFFF", 0.45)
    accent_soft = _mix_hex(accent_hex, "#FFFFFF", 0.72)
    accent_dark = _mix_hex(accent_hex, "#09080D", 0.42)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120" width="{size_px}" height="{size_px}" aria-label="Animasi camper van mengelilingi bumi">
  <defs>
    <radialGradient id="jnEarthGrad" cx="36%" cy="34%" r="68%">
      <stop offset="0%" stop-color="#99F6E4"/>
      <stop offset="55%" stop-color="#5EEAD4"/>
      <stop offset="100%" stop-color="#0EA5E9"/>
    </radialGradient>
    <linearGradient id="jnVanTop" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#FFFFFF"/>
      <stop offset="100%" stop-color="{accent_soft}"/>
    </linearGradient>
    <linearGradient id="jnVanBody" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="{accent_light}"/>
      <stop offset="100%" stop-color="{accent_hex}"/>
    </linearGradient>
    <clipPath id="jnEarthClip">
      <circle cx="60" cy="60" r="26"/>
    </clipPath>
  </defs>
  <circle cx="60" cy="60" r="31.5" fill="none" stroke="{accent_light}" stroke-width="1.4" stroke-dasharray="4 4" opacity="0.72"/>
  <circle cx="60" cy="60" r="26" fill="url(#jnEarthGrad)"/>
  <g clip-path="url(#jnEarthClip)">
    <path d="M40,42 C46,38 54,41 53,48 C52,54 44,56 41,62 C38,67 34,58 35,50 Z" fill="#BBF7D0" opacity="0.92"/>
    <path d="M62,40 C70,38 80,44 79,52 C78,58 72,62 67,59 C63,56 60,46 62,40 Z" fill="#BBF7D0" opacity="0.92"/>
    <path d="M52,64 C60,62 69,67 68,75 C67,82 58,85 52,80 C47,76 48,66 52,64 Z" fill="#86EFAC" opacity="0.88"/>
    <ellipse cx="48" cy="54" rx="5.5" ry="2.4" fill="#FFFFFF" opacity="0.85"/>
    <ellipse cx="72" cy="66" rx="6" ry="2.5" fill="#FFFFFF" opacity="0.8"/>
  </g>
  <ellipse cx="50" cy="46" rx="8" ry="4.5" fill="#FFFFFF" opacity="0.22" transform="rotate(-25 50 46)"/>
  <g>
    <animateTransform attributeName="transform" type="rotate" from="0 60 60" to="360 60 60" dur="3.0s" repeatCount="indefinite"/>
    <rect x="53" y="13.2" width="12" height="3.6" rx="1.6" fill="{accent_light}" stroke="{accent_hex}" stroke-width="0.8"/>
    <line x1="50" y1="17.5" x2="69" y2="17.5" stroke="{accent_hex}" stroke-width="1.2" stroke-linecap="round"/>
    <path d="M47,24.5 L48.5,18.8 C49,17.8 50,17.4 51.2,17.4 L67.8,17.4 C69.4,17.4 70.6,18.2 71.3,19.6 L73.5,24.5 Z" fill="url(#jnVanTop)"/>
    <rect x="46" y="24" width="28.5" height="7" rx="3" fill="url(#jnVanBody)"/>
    <rect x="49.5" y="19.2" width="5.2" height="4" rx="1.1" fill="#E0F2FE"/>
    <rect x="56.2" y="19.2" width="5.5" height="4" rx="1.1" fill="#E0F2FE"/>
    <path d="M63.4,19.2 L68.8,19.2 C69.5,19.2 70,19.6 70.3,20.2 L71.4,23.2 L63.4,23.2 Z" fill="#E0F2FE"/>
    <circle cx="73.2" cy="27.2" r="1.4" fill="#FDE68A"/>
    <circle cx="51.5" cy="31.3" r="3.1" fill="{accent_dark}"/>
    <circle cx="51.5" cy="31.3" r="1.4" fill="#FFFFFF"/>
    <circle cx="68" cy="31.3" r="3.1" fill="{accent_dark}"/>
    <circle cx="68" cy="31.3" r="1.4" fill="#FFFFFF"/>
  </g>
</svg>'''


def build_camper_loader_html(message: str, accent_hex: str = "#8B5CF6") -> str:
    """Menyusun animasi loading kecil inline di bawah pertanyaan chat saat AI merespon."""
    svg_markup = get_camper_orbit_svg(64, accent_hex=accent_hex)
    safe_msg = html.escape(message)
    return f'''<div class="camper-loader-wrap">
  <div class="camper-loader-svg">{svg_markup}</div>
  <div class="camper-loader-text">
    <span class="camper-loader-title">{safe_msg}</span>
    <span class="camper-loader-dots"><span>.</span><span>.</span><span>.</span></span>
  </div>
</div>'''


def build_fullscreen_loader_html(message: str, accent_hex: str = "#8B5CF6") -> str:
    """Menyusun overlay loading layar penuh di tengah dengan latar blur saat ganti tampilan/preferensi."""
    svg_markup = get_camper_orbit_svg(176, accent_hex=accent_hex)
    safe_msg = html.escape(message)
    return f'''<div class="fullscreen-blur-loader">
  <div class="fullscreen-loader-orb">{svg_markup}</div>
  <div class="fullscreen-loader-text">
    <span>{safe_msg}</span>
    <span class="camper-loader-dots"><span>.</span><span>.</span><span>.</span></span>
  </div>
</div>'''


def _get_feature_icon_svg(kind: str) -> str:
    """Ikon 3D glassmorphism neon untuk 3 kartu fitur utama."""
    if kind == "compass":
        return '''<div class="feat-icon-box feat-icon-gold">
  <svg viewBox="0 0 64 64" width="38" height="38" fill="none">
    <defs>
      <linearGradient id="fg1" x1="8" y1="8" x2="56" y2="56" gradientUnits="userSpaceOnUse">
        <stop offset="0%" stop-color="#FDE68A"/>
        <stop offset="55%" stop-color="#F59E0B"/>
        <stop offset="100%" stop-color="#C084FC"/>
      </linearGradient>
    </defs>
    <circle cx="29" cy="31" r="19" stroke="url(#fg1)" stroke-width="3" fill="rgba(245,158,11,0.10)"/>
    <polygon points="29,18 34,29 29,44 24,29" fill="url(#fg1)"/>
    <circle cx="29" cy="31" r="3" fill="#0B0A10"/>
    <path d="M46 27C41.6 27 38 30.5 38 35C38 41 46 49 46 49C46 49 54 41 54 35C54 30.5 50.4 27 46 27Z" fill="url(#fg1)" stroke="#FDE68A" stroke-width="1.5"/>
    <circle cx="46" cy="35" r="2.8" fill="#0B0A10"/>
  </svg>
</div>'''
    if kind == "route":
        return '''<div class="feat-icon-box feat-icon-cyan">
  <svg viewBox="0 0 64 64" width="38" height="38" fill="none">
    <defs>
      <linearGradient id="fg2" x1="8" y1="10" x2="56" y2="54" gradientUnits="userSpaceOnUse">
        <stop offset="0%" stop-color="#67E8F9"/>
        <stop offset="100%" stop-color="#3B82F6"/>
      </linearGradient>
    </defs>
    <path d="M10 18L24 13L40 19L54 14V44L40 49L24 43L10 48V18Z" stroke="url(#fg2)" stroke-width="2.6" fill="rgba(56,189,248,0.12)" stroke-linejoin="round"/>
    <path d="M20 35C24 26 33 34 39 24" stroke="#A5F3FC" stroke-width="2.4" stroke-dasharray="3.5 3.5" stroke-linecap="round"/>
    <circle cx="20" cy="36" r="2.8" fill="#67E8F9"/>
    <circle cx="46" cy="43" r="10" fill="#0D1624" stroke="url(#fg2)" stroke-width="2.4"/>
    <path d="M46 38V43.5L49.5 45.5" stroke="#67E8F9" stroke-width="2.2" stroke-linecap="round"/>
  </svg>
</div>'''
    return '''<div class="feat-icon-box feat-icon-purple">
  <svg viewBox="0 0 64 64" width="38" height="38" fill="none">
    <defs>
      <linearGradient id="fg3" x1="10" y1="12" x2="54" y2="52" gradientUnits="userSpaceOnUse">
        <stop offset="0%" stop-color="#E879F9"/>
        <stop offset="100%" stop-color="#8B5CF6"/>
      </linearGradient>
    </defs>
    <rect x="10" y="14" width="26" height="20" rx="6" fill="rgba(168,85,247,0.18)" stroke="url(#fg3)" stroke-width="2.4"/>
    <text x="23" y="28" text-anchor="middle" fill="#F5D0FE" font-size="12" font-weight="700" font-family="sans-serif">A</text>
    <rect x="28" y="28" width="26" height="20" rx="6" fill="rgba(217,70,239,0.22)" stroke="url(#fg3)" stroke-width="2.4"/>
    <text x="41" y="42" text-anchor="middle" fill="#FFFFFF" font-size="11" font-weight="700" font-family="sans-serif">ID</text>
    <path d="M48 12L49.5 16L53.5 17.5L49.5 19L48 23L46.5 19L42.5 17.5L46.5 16L48 12Z" fill="#F0ABFC"/>
  </svg>
</div>'''


def build_3d_indonesia_map_html(origin_name: str, dest_name: str, accent_hex: str) -> str:
    """Merender peta 3D interaktif Indonesia (drag-rotate, zoom, & efek garis rute berwarna)."""
    o = ORIGIN_HUBS.get(origin_name, ORIGIN_HUBS["Jakarta"])
    d = DESTINATION_SPOTS.get(dest_name, DESTINATION_SPOTS["Yogyakarta & Borobudur"])
    payload = json.dumps({
        "origin": {"name": origin_name, "lat": o["lat"], "lon": o["lon"]},
        "dest": {"name": dest_name, "lat": d["lat"], "lon": d["lon"]},
        "accent": accent_hex,
        "spots": [
            {"name": k, "lat": v["lat"], "lon": v["lon"]}
            for k, v in DESTINATION_SPOTS.items()
        ],
    })
    return f'''<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; user-select: none; }}
  html, body {{
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    background: radial-gradient(circle at 50% 45%, #14192b 0%, #0b0d16 75%, #08090f 100%);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    border-radius: 14px;
  }}
  canvas {{
    display: block; width: 100%; height: 100%; cursor: grab;
  }}
  canvas:active {{ cursor: grabbing; }}
  .hud-top {{
    position: absolute; top: 10px; left: 12px; right: 12px;
    display: flex; justify-content: space-between; align-items: center;
    pointer-events: none;
  }}
  .hud-badge {{
    background: rgba(16, 18, 28, 0.78);
    border: 1px solid rgba(255, 255, 255, 0.12);
    backdrop-filter: blur(8px);
    color: #E2E8F0;
    font-size: 11px;
    padding: 5px 10px;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .hud-controls {{
    display: flex; gap: 6px; pointer-events: auto;
  }}
  .hud-btn {{
    background: rgba(22, 24, 36, 0.88);
    color: #F8FAFC;
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 8px;
    padding: 4px 9px;
    font-size: 11px;
    cursor: pointer;
  }}
  .hud-btn:hover {{
    border-color: {accent_hex};
    background: rgba(38, 40, 60, 0.95);
  }}
  .hud-bottom {{
    position: absolute; bottom: 10px; left: 12px;
    background: rgba(14, 16, 26, 0.82);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 10px;
    padding: 5px 10px;
    font-size: 11px;
    color: #CBD5E1;
    pointer-events: none;
  }}
  .dot-o {{ display:inline-block; width:8px; height:8px; border-radius:50%; background:#22D3EE; margin-right:4px; }}
  .dot-d {{ display:inline-block; width:8px; height:8px; border-radius:50%; background:#F472B6; margin-left:8px; margin-right:4px; }}
</style>
</head>
<body>
<canvas id="map3d"></canvas>
<div class="hud-top">
  <div class="hud-badge">🌐 Peta 3D Nusantara • Geser untuk memutar, scroll untuk zoom</div>
  <div class="hud-controls">
    <button class="hud-btn" id="btnZoomIn" title="Perbesar">+</button>
    <button class="hud-btn" id="btnZoomOut" title="Perkecil">−</button>
    <button class="hud-btn" id="btnReset" title="Reset Sudut">Reset 3D</button>
  </div>
</div>
<div class="hud-bottom">
  <span class="dot-o"></span>Asal: <b>{html.escape(origin_name)}</b>
  <span class="dot-d"></span>Tujuan: <b>{html.escape(dest_name)}</b>
</div>
<script>
const CFG = {payload};
const canvas = document.getElementById("map3d");
const ctx = canvas.getContext("2d");

// Poligon Kepulauan Utama Indonesia [lon, lat]
const ISLANDS = [
  // Sumatra
  [[95.3,5.5],[97.4,5.2],[99.8,3.6],[101.6,1.8],[103.5,0.4],[104.8,-1.8],[105.9,-5.8],[104.6,-5.9],[102.2,-4.0],[100.3,-1.2],[98.7,1.4],[96.2,4.1]],
  // Jawa
  [[105.2,-6.1],[106.9,-6.1],[108.6,-6.7],[110.5,-6.9],[112.8,-7.2],[114.5,-7.8],[114.3,-8.6],[111.7,-8.3],[108.8,-7.7],[106.2,-7.0]],
  // Bali
  [[114.4,-8.2],[115.6,-8.2],[115.6,-8.8],[114.5,-8.5]],
  // Lombok & Sumbawa
  [[115.9,-8.3],[116.7,-8.3],[116.6,-8.9],[115.9,-8.8]],
  [[116.9,-8.4],[119.1,-8.3],[119.0,-8.9],[117.1,-9.0]],
  // Flores & Komodo
  [[119.7,-8.4],[122.9,-8.2],[122.8,-8.8],[119.9,-8.8]],
  // Sumba & Timor
  [[119.1,-9.4],[120.7,-9.7],[120.3,-10.2],[119.0,-9.8]],
  [[123.5,-10.1],[125.9,-8.9],[126.4,-9.3],[124.1,-10.4]],
  // Kalimantan
  [[108.9,1.8],[112.0,1.6],[115.2,4.4],[118.6,5.8],[118.8,1.5],[117.5,-1.2],[116.2,-3.8],[113.8,-3.3],[111.5,-3.3],[109.9,-1.7]],
  // Sulawesi
  [[119.2,-1.3],[121.6,1.2],[125.1,1.6],[125.2,0.5],[122.4,0.4],[121.5,-1.2],[122.9,-2.2],[122.8,-4.5],[121.6,-4.3],[120.3,-3.0],[119.5,-5.5],[118.9,-3.5]],
  // Halmahera & Maluku
  [[127.4,1.9],[128.6,1.3],[128.8,-0.5],[127.5,-0.8]],
  [[128.0,-2.9],[130.7,-3.1],[130.5,-3.9],[128.1,-3.6]],
  // Papua
  [[130.3,-0.6],[133.9,-0.8],[135.8,-2.1],[139.2,-2.2],[141.0,-2.6],[141.0,-8.5],[138.2,-8.2],[136.4,-5.1],[133.2,-4.0],[131.1,-2.2]]
];

let yaw = -0.14;
let pitch = 0.62;
let zoom = 1.05;
let panX = 0;
let panY = 12;
let dragging = false;
let lastX = 0, lastY = 0;
let autoRotate = true;
let t = 0;

function resize() {{
  const dpr = window.devicePixelRatio || 1;
  const r = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, Math.floor(r.width * dpr));
  canvas.height = Math.max(1, Math.floor(r.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}}
window.addEventListener("resize", resize);
resize();

canvas.addEventListener("mousedown", e => {{
  dragging = true;
  autoRotate = false;
  lastX = e.clientX;
  lastY = e.clientY;
}});
window.addEventListener("mouseup", () => dragging = false);
window.addEventListener("mousemove", e => {{
  if (!dragging) return;
  const dx = e.clientX - lastX;
  const dy = e.clientY - lastY;
  lastX = e.clientX;
  lastY = e.clientY;
  yaw += dx * 0.007;
  pitch = Math.max(0.18, Math.min(1.28, pitch + dy * 0.006));
}});
canvas.addEventListener("wheel", e => {{
  e.preventDefault();
  zoom = Math.max(0.65, Math.min(2.3, zoom - e.deltaY * 0.001));
}}, {{ passive: false }});
canvas.addEventListener("dblclick", () => resetView());

function resetView() {{
  yaw = -0.14; pitch = 0.62; zoom = 1.05; panX = 0; panY = 12; autoRotate = true;
}}
document.getElementById("btnZoomIn").onclick = () => zoom = Math.min(2.3, zoom + 0.18);
document.getElementById("btnZoomOut").onclick = () => zoom = Math.max(0.65, zoom - 0.18);
document.getElementById("btnReset").onclick = () => resetView();

function project(lon, lat, elev) {{
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  const scale = Math.min(w / 49, h / 22) * zoom;
  let x = (lon - 118.0) * scale;
  let y = -(lat + 2.2) * scale * 1.18;
  let z = (elev || 0) * scale;

  // Rotate Y (yaw)
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const x1 = x * cy - z * sy;
  const z1 = x * sy + z * cy;

  // Rotate X (pitch tilt)
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const y2 = y * cp - z1 * sp;
  const z2 = y * sp + z1 * cp;

  const dist = 760;
  const persp = dist / Math.max(120, dist - z2);
  return {{
    x: w * 0.5 + panX + x1 * persp,
    y: h * 0.52 + panY + y2 * persp,
    z: z2,
    s: persp
  }};
}}

function drawPolygon3D(poly) {{
  // Extrusion base shadow layer
  ctx.beginPath();
  poly.forEach((pt, idx) => {{
    const p = project(pt[0], pt[1], -0.42);
    idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y);
  }});
  ctx.closePath();
  ctx.fillStyle = "rgba(6, 8, 16, 0.85)";
  ctx.fill();

  // Top 3D surface
  ctx.beginPath();
  poly.forEach((pt, idx) => {{
    const p = project(pt[0], pt[1], 0.14);
    idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y);
  }});
  ctx.closePath();
  const grad = ctx.createLinearGradient(0, 40, canvas.clientWidth, canvas.clientHeight);
  grad.addColorStop(0, "#1c243b");
  grad.addColorStop(1, "#14192b");
  ctx.fillStyle = grad;
  ctx.fill();
  ctx.lineWidth = 1.25;
  ctx.strokeStyle = "rgba(103, 232, 249, 0.42)";
  ctx.stroke();
}}

function drawGrid() {{
  ctx.lineWidth = 0.6;
  ctx.strokeStyle = "rgba(148, 163, 184, 0.10)";
  for (let lon = 94; lon <= 142; lon += 6) {{
    const p1 = project(lon, -11, -0.45);
    const p2 = project(lon, 7, -0.45);
    ctx.beginPath(); ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y); ctx.stroke();
  }}
  for (let lat = -10; lat <= 6; lat += 4) {{
    const p1 = project(94, lat, -0.45);
    const p2 = project(142, lat, -0.45);
    ctx.beginPath(); ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y); ctx.stroke();
  }}
}}

function render() {{
  t += 0.016;
  if (autoRotate && !dragging) {{
    yaw = -0.14 + Math.sin(t * 0.45) * 0.11;
  }}
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  ctx.clearRect(0, 0, w, h);

  drawGrid();
  ISLANDS.forEach(drawPolygon3D);

  // Titik destinasi kecil lainnya
  CFG.spots.forEach(sp => {{
    if (sp.name === CFG.dest.name) return;
    const p = project(sp.lon, sp.lat, 0.22);
    ctx.beginPath();
    ctx.arc(p.x, p.y, 2.2 * p.s, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(167, 139, 250, 0.45)";
    ctx.fill();
  }});

  // Garis lengkung 3D berwarna dari Asal ke Tujuan
  const oLat = CFG.origin.lat, oLon = CFG.origin.lon;
  const dLat = CFG.dest.lat, dLon = CFG.dest.lon;
  const distDeg = Math.hypot(dLon - oLon, dLat - oLat);
  const arcPeak = Math.max(2.6, Math.min(8.5, distDeg * 0.28));

  const steps = 64;
  const pts = [];
  for (let i = 0; i <= steps; i++) {{
    const u = i / steps;
    const lon = oLon + (dLon - oLon) * u;
    const lat = oLat + (dLat - oLat) * u;
    const elev = 0.2 + Math.sin(u * Math.PI) * arcPeak;
    pts.push(project(lon, lat, elev));
  }}

  // Bayangan garis di permukaan peta
  ctx.beginPath();
  for (let i = 0; i <= steps; i++) {{
    const u = i / steps;
    const p = project(oLon + (dLon - oLon) * u, oLat + (dLat - oLat) * u, 0.16);
    i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y);
  }}
  ctx.strokeStyle = "rgba(34, 211, 238, 0.18)";
  ctx.lineWidth = 2;
  ctx.stroke();

  // Garis 3D Gradien Berwarna + Glow
  const pStart = pts[0], pEnd = pts[pts.length - 1];
  const arcGrad = ctx.createLinearGradient(pStart.x, pStart.y, pEnd.x, pEnd.y);
  arcGrad.addColorStop(0, "#22D3EE");
  arcGrad.addColorStop(0.5, CFG.accent || "#8B5CF6");
  arcGrad.addColorStop(1, "#F472B6");

  ctx.save();
  ctx.shadowBlur = 16;
  ctx.shadowColor = CFG.accent || "#8B5CF6";
  ctx.beginPath();
  pts.forEach((p, i) => i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y));
  ctx.strokeStyle = arcGrad;
  ctx.lineWidth = 3.2;
  ctx.stroke();

  // Efek garis putus mengalir
  ctx.setLineDash([7, 9]);
  ctx.lineDashOffset = -t * 42;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.78)";
  ctx.lineWidth = 1.6;
  ctx.stroke();
  ctx.restore();

  // Partikel cahaya bergerak di sepanjang rute 3D
  const prog = (t * 0.38) % 1;
  const idxF = prog * steps;
  const idx0 = Math.floor(idxF), idx1 = Math.min(steps, idx0 + 1);
  const f = idxF - idx0;
  const px = pts[idx0].x + (pts[idx1].x - pts[idx0].x) * f;
  const py = pts[idx0].y + (pts[idx1].y - pts[idx0].y) * f;

  ctx.save();
  ctx.shadowBlur = 18;
  ctx.shadowColor = "#FFFFFF";
  ctx.beginPath();
  ctx.arc(px, py, 4.8, 0, Math.PI * 2);
  ctx.fillStyle = "#FFFFFF";
  ctx.fill();
  ctx.restore();

  // Pin Asal (Cyan Pulse)
  const pulseO = 7 + Math.sin(t * 4) * 3.5;
  ctx.beginPath();
  ctx.arc(pStart.x, pStart.y, pulseO, 0, Math.PI * 2);
  ctx.strokeStyle = "rgba(34, 211, 238, 0.55)";
  ctx.lineWidth = 1.8;
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(pStart.x, pStart.y, 4.8, 0, Math.PI * 2);
  ctx.fillStyle = "#22D3EE";
  ctx.fill();

  // Pin Tujuan (Pink/Magenta Pulse)
  const pulseD = 9 + Math.cos(t * 4) * 4;
  ctx.beginPath();
  ctx.arc(pEnd.x, pEnd.y, pulseD, 0, Math.PI * 2);
  ctx.strokeStyle = "rgba(244, 114, 182, 0.65)";
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(pEnd.x, pEnd.y, 5.5, 0, Math.PI * 2);
  ctx.fillStyle = "#F472B6";
  ctx.fill();

  // Label Asal & Tujuan
  ctx.font = "600 11px Inter, sans-serif";
  ctx.fillStyle = "#67E8F9";
  ctx.fillText(CFG.origin.name.split(" (")[0], pStart.x + 8, pStart.y - 6);
  ctx.fillStyle = "#F9A8D4";
  ctx.fillText(CFG.dest.name.split(" (")[0], pEnd.x + 9, pEnd.y - 8);

  requestAnimationFrame(render);
}}
requestAnimationFrame(render);
</script>
</body>
</html>'''


# Inisialisasi state aplikasi
if "sessions" not in st.session_state:
    loaded = load_sessions()
    if not loaded:
        initial = create_new_session("Rencana Wisata")
        loaded[initial["id"]] = initial
        save_sessions(loaded)
    st.session_state["sessions"] = loaded

if "current_session_id" not in st.session_state:
    st.session_state["current_session_id"] = next(iter(st.session_state["sessions"]))

if st.session_state["current_session_id"] not in st.session_state["sessions"]:
    st.session_state["current_session_id"] = next(iter(st.session_state["sessions"]))

if "ui_language" not in st.session_state or st.session_state["ui_language"] not in ("id", "en"):
    st.session_state["ui_language"] = "id"

if "selected_model" not in st.session_state or st.session_state["selected_model"] not in MODEL_OPTIONS:
    st.session_state["selected_model"] = MODEL_OPTIONS[0]

if "accent_color" not in st.session_state:
    st.session_state["accent_color"] = "#8B5CF6"

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "landing"

if "landing_tab" not in st.session_state:
    st.session_state["landing_tab"] = "beranda"

if "confirm_exit_chat" not in st.session_state:
    st.session_state["confirm_exit_chat"] = False

if "map_origin" not in st.session_state:
    st.session_state["map_origin"] = "Jakarta"

if "map_dest" not in st.session_state:
    st.session_state["map_dest"] = "Yogyakarta & Borobudur"


def reset_unsaved_chat_and_exit():
    """Menghapus sesi aktif (tidak disimpan saat keluar) dan kembali ke landing page."""
    cur_lang = st.session_state.get("ui_language", "id")
    t = UI_TEXTS.get(cur_lang, UI_TEXTS["id"])
    sid = st.session_state.get("current_session_id")
    sessions_map = st.session_state.get("sessions", {})
    if sid in sessions_map:
        del sessions_map[sid]
    if not sessions_map:
        fresh = create_new_session(t["default_session_title"], cur_lang)
        sessions_map[fresh["id"]] = fresh
    st.session_state["sessions"] = sessions_map
    st.session_state["current_session_id"] = next(iter(sessions_map))
    save_sessions(sessions_map)
    st.session_state["open_exit_dialog"] = False
    st.session_state["confirm_exit_chat"] = False
    st.session_state["active_page"] = "landing"
    st.session_state["landing_tab"] = "beranda"


def _cb_set_tab(tab_key: str):
    """Callback langsung pindah tab landing page tanpa double rerun."""
    st.session_state["landing_tab"] = tab_key


def _cb_enter_chat(prompt_val: str = ""):
    """Callback langsung masuk ke mode chatbot tanpa delay."""
    st.session_state["active_page"] = "chat"
    st.session_state["open_exit_dialog"] = False
    st.session_state["confirm_exit_chat"] = False
    if prompt_val:
        st.session_state["pending_prompt"] = prompt_val


def _cb_request_exit():
    """Callback membuka overlay konfirmasi keluar ke Beranda."""
    st.session_state["open_exit_dialog"] = True
    st.session_state.pop("delete_dialog_sid", None)
    st.session_state.pop("export_dialog_sid", None)


def _cb_clear_dialogs():
    """Membersihkan state dialog overlay yang sedang terbuka."""
    st.session_state["open_exit_dialog"] = False
    st.session_state["confirm_exit_chat"] = False
    st.session_state.pop("delete_dialog_sid", None)
    st.session_state.pop("export_dialog_sid", None)
    st.session_state.pop("export_pdf_done", None)


def _cb_request_delete(sid: str):
    """Callback membuka overlay konfirmasi hapus sesi obrolan."""
    st.session_state["delete_dialog_sid"] = sid
    st.session_state["open_exit_dialog"] = False
    st.session_state.pop("export_dialog_sid", None)


def _cb_request_export(sid: str):
    """Callback membuka overlay informasi & unduh export PDF sesi obrolan."""
    st.session_state["export_dialog_sid"] = sid
    st.session_state["open_exit_dialog"] = False
    st.session_state.pop("delete_dialog_sid", None)
    st.session_state.pop("export_pdf_done", None)


def _cb_mark_export_done():
    """Menandai PDF telah diekspor di dalam overlay."""
    st.session_state["export_pdf_done"] = True


def _cb_new_chat(ui_lang: str):
    """Callback langsung membuat topik chat baru."""
    t = UI_TEXTS.get(ui_lang, UI_TEXTS["id"])
    new_s = create_new_session(
        f"{t['new_topic_prefix']} {len(st.session_state['sessions']) + 1}",
        lang=ui_lang
    )
    st.session_state["sessions"][new_s["id"]] = new_s
    st.session_state["current_session_id"] = new_s["id"]
    st.session_state.pop("renaming_sid", None)
    save_sessions(st.session_state["sessions"])


def _cb_select_session(sid: str):
    """Callback langsung memuat riwayat percakapan."""
    st.session_state["current_session_id"] = sid


def _cb_toggle_pin(sid: str):
    """Callback semat / lepas sematan riwayat percakapan."""
    s_data = st.session_state["sessions"].get(sid)
    if s_data is not None:
        s_data["pinned"] = not bool(s_data.get("pinned", False))
        save_sessions(st.session_state["sessions"])


def _cb_start_rename(sid: str):
    """Callback membuka form ubah nama sesi."""
    st.session_state["renaming_sid"] = sid


def _cb_delete_session(sid: str, ui_lang: str):
    """Callback menghapus sesi percakapan."""
    t = UI_TEXTS.get(ui_lang, UI_TEXTS["id"])
    sessions = st.session_state["sessions"]
    if sid in sessions:
        del sessions[sid]
    if st.session_state.get("renaming_sid") == sid:
        st.session_state.pop("renaming_sid", None)
    if st.session_state.get("current_session_id") == sid:
        if sessions:
            st.session_state["current_session_id"] = next(iter(sessions))
        else:
            fresh = create_new_session(t["default_session_title"], ui_lang)
            sessions[fresh["id"]] = fresh
            st.session_state["current_session_id"] = fresh["id"]
    save_sessions(sessions)


def _cb_set_accent(p_hex: str):
    """Callback langsung mengganti warna aksen RGB."""
    st.session_state["accent_color"] = p_hex


def _cb_trigger_prompt(prompt_val: str):
    """Callback langsung mengirim kartu inspirasi wisata."""
    st.session_state["pending_prompt"] = prompt_val


def _render_exit_confirm_body():
    """Isi dialog konfirmasi keluar ke halaman utama sesuai bahasa aktif."""
    cur_lang = st.session_state.get("ui_language", "id")
    t = UI_TEXTS.get(cur_lang, UI_TEXTS["id"])
    st.markdown(f"""
    <div class="exit-dialog-body">
        <p class="exit-dialog-warn">{t["exit_warn"]}</p>
        <p class="exit-dialog-note">{t["exit_note"]}</p>
    </div>
    """, unsafe_allow_html=True)
    col_stay, col_leave = st.columns(2, gap="small")
    with col_stay:
        if st.button(t["exit_stay"], key="stay_in_chat_btn", use_container_width=True, type="secondary"):
            st.session_state["open_exit_dialog"] = False
            st.session_state["confirm_exit_chat"] = False
            st.rerun()
    with col_leave:
        if st.button(t["exit_leave"], key="confirm_exit_btn", use_container_width=True, type="primary"):
            reset_unsaved_chat_and_exit()
            st.rerun()


@st.dialog("⚠️ Keluar ke Halaman Utama?", on_dismiss=_cb_clear_dialogs)
def show_exit_confirm_dialog_id():
    """Overlay konfirmasi keluar (Bahasa Indonesia)."""
    _render_exit_confirm_body()


@st.dialog("⚠️ Return to Home Page?", on_dismiss=_cb_clear_dialogs)
def show_exit_confirm_dialog_en():
    """Overlay konfirmasi keluar (English)."""
    _render_exit_confirm_body()


def show_exit_confirm_dialog():
    """Menampilkan overlay konfirmasi sesuai bahasa aktif."""
    if st.session_state.get("ui_language", "id") == "en":
        show_exit_confirm_dialog_en()
    else:
        show_exit_confirm_dialog_id()


def _render_delete_confirm_body(sid: str):
    """Isi dialog konfirmasi hapus sesi obrolan."""
    cur_lang = st.session_state.get("ui_language", "id")
    t = UI_TEXTS.get(cur_lang, UI_TEXTS["id"])
    s_data = st.session_state.get("sessions", {}).get(sid)
    if not s_data:
        _cb_clear_dialogs()
        st.rerun()
        return
    title_safe = html.escape(s_data.get("title", "Percakapan"))
    msg_count = len([m for m in s_data.get("messages", []) if m.get("role") in ("user", "assistant")])
    st.markdown(f"""
    <div class="exit-dialog-body">
        <p class="exit-dialog-warn">{t["del_warn_fmt"].format(title=title_safe)}</p>
        <p class="exit-dialog-note">{t["del_note"].format(count=msg_count)}</p>
    </div>
    """, unsafe_allow_html=True)
    col_cancel, col_confirm = st.columns(2, gap="small")
    with col_cancel:
        if st.button(t["del_cancel"], key="cancel_delete_session_btn", use_container_width=True, type="secondary"):
            _cb_clear_dialogs()
            st.rerun()
    with col_confirm:
        if st.button(t["del_confirm"], key="confirm_delete_session_btn", use_container_width=True, type="primary"):
            _cb_delete_session(sid, cur_lang)
            _cb_clear_dialogs()
            st.rerun()


@st.dialog("🗑️ Hapus Sesi Obrolan?", on_dismiss=_cb_clear_dialogs)
def show_delete_confirm_dialog_id(sid: str):
    """Overlay konfirmasi hapus sesi obrolan (Bahasa Indonesia)."""
    _render_delete_confirm_body(sid)


@st.dialog("🗑️ Delete Chat Session?", on_dismiss=_cb_clear_dialogs)
def show_delete_confirm_dialog_en(sid: str):
    """Overlay konfirmasi hapus sesi obrolan (English)."""
    _render_delete_confirm_body(sid)


def show_delete_confirm_dialog(sid: str):
    """Menampilkan overlay konfirmasi hapus sesi obrolan sesuai bahasa aktif."""
    if st.session_state.get("ui_language", "id") == "en":
        show_delete_confirm_dialog_en(sid)
    else:
        show_delete_confirm_dialog_id(sid)


def _render_export_pdf_body(sid: str):
    """Isi dialog overlay export PDF sesi obrolan."""
    cur_lang = st.session_state.get("ui_language", "id")
    t = UI_TEXTS.get(cur_lang, UI_TEXTS["id"])
    s_data = st.session_state.get("sessions", {}).get(sid)
    if not s_data:
        _cb_clear_dialogs()
        st.rerun()
        return
    title_safe = html.escape(s_data.get("title", "Percakapan"))
    msg_count = len([m for m in s_data.get("messages", []) if m.get("role") in ("user", "assistant")])
    pdf_bytes = format_chat_export_pdf(s_data)
    st.markdown(f"""
    <div class="exit-dialog-body">
        <p class="exit-dialog-warn">{t["exp_warn_fmt"].format(title=title_safe)}</p>
        <p class="exit-dialog-note">{t["exp_note_fmt"].format(sid=sid, count=msg_count)}</p>
    </div>
    """, unsafe_allow_html=True)
    if st.session_state.get("export_pdf_done"):
        st.success(t["exp_done_msg"])
    col_close, col_dl = st.columns(2, gap="small")
    with col_close:
        if st.button(t["exp_cancel"], key="close_export_pdf_btn", use_container_width=True, type="secondary"):
            _cb_clear_dialogs()
            st.rerun()
    with col_dl:
        st.download_button(
            label=t["exp_download"],
            data=pdf_bytes,
            file_name=f"jelajah_{sid}.pdf",
            mime="application/pdf",
            key=f"confirm_export_pdf_btn_{sid}",
            type="primary",
            use_container_width=True,
            on_click=_cb_mark_export_done
        )


@st.dialog("📤 Export Percakapan ke PDF?", on_dismiss=_cb_clear_dialogs)
def show_export_pdf_dialog_id(sid: str):
    """Overlay export PDF sesi obrolan (Bahasa Indonesia)."""
    _render_export_pdf_body(sid)


@st.dialog("📤 Export Chat to PDF?", on_dismiss=_cb_clear_dialogs)
def show_export_pdf_dialog_en(sid: str):
    """Overlay export PDF sesi obrolan (English)."""
    _render_export_pdf_body(sid)


def show_export_pdf_dialog(sid: str):
    """Menampilkan overlay export PDF sesuai bahasa aktif."""
    if st.session_state.get("ui_language", "id") == "en":
        show_export_pdf_dialog_en(sid)
    else:
        show_export_pdf_dialog_id(sid)


def apply_custom_styles(accent_hex: str, is_landing: bool):
    """Menerapkan tema gelap ceramic dengan dukungan landing page dan chatbot."""
    r, g, b = _hex_to_rgb(accent_hex)
    accent_rgb = f"{r}, {g}, {b}"
    accent_light = _mix_hex(accent_hex, "#FFFFFF", 0.42)
    accent_soft = _mix_hex(accent_hex, "#FFFFFF", 0.65)
    accent_dark = _mix_hex(accent_hex, "#09080D", 0.35)
    rl, gl, bl = _hex_to_rgb(accent_light)
    accent_light_rgb = f"{rl}, {gl}, {bl}"

    bg_app = (
        f"radial-gradient(ellipse 80% 48% at 50% 0%, "
        f"rgba({accent_rgb}, 0.28) 0%, rgba({accent_rgb}, 0.09) 42%, #08070B 100%)"
    )
    text_primary = "#F5F3FF"
    text_muted = "#A4A0B3"
    ceramic_surface = "linear-gradient(180deg, rgba(31, 29, 38, 0.94) 0%, rgba(17, 16, 22, 0.97) 100%)"
    ceramic_hover = "linear-gradient(180deg, rgba(40, 37, 49, 0.96) 0%, rgba(23, 21, 30, 0.98) 100%)"
    ceramic_shadow = (
        "inset 0 1px 0 rgba(255, 255, 255, 0.11), "
        "inset 0 -1px 0 rgba(0, 0, 0, 0.45), "
        "0 10px 30px rgba(0, 0, 0, 0.50)"
    )
    control_bg = "#15141B"
    border_ceramic = "rgba(255, 255, 255, 0.09)"
    popover_bg = "#16151C"
    popover_border = "rgba(255, 255, 255, 0.10)"
    popover_hover = f"rgba({accent_rgb}, 0.22)"
    grad_brand = f"linear-gradient(90deg, {accent_hex} 0%, #6366F1 52%, #22D3EE 100%)"
    grad_btn = f"linear-gradient(90deg, {accent_hex} 0%, #6366F1 60%, #38BDF8 100%)"

    emblem_b64 = get_image_base64(str(EMBLEM_IMG_PATH))
    emblem_css_bg = (
        f'background-image: url("data:image/png;base64,{emblem_b64}");'
        if emblem_b64 else ""
    )
    bg_map_b64 = get_image_base64(str(BG_MAP_PATH))
    bg_map_css_val = (
        f'url("data:image/jpeg;base64,{bg_map_b64}")'
        if bg_map_b64 else "none"
    )

    sidebar_landing_css = """
    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stExpandSidebarButton"] {
        display: none !important;
    }
    .block-container,
    [data-testid="stMainBlockContainer"] {
        flex: 1 0 auto !important;
        max-width: 1120px !important;
        width: 100% !important;
        padding-top: 0.9rem !important;
        padding-bottom: 1.25rem !important;
        padding-left: clamp(1.2rem, 3vw, 2.5rem) !important;
        padding-right: clamp(1.2rem, 3vw, 2.5rem) !important;
        margin-left: auto !important;
        margin-right: auto !important;
    }
    """ if is_landing else f"""
    #jn-bg-stage {{
        display: none !important;
    }}
    .stApp {{
        background: radial-gradient(ellipse 75% 42% at 50% 0%, rgba({accent_rgb}, 0.16) 0%, rgba(34, 211, 238, 0.05) 38%, #07060B 78%) !important;
    }}
    """

    camper_loader_data_uri = "data:image/svg+xml;utf8," + urllib.parse.quote(
        get_camper_orbit_svg(28, accent_hex=accent_hex)
    )

    st.markdown(f"""
    <style>
    :root {{
        --jn-accent: {accent_hex};
        --jn-accent-light: {accent_light};
        --jn-accent-rgb: {accent_rgb};
        --jn-bg-img: {bg_map_css_val};
    }}

    /* Global Dark Obsidian Canvas + Animated Nusantara Batik Map Backdrop */
    html {{
        background-color: #07060B !important;
    }}
    body {{
        background: transparent !important;
        background-color: transparent !important;
    }}
    #root,
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {{
        position: relative !important;
        z-index: 1 !important;
        background: transparent !important;
        background-color: transparent !important;
    }}
    [data-testid="stDialog"],
    div.stDialog {{
        position: fixed !important;
        inset: 0 !important;
        z-index: 1000050 !important;
    }}
    .stApp {{
        color: {text_primary};
        font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    }}
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {{
        background: linear-gradient(180deg, rgba(7, 6, 11, 0) 0%, rgba(7, 6, 11, 0.72) 48%, rgba(7, 6, 11, 0.90) 100%) !important;
        background-color: transparent !important;
    }}
    div[data-testid="element-container"]:has(iframe[height="0"]),
    [data-testid="stElementContainer"]:has(iframe[height="0"]) {{
        height: 0 !important;
        min-height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
        overflow: hidden !important;
        position: fixed !important;
        pointer-events: none !important;
        opacity: 0 !important;
    }}

    /* Persistent Animated Nusantara Batik Background Stage */
    #jn-bg-stage {{
        position: fixed;
        inset: 0;
        width: 100vw;
        height: 100vh;
        overflow: hidden;
        pointer-events: none;
        z-index: 0;
        background: radial-gradient(ellipse 80% 55% at 50% 45%, rgba({accent_rgb}, 0.14) 0%, #07060B 75%);
    }}
    #jn-bg-stage .jn-bg-map-base {{
        position: absolute;
        inset: -3%;
        background-image: var(--jn-bg-img);
        background-size: cover;
        background-position: center center;
        background-repeat: no-repeat;
        opacity: 0.64;
        filter: brightness(0.95) saturate(1.12);
        animation: jnMapFloat 18s ease-in-out infinite;
        will-change: transform, opacity;
    }}
    #jn-bg-stage .jn-bg-nebula {{
        position: absolute;
        inset: -12%;
        background:
            radial-gradient(42% 38% at 22% 48%, rgba({accent_rgb}, 0.20) 0%, transparent 70%),
            radial-gradient(38% 36% at 72% 32%, rgba(34, 211, 238, 0.12) 0%, transparent 72%),
            radial-gradient(34% 34% at 58% 68%, rgba({accent_light_rgb}, 0.14) 0%, transparent 70%);
        mix-blend-mode: screen;
        animation: jnNebulaDrift 14s ease-in-out infinite alternate;
        will-change: transform, opacity;
    }}
    #jn-bg-stage .jn-bg-map-glow {{
        position: absolute;
        inset: -3%;
        background-image: var(--jn-bg-img);
        background-size: cover;
        background-position: center center;
        background-repeat: no-repeat;
        mix-blend-mode: screen;
        filter: brightness(2.85) contrast(1.28) saturate(1.65) drop-shadow(0 0 14px rgba({accent_rgb}, 0.75));
        opacity: var(--jn-cursor-opacity, 0.40);
        -webkit-mask-image: radial-gradient(330px circle at var(--jn-mx, 50%) var(--jn-my, 50%), rgba(0,0,0,1) 0%, rgba(0,0,0,0.72) 36%, rgba(0,0,0,0.18) 64%, transparent 86%);
        mask-image: radial-gradient(330px circle at var(--jn-mx, 50%) var(--jn-my, 50%), rgba(0,0,0,1) 0%, rgba(0,0,0,0.72) 36%, rgba(0,0,0,0.18) 64%, transparent 86%);
        animation: jnMapFloat 18s ease-in-out infinite;
        transition: opacity 0.28s ease;
        will-change: transform, opacity;
    }}
    #jn-bg-stage .jn-bg-cursor-aura {{
        position: absolute;
        inset: 0;
        mix-blend-mode: screen;
        opacity: var(--jn-cursor-opacity, 0.35);
        background:
            radial-gradient(240px circle at var(--jn-mx, 50%) var(--jn-my, 50%), rgba({accent_light_rgb}, 0.36) 0%, rgba({accent_rgb}, 0.20) 36%, rgba(34, 211, 238, 0.08) 58%, transparent 78%);
        animation: jnCursorAuraPulse 2.8s ease-in-out infinite;
        transition: opacity 0.28s ease;
    }}
    #jn-bg-stage #jn-bg-sparks {{
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        pointer-events: none;
    }}
    #jn-bg-stage .jn-bg-vignette {{
        position: absolute;
        inset: 0;
        background: radial-gradient(ellipse 90% 85% at 50% 48%, rgba(7, 6, 11, 0.08) 38%, rgba(7, 6, 11, 0.78) 100%);
    }}
    @keyframes jnMapFloat {{
        0%, 100% {{ transform: scale(1.03) translate3d(0px, 0px, 0); }}
        50% {{ transform: scale(1.06) translate3d(-0.6%, -0.8%, 0); }}
    }}
    @keyframes jnNebulaDrift {{
        0% {{ transform: translate3d(-1.5%, -1%, 0) scale(1); opacity: 0.78; }}
        100% {{ transform: translate3d(1.8%, 1.4%, 0) scale(1.07); opacity: 1; }}
    }}
    @keyframes jnCursorAuraPulse {{
        0%, 100% {{ filter: brightness(0.95); }}
        50% {{ filter: brightness(1.22); }}
    }}
    header[data-testid="stHeader"] {{
        background-color: transparent !important;
        height: 2.4rem !important;
    }}
    [data-testid="stAppDeployButton"],
    .stAppDeployButton,
    #MainMenu,
    [data-testid="stStatusWidget"] {{
        display: none !important;
    }}

    /* Dialog Overlay Backdrop Blur (Untuk Konfirmasi Keluar) */
    [data-testid="stDialog"] > div:first-child {{
        backdrop-filter: blur(14px) !important;
        -webkit-backdrop-filter: blur(14px) !important;
        background-color: rgba(6, 5, 10, 0.72) !important;
    }}
    [data-testid="stDialog"] [role="dialog"] {{
        background: {ceramic_surface} !important;
        border: 1px solid rgba({accent_rgb}, 0.42) !important;
        border-radius: 20px !important;
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.75), 0 0 36px rgba({accent_rgb}, 0.25) !important;
        color: {text_primary} !important;
    }}
    [data-testid="stDialog"] h2,
    [data-testid="stDialog"] p {{
        color: {text_primary} !important;
    }}
    .exit-dialog-warn {{
        font-size: 0.96rem;
        line-height: 1.5;
        margin-bottom: 8px;
    }}
    .exit-dialog-note {{
        font-size: 0.86rem;
        color: {text_muted} !important;
        background: rgba({accent_rgb}, 0.12);
        border: 1px solid rgba({accent_rgb}, 0.28);
        border-radius: 12px;
        padding: 10px 12px;
        line-height: 1.45;
        margin-bottom: 14px;
    }}
    [data-testid="stDialog"] div.stButton button[kind="primary"],
    [data-testid="stDialog"] div.stDownloadButton button[kind="primary"] {{
        background: {grad_btn} !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 999px !important;
        font-weight: 600 !important;
        box-shadow: 0 0 18px rgba({accent_rgb}, 0.42) !important;
    }}
    [data-testid="stDialog"] div.stButton button[kind="primary"] p,
    [data-testid="stDialog"] div.stDownloadButton button[kind="primary"] p {{
        color: #FFFFFF !important;
    }}
    [data-testid="stDialog"] div.stButton button[kind="secondary"] {{
        background: {ceramic_surface} !important;
        color: {text_primary} !important;
        border: 1px solid {border_ceramic} !important;
        border-radius: 999px !important;
    }}

    /* ============ LANDING PAGE STYLES ============ */
    .lp-brand {{
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 4px 0;
    }}
    .lp-brand-logo {{
        width: 36px;
        height: 36px;
        object-fit: contain;
        filter: drop-shadow(0 0 12px rgba({accent_rgb}, 0.55));
    }}
    .lp-brand-name {{
        font-size: 1.22rem;
        font-weight: 700;
        color: #FFFFFF;
        letter-spacing: -0.02em;
    }}
    .lp-brand-grad {{
        background: {grad_brand};
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }}

    /* Navbar Transparan 50% Blur (Tanpa Kotak Luar) */
    .st-key-lp_nav_pill_box {{
        background: rgba(16, 15, 24, 0.50) !important;
        backdrop-filter: blur(20px) saturate(155%) !important;
        -webkit-backdrop-filter: blur(20px) saturate(155%) !important;
        border: 1px solid rgba(255, 255, 255, 0.14) !important;
        border-radius: 999px !important;
        padding: 5px 8px !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12), 0 8px 28px rgba(0, 0, 0, 0.36) !important;
    }}
    .st-key-lp_nav_pill_box [data-testid="stHorizontalBlock"] {{
        gap: 4px !important;
        align-items: center !important;
    }}
    .stMain .st-key-lp_nav_pill_box div.stButton > button,
    .stMain .st-key-lp_nav_pill_box div.stButton > button[kind="secondary"],
    .stMain .st-key-lp_nav_pill_box div.stButton > button[kind="tertiary"] {{
        background: transparent !important;
        border: 1px solid transparent !important;
        border-radius: 10px !important;
        padding: 0.40rem 0.75rem !important;
        min-height: 0 !important;
        box-shadow: none !important;
        backdrop-filter: none !important;
        justify-content: center !important;
        align-items: center !important;
        text-align: center !important;
        transition: background 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease !important;
    }}
    .stMain .st-key-lp_nav_pill_box div.stButton > button p {{
        color: #9C98AE !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        text-align: center !important;
        width: 100% !important;
        margin: 0 !important;
    }}
    .stMain .st-key-lp_nav_pill_box div.stButton > button:hover {{
        background: rgba(255, 255, 255, 0.07) !important;
        border-color: rgba(255, 255, 255, 0.09) !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.10) !important;
        transform: none !important;
    }}
    .stMain .st-key-lp_nav_pill_box div.stButton > button:hover p {{
        color: #FFFFFF !important;
    }}
    .stMain .st-key-lp_nav_pill_box div.stButton > button[kind="tertiary"],
    .stMain .st-key-lp_nav_pill_box div.stButton > button[kind="tertiary"]:hover {{
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.11) 0%, rgba({accent_rgb}, 0.16) 100%) !important;
        border: 1px solid rgba({accent_light_rgb}, 0.34) !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.16), 0 0 16px rgba({accent_rgb}, 0.18) !important;
    }}
    .stMain .st-key-lp_nav_pill_box div.stButton > button[kind="tertiary"] p {{
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }}
    .st-key-lp_nav_ai_btn button {{
        border-radius: 12px !important;
    }}

    .lp-tag-pill {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 16px;
        border-radius: 999px;
        background: rgba(22, 20, 30, 0.88);
        border: 1px solid rgba(255, 255, 255, 0.12);
        color: #E2E0EC;
        font-size: 0.82rem;
        font-weight: 500;
        margin: 1.35rem auto 0.95rem auto;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }}
    .lp-hero-box {{
        text-align: center;
        max-width: 760px;
        margin: 0 auto 1.2rem auto;
    }}
    .lp-hero-title {{
        font-size: clamp(2.1rem, 4.4vw, 3.3rem);
        font-weight: 800;
        line-height: 1.12;
        color: #FFFFFF;
        margin: 0 0 14px 0;
        letter-spacing: -0.03em;
    }}
    .lp-hero-grad {{
        background: {grad_brand};
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }}
    .lp-hero-sub {{
        font-size: 1.02rem;
        color: {text_muted};
        line-height: 1.6;
        max-width: 600px;
        margin: 0 auto;
    }}

    /* Primary Glowing Buttons */
    .stMain div.stButton button[kind="primary"] {{
        background: {grad_btn} !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 999px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        padding: 0.5rem 1.2rem !important;
        box-shadow: 0 0 24px rgba({accent_rgb}, 0.52), inset 0 1px 0 rgba(255, 255, 255, 0.34) !important;
        transition: all 0.2s ease !important;
    }}
    .stMain div.stButton button[kind="primary"] p {{
        color: #FFFFFF !important;
    }}
    .stMain div.stButton button[kind="primary"]:hover {{
        transform: translateY(-1px);
        box-shadow: 0 0 32px rgba({accent_rgb}, 0.72), inset 0 1px 0 rgba(255, 255, 255, 0.42) !important;
    }}
    .stMain .st-key-lp_hero_plan div.stButton > button[kind="secondary"] {{
        background: rgba(22, 20, 30, 0.90) !important;
        border: 1px solid rgba(255, 255, 255, 0.14) !important;
        border-radius: 999px !important;
        padding: 0.5rem 1.2rem !important;
        min-height: 0 !important;
        justify-content: center !important;
        align-items: center !important;
        text-align: center !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
    }}
    .stMain .st-key-lp_hero_plan div.stButton > button[kind="secondary"] p {{
        color: #FFFFFF !important;
        font-size: 0.88rem !important;
        font-weight: 600 !important;
        text-align: center !important;
        width: 100% !important;
    }}
    .stMain .st-key-lp_hero_plan div.stButton > button[kind="secondary"]:hover {{
        border-color: rgba({accent_rgb}, 0.65) !important;
        background: rgba(34, 31, 46, 0.95) !important;
        transform: translateY(-1px);
    }}

    /* Interactive 3D Map Ceramic Mockup Window */
    [class*="st-key-lp_mockup_box"] {{
        max-width: 980px !important;
        margin: 1.6rem auto 2.8rem auto !important;
        background: linear-gradient(180deg, rgba(24, 23, 34, 0.95) 0%, rgba(12, 11, 18, 0.98) 100%) !important;
        border: 1px solid rgba(255, 255, 255, 0.10) !important;
        border-radius: 22px !important;
        padding: 16px 18px 18px 18px !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.10), 0 24px 60px rgba(0, 0, 0, 0.65), 0 0 44px rgba({accent_rgb}, 0.14) !important;
    }}
    .mockup-topbar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        padding-bottom: 12px;
        margin-bottom: 12px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        flex-wrap: wrap;
    }}
    .mockup-dots {{
        display: flex;
        gap: 6px;
    }}
    .mockup-dots span {{
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: rgba(255, 255, 255, 0.18);
    }}
    .mockup-brand-mini {{
        display: flex;
        align-items: center;
        gap: 6px;
        font-size: 0.86rem;
        color: #FFFFFF;
    }}
    .mockup-brand-mini b {{
        color: {accent_light};
    }}
    .mock-logo-img {{
        width: 20px;
        height: 20px;
        object-fit: contain;
    }}
    .mockup-pill-right {{
        font-size: 0.76rem;
        color: #E9D5FF;
        background: rgba({accent_rgb}, 0.18);
        border: 1px solid rgba({accent_rgb}, 0.34);
        border-radius: 999px;
        padding: 4px 12px;
    }}
    .map-info-panel {{
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 12px 14px;
        margin: 8px 0 12px 0;
    }}
    .map-info-row {{
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        color: {text_muted};
        margin-bottom: 6px;
    }}
    .map-info-row b {{
        color: #FFFFFF;
    }}
    [class*="st-key-lp_map_depart_btn"] button {{
        animation: pulseGlowBtn 2.4s infinite ease-in-out;
    }}
    @keyframes pulseGlowBtn {{
        0%, 100% {{ box-shadow: 0 0 22px rgba({accent_rgb}, 0.50), inset 0 1px 0 rgba(255, 255, 255, 0.34); }}
        50% {{ box-shadow: 0 0 36px rgba({accent_rgb}, 0.85), 0 0 14px rgba(34, 211, 238, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.42); }}
    }}

    /* Feature Cards & Tentang Section */
    .lp-section-head {{
        text-align: center;
        margin: 1rem auto 1.6rem auto;
    }}
    .lp-section-head h2 {{
        font-size: 1.85rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0 0 8px 0;
    }}
    .lp-section-head p {{
        font-size: 0.95rem;
        color: {text_muted};
        margin: 0;
    }}
    .feat-card {{
        background: {ceramic_surface};
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 20px;
        padding: 24px 20px;
        height: 100%;
        min-height: 220px;
        box-shadow: {ceramic_shadow};
        transition: transform 0.2s ease, border-color 0.2s ease;
    }}
    .feat-card:hover {{
        transform: translateY(-3px);
        border-color: rgba({accent_rgb}, 0.55);
    }}
    .feat-icon-box {{
        width: 58px;
        height: 58px;
        border-radius: 16px;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 18px;
        border: 1px solid rgba(255, 255, 255, 0.14);
        backdrop-filter: blur(10px);
    }}
    .feat-icon-gold {{
        background: radial-gradient(circle at 30% 25%, rgba(245, 158, 11, 0.28), rgba(24, 20, 32, 0.95));
        box-shadow: 0 0 24px rgba(245, 158, 11, 0.24);
    }}
    .feat-icon-cyan {{
        background: radial-gradient(circle at 30% 25%, rgba(34, 211, 238, 0.26), rgba(16, 22, 34, 0.95));
        box-shadow: 0 0 24px rgba(34, 211, 238, 0.24);
    }}
    .feat-icon-purple {{
        background: radial-gradient(circle at 30% 25%, rgba(192, 132, 252, 0.30), rgba(24, 18, 34, 0.95));
        box-shadow: 0 0 24px rgba(168, 85, 247, 0.28);
    }}
    .feat-title {{
        font-size: 1.05rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0 0 8px 0;
        line-height: 1.3;
    }}
    .feat-desc {{
        font-size: 0.87rem;
        color: {text_muted};
        line-height: 1.55;
        margin: 0;
    }}
    .about-card {{
        background: {ceramic_surface};
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 22px;
        padding: 26px 28px;
        margin-top: 1.2rem;
        box-shadow: {ceramic_shadow};
    }}
    .about-title {{
        font-size: 1.3rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0 0 8px 0;
    }}
    .about-text {{
        font-size: 0.93rem;
        color: #C9C5D6;
        line-height: 1.65;
        margin-bottom: 14px;
    }}
    .about-list {{
        margin: 0;
        padding-left: 1.2rem;
        color: #D8D4E6;
        font-size: 0.9rem;
        line-height: 1.7;
    }}
    .faq-section-wrap {{
        margin-top: 1.4rem;
        display: flex;
        flex-direction: column;
        gap: 10px;
    }}
    .faq-header-row {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        margin-bottom: 4px;
        flex-wrap: wrap;
    }}
    .faq-heading {{
        font-size: 1.15rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0;
    }}
    .faq-sub {{
        font-size: 0.86rem;
        color: #A4A0B3;
        margin: 2px 0 6px 0;
    }}
    details.faq-item {{
        background: {ceramic_surface};
        border: 1px solid rgba(255, 255, 255, 0.085);
        border-radius: 16px;
        padding: 0;
        overflow: hidden;
        box-shadow: {ceramic_shadow};
        transition: border-color 0.2s ease, box-shadow 0.2s ease, background 0.2s ease;
    }}
    details.faq-item:hover,
    details.faq-item[open] {{
        border-color: rgba({accent_rgb}, 0.55);
        box-shadow: 0 10px 26px rgba({accent_rgb}, 0.14);
    }}
    details.faq-item summary.faq-q {{
        list-style: none;
        cursor: pointer;
        padding: 15px 20px;
        font-size: 0.94rem;
        font-weight: 600;
        color: #F4F2FA;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 14px;
        user-select: none;
    }}
    details.faq-item summary.faq-q::-webkit-details-marker {{
        display: none;
    }}
    details.faq-item summary.faq-q::after {{
        content: "+";
        font-size: 1.18rem;
        font-weight: 500;
        color: {accent_light};
        flex-shrink: 0;
        transition: transform 0.2s ease, color 0.2s ease;
    }}
    details.faq-item[open] summary.faq-q::after {{
        content: "−";
        color: {accent_hex};
    }}
    details.faq-item .faq-a {{
        padding: 0 20px 16px 20px;
        font-size: 0.89rem;
        color: #C7C3D6;
        line-height: 1.62;
        border-top: 1px solid rgba(255, 255, 255, 0.055);
        padding-top: 12px;
    }}

    /* Tombol Expand & Collapse Sidebar Ceramic (Selalu Terlihat & Responsif) */
    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="stExpandSidebarButton"],
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stSidebarHeader"] button,
    header[data-testid="stHeader"] button[kind="headerNoPadding"],
    header[data-testid="stHeader"] button[data-testid="baseButton-headerNoPadding"] {{
        background: {ceramic_surface} !important;
        color: {text_primary} !important;
        border: 1px solid {border_ceramic} !important;
        border-radius: 12px !important;
        opacity: 1 !important;
        visibility: visible !important;
        pointer-events: auto !important;
        box-shadow: {ceramic_shadow} !important;
        transition: all 0.18s ease !important;
    }}
    [data-testid="stSidebarCollapseButton"] {{
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        position: relative !important;
        z-index: 20 !important;
    }}
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"]) [data-testid="stSidebarCollapsedControl"],
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"]) [data-testid="stExpandSidebarButton"],
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"]) [data-testid="stSidebarCollapsedControl"],
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"]) [data-testid="stExpandSidebarButton"] {{
        position: fixed !important;
        top: 0.85rem !important;
        left: 0.95rem !important;
        z-index: 999999 !important;
        visibility: visible !important;
        opacity: 1 !important;
        display: inline-flex !important;
    }}
    [data-testid="stSidebarCollapsedControl"] button:hover,
    [data-testid="stExpandSidebarButton"]:hover,
    [data-testid="stSidebarCollapseButton"] button:hover,
    [data-testid="stSidebarHeader"] button:hover,
    header[data-testid="stHeader"] button[kind="headerNoPadding"]:hover,
    header[data-testid="stHeader"] button[data-testid="baseButton-headerNoPadding"]:hover {{
        background: {ceramic_hover} !important;
        border-color: rgba({accent_rgb}, 0.65) !important;
        box-shadow: 0 0 18px rgba({accent_rgb}, 0.28), {ceramic_shadow} !important;
    }}
    [data-testid="stSidebarCollapsedControl"] button svg,
    [data-testid="stSidebarCollapsedControl"] button path,
    [data-testid="stExpandSidebarButton"] svg,
    [data-testid="stExpandSidebarButton"] path,
    [data-testid="stSidebarCollapseButton"] button svg,
    [data-testid="stSidebarCollapseButton"] button path,
    [data-testid="stSidebarHeader"] button svg,
    [data-testid="stSidebarHeader"] button path,
    [data-testid="stSidebarCollapsedControl"] span,
    [data-testid="stExpandSidebarButton"] span,
    [data-testid="stSidebarCollapseButton"] span,
    [data-testid="stSidebarHeader"] button span {{
        color: {text_primary} !important;
        fill: {text_primary} !important;
    }}

    /* Responsif Full-Window Centered saat Sidebar Ditutup vs Menyesuaikan saat Sidebar Dibuka */
    [data-testid="stMain"],
    main[data-testid="stMain"],
    main.stMain,
    [data-testid="stAppScrollToBottomContainer"] {{
        flex: 1 1 0% !important;
        min-width: 0 !important;
        width: 100% !important;
        align-items: stretch !important;
        overflow-x: hidden !important;
        overflow-y: auto !important;
        overscroll-behavior-y: contain !important;
    }}
    .block-container,
    [data-testid="stMainBlockContainer"] {{
        flex: 1 0 auto !important;
        padding-top: 1.15rem !important;
        padding-bottom: 1.25rem !important;
        max-width: 860px !important;
        width: 100% !important;
        margin-left: auto !important;
        margin-right: auto !important;
        transition: max-width 0.22s ease, padding 0.22s ease !important;
    }}
    .st-key-page_chat_root,
    [class*="st-key-lp_tab_body_"] {{
        animation: jnSoftFadeIn 0.16s ease-out;
    }}
    @keyframes jnSoftFadeIn {{
        from {{ opacity: 0.72; transform: translateY(3px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="false"]) [data-testid="stMainBlockContainer"],
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="false"]) .block-container,
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="true"]) [data-testid="stMainBlockContainer"],
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="true"]) .block-container {{
        max-width: 860px !important;
        margin-left: auto !important;
        margin-right: auto !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
    }}
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"]) [data-testid="stMainBlockContainer"],
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"]) .block-container,
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"]) [data-testid="stMainBlockContainer"],
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"]) .block-container {{
        max-width: 100% !important;
        width: 100% !important;
        margin-left: auto !important;
        margin-right: auto !important;
        padding-left: clamp(2.5rem, 6vw, 5.5rem) !important;
        padding-right: clamp(2.5rem, 6vw, 5.5rem) !important;
    }}
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"]) .st-key-page_chat_root [data-testid="stHorizontalBlock"],
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"]) .saved-prompts-label,
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"]) .hero-wrapper,
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"]) .footer-disclaimer,
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"]) .st-key-page_chat_root [data-testid="stHorizontalBlock"],
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"]) .saved-prompts-label,
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"]) .hero-wrapper,
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"]) .footer-disclaimer {{
        max-width: min(1080px, 92%) !important;
        margin-left: auto !important;
        margin-right: auto !important;
    }}
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"]) .user-msg-row,
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"]) .stChatMessage,
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"]) .camper-loader-wrap,
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"]) [data-testid="stChatInput"],
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"]) .user-msg-row,
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"]) .stChatMessage,
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"]) .camper-loader-wrap,
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"]) [data-testid="stChatInput"] {{
        max-width: min(1080px, 92%) !important;
        width: 100% !important;
        margin-left: auto !important;
        margin-right: auto !important;
    }}
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"]) [data-testid="stBottom"] > div,
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"]) [data-testid="stBottom"] > div > div,
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"]) [data-testid="stBottom"] > div,
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"]) [data-testid="stBottom"] > div > div {{
        max-width: 100% !important;
        width: 100% !important;
        margin-left: auto !important;
        margin-right: auto !important;
        padding-left: clamp(2rem, 5vw, 4.5rem) !important;
        padding-right: clamp(2rem, 5vw, 4.5rem) !important;
    }}
    [data-testid="stBottom"] {{
        position: sticky !important;
        bottom: 0 !important;
        z-index: 30 !important;
        flex-shrink: 0 !important;
        background: linear-gradient(180deg, rgba(7, 6, 11, 0) 0%, rgba(7, 6, 11, 0.78) 38%, rgba(7, 6, 11, 0.94) 100%) !important;
        border-top: none !important;
        padding-top: 0.45rem !important;
        padding-bottom: 0.85rem !important;
        width: 100% !important;
        max-width: 100% !important;
    }}
    [data-testid="stBottom"] > div {{
        background: transparent !important;
        border-top: none !important;
        width: 100% !important;
        max-width: 100% !important;
    }}

    /* Floating Glass Sidebar (~80% Opacity Glassmorphism) */
    [data-testid="stSidebar"] {{
        background: transparent !important;
        border-right: none !important;
    }}
    [data-testid="stSidebar"]:not([data-collapsed="true"]):not([aria-expanded="false"]),
    [data-testid="stSidebar"][data-collapsed="false"],
    [data-testid="stSidebar"][aria-expanded="true"] {{
        min-width: 268px !important;
        max-width: 282px !important;
        width: 274px !important;
        padding: 12px 0 12px 12px !important;
    }}
    [data-testid="stSidebar"]:not([data-collapsed="true"]):not([aria-expanded="false"]) [data-testid="stSidebarContent"],
    [data-testid="stSidebar"][data-collapsed="false"] [data-testid="stSidebarContent"],
    [data-testid="stSidebar"][aria-expanded="true"] > div:first-child {{
        background: linear-gradient(180deg, rgba(24, 22, 36, 0.80) 0%, rgba(14, 13, 21, 0.80) 100%) !important;
        backdrop-filter: blur(18px) saturate(145%) !important;
        -webkit-backdrop-filter: blur(18px) saturate(145%) !important;
        border: 1px solid rgba(255, 255, 255, 0.13) !important;
        border-radius: 22px !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.14), 0 18px 42px rgba(0, 0, 0, 0.60) !important;
        height: calc(100vh - 24px) !important;
        overflow-y: auto !important;
    }}
    [data-testid="stSidebar"][data-collapsed="true"],
    [data-testid="stSidebar"][aria-expanded="false"] {{
        position: fixed !important;
        left: -340px !important;
        min-width: 0 !important;
        max-width: 0 !important;
        width: 0 !important;
        flex: 0 0 0px !important;
        padding: 0 !important;
        margin: 0 !important;
        border: none !important;
        overflow: hidden !important;
        visibility: hidden !important;
        pointer-events: none !important;
    }}
    [data-testid="stSidebar"] .block-container {{
        padding-top: 0.65rem !important;
        padding-bottom: 1rem !important;
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
    }}
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label {{
        color: {text_primary};
    }}

    /* Clickable Brand Header di Atas Sidebar (Logo + JelajahNusantara -> Kembali ke Beranda) */
    .st-key-sidebar_brand_home_btn {{
        margin-bottom: 10px !important;
    }}
    .st-key-sidebar_brand_home_btn button {{
        background: transparent !important;
        border: 1px solid transparent !important;
        border-radius: 14px !important;
        padding: 6px 8px !important;
        justify-content: flex-start !important;
        text-align: left !important;
        box-shadow: none !important;
        width: 100% !important;
        transition: background 0.18s ease, border-color 0.18s ease !important;
    }}
    .st-key-sidebar_brand_home_btn button:hover {{
        background: rgba(255, 255, 255, 0.05) !important;
        border-color: rgba({accent_rgb}, 0.40) !important;
    }}
    .st-key-sidebar_brand_home_btn button p {{
        display: flex !important;
        align-items: center !important;
        gap: 10px !important;
        font-size: 1.06rem !important;
        font-weight: 700 !important;
        color: #FFFFFF !important;
        margin: 0 !important;
    }}
    .st-key-sidebar_brand_home_btn button p::before {{
        content: "";
        width: 32px;
        height: 32px;
        border-radius: 9px;
        flex-shrink: 0;
        {emblem_css_bg}
        background-size: contain;
        background-repeat: no-repeat;
        background-position: center;
        filter: drop-shadow(0 0 10px rgba({accent_rgb}, 0.50));
    }}

    .sidebar-divider {{
        height: 1px;
        background: rgba(255, 255, 255, 0.07);
        margin: 12px 2px;
    }}

    /* Tombol + Chat Baru */
    [data-testid="stSidebar"] div.stButton > button[kind="primary"] {{
        background: {ceramic_surface} !important;
        color: {text_primary} !important;
        border: 1px solid rgba(255, 255, 255, 0.11) !important;
        border-radius: 999px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        padding: 0.5rem 0.9rem !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12), 0 6px 18px rgba(0, 0, 0, 0.35) !important;
        transition: all 0.18s ease !important;
    }}
    [data-testid="stSidebar"] div.stButton > button[kind="primary"] p {{
        color: {text_primary} !important;
    }}
    [data-testid="stSidebar"] div.stButton > button[kind="primary"]:hover {{
        background: {ceramic_hover} !important;
        border-color: rgba({accent_rgb}, 0.65) !important;
        box-shadow: 0 0 16px rgba({accent_rgb}, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.14) !important;
    }}

    /* Sidebar History Rows & Menu Titik 3 Bersih (Tanpa chevron/none) */
    .history-group-label {{
        font-size: 0.70rem;
        font-weight: 600;
        color: {text_muted};
        margin: 12px 0 6px 6px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}
    [data-testid="stSidebar"] div.stButton button[kind="secondary"],
    [data-testid="stSidebar"] div.stButton button[data-testid="stBaseButton-secondary"] {{
        background: transparent !important;
        color: #B8B4C4 !important;
        border: 1px solid transparent !important;
        border-radius: 999px !important;
        text-align: left !important;
        justify-content: flex-start !important;
        padding: 0.38rem 0.7rem !important;
        font-size: 0.84rem !important;
        font-weight: 400 !important;
        box-shadow: none !important;
        transition: all 0.16s ease !important;
    }}
    [data-testid="stSidebar"] div.stButton button[kind="secondary"]:hover,
    [data-testid="stSidebar"] div.stButton button[data-testid="stBaseButton-secondary"]:hover {{
        background: rgba(255, 255, 255, 0.05) !important;
        color: {text_primary} !important;
    }}
    [data-testid="stSidebar"] div.stButton button[kind="tertiary"],
    [data-testid="stSidebar"] div.stButton button[data-testid="stBaseButton-tertiary"] {{
        position: relative !important;
        background: linear-gradient(90deg, rgba({accent_rgb}, 0.24) 0%, rgba(255, 255, 255, 0.03) 65%, transparent 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid rgba({accent_rgb}, 0.45) !important;
        border-radius: 999px !important;
        text-align: left !important;
        justify-content: flex-start !important;
        padding: 0.38rem 0.75rem 0.38rem 0.9rem !important;
        font-size: 0.84rem !important;
        font-weight: 600 !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08), 0 0 18px rgba({accent_rgb}, 0.20) !important;
    }}
    [data-testid="stSidebar"] div.stButton button[kind="tertiary"]::before,
    [data-testid="stSidebar"] div.stButton button[data-testid="stBaseButton-tertiary"]::before {{
        content: "";
        position: absolute;
        left: -6px;
        top: 50%;
        transform: translateY(-50%);
        width: 3.5px;
        height: 20px;
        border-radius: 999px;
        background: {accent_light};
        box-shadow: 0 0 12px rgba({accent_rgb}, 0.95), 0 0 4px rgba({accent_light_rgb}, 0.9);
    }}
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stColumn"]:first-child div.stButton button {{
        justify-content: flex-start !important;
        text-align: left !important;
    }}
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stColumn"]:first-child div.stButton button > div,
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stColumn"]:first-child div.stButton button p {{
        width: 100% !important;
        text-align: left !important;
        justify-content: flex-start !important;
    }}
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:not([data-testid="stExpander"] [data-testid="stHorizontalBlock"]):not(form [data-testid="stHorizontalBlock"]) [data-testid="stColumn"]:last-child {{
        opacity: 0;
        transition: opacity 0.15s ease;
    }}
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:not([data-testid="stExpander"] [data-testid="stHorizontalBlock"]):not(form [data-testid="stHorizontalBlock"]):hover [data-testid="stColumn"]:last-child,
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:not([data-testid="stExpander"] [data-testid="stHorizontalBlock"]):not(form [data-testid="stHorizontalBlock"]):focus-within [data-testid="stColumn"]:last-child,
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:not([data-testid="stExpander"] [data-testid="stHorizontalBlock"]):not(form [data-testid="stHorizontalBlock"]) [data-testid="stColumn"]:last-child:has([aria-expanded="true"]) {{
        opacity: 1;
    }}
    [data-testid="stSidebar"] [data-testid="stPopoverButton"] {{
        background: transparent !important;
        padding: 0.25rem 0 !important;
        justify-content: center !important;
        min-height: 0 !important;
        min-width: 28px !important;
        border: none !important;
        color: {text_muted} !important;
        box-shadow: none !important;
    }}
    [data-testid="stSidebar"] [data-testid="stPopoverButton"]:hover {{
        background: rgba(255, 255, 255, 0.08) !important;
        color: {text_primary} !important;
        border-radius: 50% !important;
    }}
    [data-testid="stSidebar"] [data-testid="stPopoverButton"] [aria-hidden="true"],
    [data-testid="stSidebar"] [data-testid="stPopoverButton"] [data-testid="stIconMaterial"],
    [data-testid="stSidebar"] [data-testid="stPopoverButton"] svg {{
        display: none !important;
    }}
    [data-testid="stSidebar"] [data-testid="stPopoverButton"] p {{
        text-align: center !important;
        overflow: visible !important;
        text-overflow: clip !important;
        font-size: 1.05rem !important;
        font-weight: 700 !important;
        line-height: 1 !important;
        color: {text_muted} !important;
        margin: 0 !important;
    }}

    /* Popover Menu Card Ceramic */
    [data-testid="stPopoverBody"] {{
        background: {ceramic_surface} !important;
        border: 1px solid {popover_border} !important;
        border-radius: 16px !important;
        padding: 6px !important;
        min-width: 188px !important;
        box-shadow: {ceramic_shadow} !important;
        backdrop-filter: blur(18px) !important;
    }}
    [data-testid="stPopoverBody"] div.stButton,
    [data-testid="stPopoverBody"] div.stDownloadButton {{
        margin-bottom: 2px !important;
    }}
    [data-testid="stPopoverBody"] div.stButton button,
    [data-testid="stPopoverBody"] div.stDownloadButton button {{
        background: transparent !important;
        color: {text_primary} !important;
        border: none !important;
        border-radius: 10px !important;
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 0.45rem 0.65rem !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        width: 100% !important;
        box-shadow: none !important;
    }}
    [data-testid="stPopoverBody"] div.stButton button:hover,
    [data-testid="stPopoverBody"] div.stDownloadButton button:hover {{
        background: {popover_hover} !important;
        color: {text_primary} !important;
    }}
    [data-testid="stPopoverBody"] div.stButton button p,
    [data-testid="stPopoverBody"] div.stDownloadButton button p {{
        color: {text_primary} !important;
        text-align: left !important;
        width: 100% !important;
    }}

    /* Ceramic Search, Selectbox, Color Swatches & Dropdown Portal */
    [data-testid="stTextInput"] [data-testid="stTextInputRootElement"] {{
        border: none !important;
        background: transparent !important;
        box-shadow: none !important;
    }}
    [data-testid="stTextInput"] [data-baseweb="input"],
    [data-testid="stTextInput"] [data-baseweb="base-input"] {{
        background: {control_bg} !important;
        border: 1px solid {border_ceramic} !important;
        border-radius: 999px !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
        overflow: hidden !important;
    }}
    [data-testid="stTextInput"] [data-baseweb="input"]:focus-within,
    [data-testid="stTextInput"] [data-baseweb="base-input"]:focus-within {{
        border-color: rgba({accent_rgb}, 0.70) !important;
        box-shadow: 0 0 0 1px rgba({accent_rgb}, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
    }}
    [data-testid="stTextInput"] input {{
        background: transparent !important;
        color: {text_primary} !important;
        border: none !important;
        box-shadow: none !important;
        font-size: 0.84rem !important;
    }}
    [data-testid="stTextInput"] input::placeholder {{
        color: {text_muted} !important;
        opacity: 1 !important;
    }}

    /* Swatch Warna Cepat di Pengaturan */
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stHorizontalBlock"] {{
        gap: 4px !important;
        align-items: center !important;
        margin-bottom: 6px !important;
        padding: 0 2px !important;
    }}
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stHorizontalBlock"] [data-testid="stColumn"] {{
        display: flex !important;
        justify-content: center !important;
        align-items: center !important;
        opacity: 1 !important;
        padding: 0 !important;
        min-width: 0 !important;
    }}
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stHorizontalBlock"] div.stButton button {{
        width: 26px !important;
        height: 26px !important;
        min-width: 26px !important;
        min-height: 26px !important;
        padding: 0 !important;
        border-radius: 50% !important;
        margin: 0 auto !important;
        justify-content: center !important;
        align-items: center !important;
        border: 2px solid rgba(255, 255, 255, 0.25) !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.40) !important;
        transition: transform 0.15s ease, border-color 0.15s ease !important;
    }}
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stHorizontalBlock"] div.stButton button:hover {{
        transform: scale(1.12);
        border-color: #FFFFFF !important;
    }}
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stHorizontalBlock"] div.stButton button p {{
        text-align: center !important;
        justify-content: center !important;
        font-size: 0.78rem !important;
        font-weight: 800 !important;
        color: #FFFFFF !important;
        line-height: 1 !important;
        overflow: visible !important;
        text-overflow: clip !important;
        margin: 0 !important;
    }}
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stHorizontalBlock"] [data-testid="stColumn"]:nth-child(1) div.stButton button {{ background: #8B5CF6 !important; }}
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stHorizontalBlock"] [data-testid="stColumn"]:nth-child(2) div.stButton button {{ background: #3B82F6 !important; }}
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stHorizontalBlock"] [data-testid="stColumn"]:nth-child(3) div.stButton button {{ background: #06B6D4 !important; }}
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stHorizontalBlock"] [data-testid="stColumn"]:nth-child(4) div.stButton button {{ background: #10B981 !important; }}
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stHorizontalBlock"] [data-testid="stColumn"]:nth-child(5) div.stButton button {{ background: #EC4899 !important; }}

    [data-testid="stSelectbox"] label,
    [data-testid="stSelectbox"] label p,
    [data-testid="stColorPicker"] label,
    [data-testid="stColorPicker"] label p {{
        color: {text_primary} !important;
        font-size: 0.83rem !important;
    }}
    [data-testid="stSelectbox"] div[data-baseweb="select"],
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover,
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within,
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div[aria-expanded="true"] {{
        background-color: {control_bg} !important;
        color: {text_primary} !important;
        border: 1px solid {border_ceramic} !important;
        border-radius: 12px !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
    }}
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div > div,
    [data-testid="stSelectbox"] div[data-baseweb="select"] span,
    [data-testid="stSelectbox"] div[data-baseweb="select"] input {{
        color: {text_primary} !important;
        background-color: transparent !important;
    }}
    [data-testid="stSelectbox"] div[data-baseweb="select"] svg,
    [data-testid="stSelectbox"] div[data-baseweb="select"] path {{
        fill: {text_primary} !important;
        color: {text_primary} !important;
    }}
    body div[data-baseweb="popover"],
    body div[data-baseweb="popover"] > div,
    body [data-testid="stSelectboxVirtualDropdown"],
    body ul[data-baseweb="menu"],
    body ul[role="listbox"],
    body [role="listbox"] {{
        background-color: {popover_bg} !important;
        border: 1px solid {popover_border} !important;
        border-radius: 14px !important;
        color: {text_primary} !important;
        box-shadow: 0 14px 36px rgba(0, 0, 0, 0.55) !important;
    }}
    body div[data-baseweb="popover"] [role="listbox"] li,
    body div[data-baseweb="popover"] [role="option"],
    body div[data-baseweb="popover"] [data-testid="stSelectboxVirtualDropdown"] li,
    body div[data-baseweb="popover"] [data-testid="stSelectboxVirtualDropdown"] [role="option"] {{
        background-color: {popover_bg} !important;
        color: {text_primary} !important;
    }}
    body div[data-baseweb="popover"] [role="listbox"] *,
    body div[data-baseweb="popover"] [role="option"] *,
    body div[data-baseweb="popover"] [data-testid="stSelectboxVirtualDropdown"] * {{
        color: {text_primary} !important;
    }}
    body div[data-baseweb="popover"] [role="option"]:hover,
    body div[data-baseweb="popover"] [role="option"]:focus,
    body div[data-baseweb="popover"] [role="option"][aria-selected="true"],
    body div[data-baseweb="popover"] [role="option"][data-highlighted="true"],
    body div[data-baseweb="popover"] [data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
    body div[data-baseweb="popover"] [data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] {{
        background-color: {popover_hover} !important;
        color: {text_primary} !important;
    }}
    [data-testid="stSidebar"] [data-testid="stExpander"] {{
        background: {ceramic_surface} !important;
        border: 1px solid {border_ceramic} !important;
        border-radius: 14px !important;
        overflow: hidden !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
    }}
    [data-testid="stSidebar"] [data-testid="stExpander"] details,
    [data-testid="stSidebar"] [data-testid="stExpander"] details[open],
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] {{
        background: transparent !important;
        color: {text_primary} !important;
    }}
    [data-testid="stSidebar"] [data-testid="stExpander"] summary,
    [data-testid="stSidebar"] [data-testid="stExpander"] details > summary,
    [data-testid="stSidebar"] [data-testid="stExpander"] details[open] > summary,
    [data-testid="stSidebar"] [data-testid="stExpander"] summary:focus,
    [data-testid="stSidebar"] [data-testid="stExpander"] summary:active,
    [data-testid="stSidebar"] [data-testid="stExpander"] summary p,
    [data-testid="stSidebar"] [data-testid="stExpander"] summary span {{
        background: transparent !important;
        color: {text_primary} !important;
    }}
    [data-testid="stSidebar"] [data-testid="stExpander"] summary:hover,
    [data-testid="stSidebar"] [data-testid="stExpander"] details[open] > summary:hover {{
        background: rgba(255, 255, 255, 0.06) !important;
        color: {text_primary} !important;
    }}
    [data-testid="stSidebar"] [data-testid="stExpander"] summary svg,
    [data-testid="stSidebar"] [data-testid="stExpander"] summary path {{
        fill: {text_primary} !important;
        color: {text_primary} !important;
    }}
    [data-testid="stTooltipIcon"] svg,
    [data-testid="stTooltipIcon"] path {{
        fill: {text_muted} !important;
        color: {text_muted} !important;
    }}
    [data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button {{
        background: {ceramic_surface} !important;
        color: {text_primary} !important;
        border: 1px solid {border_ceramic} !important;
        border-radius: 10px !important;
    }}
    [data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button:hover {{
        border-color: rgba({accent_rgb}, 0.65) !important;
        background: {ceramic_hover} !important;
    }}
    [role="tooltip"] {{
        background-color: {popover_bg} !important;
        color: {text_primary} !important;
        border: 1px solid {popover_border} !important;
    }}

    /* Sidebar Footer Profile Card */
    .sidebar-footer-card {{
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 10px 6px 4px 6px;
        margin-top: 10px;
        border-top: 1px solid rgba(255, 255, 255, 0.07);
    }}
    .footer-avatar {{
        width: 36px;
        height: 36px;
        border-radius: 50%;
        background-color: #EDE9FE;
        border: 1.5px solid rgba({accent_light_rgb}, 0.65);
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        box-shadow: 0 0 14px rgba({accent_rgb}, 0.42);
    }}
    .footer-avatar img {{
        width: 100%;
        height: 100%;
        object-fit: cover;
    }}
    .footer-name {{
        font-size: 0.84rem;
        font-weight: 600;
        color: {text_primary};
        line-height: 1.2;
    }}
    .footer-sub {{
        font-size: 0.73rem;
        color: {text_muted};
        line-height: 1.2;
    }}

    /* Static Top-Center Map Backdrop (Hanya tampil di layar welcome chatbot agar ringan) */
    .st-key-page_chat_root {{
        position: relative;
    }}
    .chat-welcome-static-map {{
        position: absolute;
        top: -20px;
        left: 50%;
        transform: translateX(-50%);
        width: min(860px, 100%);
        height: 360px;
        background-image: var(--jn-bg-img);
        background-position: center top;
        background-size: cover;
        background-repeat: no-repeat;
        opacity: 0.44;
        pointer-events: none;
        z-index: 0;
        -webkit-mask-image: radial-gradient(ellipse 72% 76% at 50% 34%, rgba(0,0,0,1) 24%, transparent 82%);
        mask-image: radial-gradient(ellipse 72% 76% at 50% 34%, rgba(0,0,0,1) 24%, transparent 82%);
    }}

    /* Hero Greeting & Main Brand Emblem (Chatbot Empty State) */
    .hero-wrapper {{
        position: relative;
        z-index: 1;
        display: flex;
        flex-direction: column;
        align-items: center;
        text-align: center;
        padding: 0.1rem 0 0.85rem 0;
    }}
    .hero-camper-frame {{
        width: 138px;
        height: 138px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba({accent_rgb}, 0.22) 0%, rgba(16, 15, 24, 0.82) 76%);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1.5px solid rgba({accent_light_rgb}, 0.52);
        display: flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 12px;
        box-shadow: 0 0 44px rgba({accent_rgb}, 0.44), inset 0 1px 0 rgba(255, 255, 255, 0.16);
        overflow: hidden;
    }}
    .hero-camper-frame img {{
        width: 108px;
        height: 108px;
        object-fit: contain;
        filter: drop-shadow(0 0 14px rgba({accent_rgb}, 0.55));
    }}
    .hero-greeting-sub {{
        font-size: 1.35rem;
        font-weight: 600;
        color: {accent_light};
        margin: 0;
        letter-spacing: -0.02em;
        line-height: 1.25;
    }}
    .hero-greeting-main {{
        font-size: 1.85rem;
        font-weight: 700;
        color: {text_primary};
        margin: 2px 0 0 0;
        letter-spacing: -0.03em;
        line-height: 1.2;
    }}

    /* Saved Prompts Header */
    .saved-prompts-label {{
        font-size: 0.86rem;
        font-weight: 600;
        color: {text_primary};
        margin: 0.35rem 0 0.45rem 0;
        display: flex;
        align-items: center;
        gap: 6px;
    }}

    /* 3-Column Dark Ceramic Cards (Secondary Buttons in Main) */
    .stMain div.stButton > button[kind="secondary"] {{
        background: {ceramic_surface} !important;
        color: {text_primary} !important;
        border: 1px solid {border_ceramic} !important;
        border-radius: 16px !important;
        padding: 15px 16px !important;
        text-align: left !important;
        justify-content: flex-start !important;
        align-items: flex-start !important;
        box-shadow: {ceramic_shadow} !important;
        backdrop-filter: blur(14px) !important;
        transition: all 0.2s ease !important;
    }}
    .stMain div.stButton > button[kind="secondary"]:hover {{
        background: {ceramic_hover} !important;
        border-color: rgba({accent_rgb}, 0.65) !important;
        box-shadow: 0 8px 26px rgba({accent_rgb}, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.14) !important;
        transform: translateY(-2px);
    }}
    .stMain div.stButton > button[kind="secondary"] [data-testid="stMarkdownContainer"] {{
        display: flex !important;
        flex-direction: column !important;
        align-items: flex-start !important;
        gap: 5px !important;
        width: 100% !important;
        white-space: normal !important;
        overflow: visible !important;
    }}
    .stMain div.stButton > button[kind="secondary"] p {{
        color: {text_muted} !important;
        font-size: 0.79rem !important;
        line-height: 1.4 !important;
        text-align: left !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
        margin: 0 !important;
    }}
    .stMain div.stButton > button[kind="secondary"] p:first-child,
    .stMain div.stButton > button[kind="secondary"] p:first-child strong {{
        color: {text_primary} !important;
        font-size: 0.87rem !important;
        font-weight: 600 !important;
    }}

    /* Chat Messages (Ceramic User Bubble Kanan + Avatar Liburan & Assistant Editorial) */
    .user-msg-row {{
        max-width: 760px;
        margin: 14px auto 12px auto;
        display: flex;
        justify-content: flex-end;
        align-items: flex-end;
        gap: 10px;
        transition: max-width 0.25s ease;
    }}
    .user-msg-bubble {{
        max-width: 74%;
        width: fit-content;
        background: {ceramic_surface};
        color: {text_primary};
        border: 1px solid rgba({accent_rgb}, 0.35);
        border-radius: 18px;
        padding: 11px 17px;
        font-size: 0.94rem;
        line-height: 1.55;
        word-break: break-word;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12), 0 6px 20px rgba(0, 0, 0, 0.35);
    }}
    .user-msg-avatar {{
        width: 38px;
        height: 38px;
        border-radius: 50%;
        overflow: hidden;
        flex-shrink: 0;
        background-color: #EDE9FE;
        border: 1.5px solid rgba({accent_light_rgb}, 0.65);
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 0 14px rgba({accent_rgb}, 0.38);
    }}
    .user-msg-avatar img {{
        width: 100%;
        height: 100%;
        object-fit: cover;
    }}
    .stChatMessage {{
        max-width: 760px !important;
        margin: 0 auto 18px auto !important;
        background-color: transparent !important;
        border: none !important;
        border-radius: 0 !important;
        padding: 4px 2px !important;
        box-shadow: none !important;
        gap: 0 !important;
        transition: max-width 0.25s ease;
    }}
    .stChatMessage > div:first-child:not([data-testid="stChatMessageContent"]) {{
        display: none !important;
    }}
    .stChatMessage [data-testid="stChatMessageContent"] {{
        padding-left: 0 !important;
    }}
    .stChatMessage p, .stChatMessage li {{
        color: {text_primary} !important;
        font-size: 0.95rem !important;
        line-height: 1.66 !important;
    }}
    .stChatMessage p {{
        margin-bottom: 0.7rem !important;
    }}
    .stChatMessage ol, .stChatMessage ul {{
        margin-bottom: 0.75rem !important;
        padding-left: 1.35rem !important;
    }}
    .stChatMessage li {{
        margin-bottom: 0.3rem !important;
    }}
    .stChatMessage span, .stChatMessage strong {{
        color: {text_primary} !important;
    }}
    .stChatMessage code {{
        background-color: rgba({accent_rgb}, 0.16) !important;
        color: {accent_soft} !important;
        border: 1px solid rgba({accent_rgb}, 0.32) !important;
        border-radius: 6px !important;
        padding: 1px 6px !important;
        font-size: 0.86em !important;
    }}
    .stChatMessage pre code {{
        border: none !important;
        padding: 0 !important;
        background: transparent !important;
    }}

    /* Ceramic Chatbar */
    [data-testid="stChatInput"] {{
        max-width: 760px;
        margin: 0 auto !important;
        background: {ceramic_surface} !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 20px !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.14), inset 0 -1px 0 rgba(0, 0, 0, 0.45), 0 14px 36px rgba(0, 0, 0, 0.55) !important;
        backdrop-filter: blur(18px) saturate(140%) !important;
        transition: max-width 0.25s ease, border-color 0.2s ease, box-shadow 0.2s ease !important;
    }}
    [data-testid="stChatInput"]:focus-within {{
        border-color: rgba({accent_rgb}, 0.75) !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.16), 0 0 24px rgba({accent_rgb}, 0.28), 0 14px 36px rgba(0, 0, 0, 0.55) !important;
    }}
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] [data-baseweb="textarea"],
    [data-testid="stChatInput"] [data-baseweb="base-input"] {{
        background-color: transparent !important;
        color: {text_primary} !important;
        border-color: transparent !important;
    }}
    [data-testid="stChatInput"] textarea {{
        background-color: transparent !important;
        color: {text_primary} !important;
        caret-color: {accent_light} !important;
    }}
    [data-testid="stChatInput"] textarea::placeholder {{
        color: {text_muted} !important;
        opacity: 1 !important;
    }}
    [data-testid="stChatInput"] button {{
        background: linear-gradient(135deg, {accent_light} 0%, {accent_hex} 65%, {accent_dark} 100%) !important;
        color: #FFFFFF !important;
        border-radius: 50% !important;
        box-shadow: 0 0 14px rgba({accent_rgb}, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.35) !important;
    }}

    .footer-disclaimer {{
        text-align: center;
        font-size: 0.76rem;
        color: {text_muted};
        margin-top: 1.1rem;
    }}

    /* Inline Small Chat Loader (Di bawah pertanyaan user) */
    .camper-loader-wrap {{
        max-width: 760px;
        margin: 6px auto 18px auto;
        display: flex;
        align-items: center;
        gap: 14px;
        padding: 8px 4px;
        transition: max-width 0.25s ease;
    }}
    .camper-loader-svg {{
        flex-shrink: 0;
        display: flex;
        align-items: center;
        justify-content: center;
        filter: drop-shadow(0 4px 14px rgba({accent_rgb}, 0.32));
    }}
    .camper-loader-text {{
        font-size: 0.92rem;
        font-weight: 500;
        color: {text_muted};
        display: flex;
        align-items: baseline;
        gap: 2px;
    }}

    /* Full-Screen Centered Blurred Loader */
    .fullscreen-blur-loader {{
        position: fixed;
        inset: 0;
        z-index: 9999999;
        background: rgba(8, 7, 11, 0.62);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 18px;
        animation: loaderFadeIn 0.18s ease-out;
    }}
    @keyframes loaderFadeIn {{
        from {{ opacity: 0; }}
        to {{ opacity: 1; }}
    }}
    .fullscreen-loader-orb {{
        width: 196px;
        height: 196px;
        border-radius: 50%;
        background: {ceramic_surface};
        border: 1px solid rgba({accent_rgb}, 0.45);
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 0 56px rgba({accent_rgb}, 0.40), inset 0 1px 0 rgba(255, 255, 255, 0.12);
    }}
    .fullscreen-loader-text {{
        font-size: 1.05rem;
        font-weight: 600;
        color: {text_primary};
        display: flex;
        align-items: baseline;
        gap: 3px;
        letter-spacing: -0.01em;
    }}
    .camper-loader-dots span {{
        display: inline-block;
        animation: camperDotPulse 1.4s infinite ease-in-out;
        font-weight: 700;
        color: {accent_light};
    }}
    .camper-loader-dots span:nth-child(2) {{ animation-delay: 0.2s; }}
    .camper-loader-dots span:nth-child(3) {{ animation-delay: 0.4s; }}
    @keyframes camperDotPulse {{
        0%, 80%, 100% {{ opacity: 0.25; transform: translateY(0); }}
        40% {{ opacity: 1; transform: translateY(-2px); }}
    }}
    [data-testid="stSpinner"] svg,
    [data-testid="stSpinner"] i {{
        display: none !important;
    }}
    [data-testid="stSpinner"] > div:first-child::before {{
        content: "";
        width: 34px;
        height: 34px;
        display: inline-block;
        vertical-align: middle;
        margin-right: 8px;
        background-image: url("{camper_loader_data_uri}");
        background-size: contain;
        background-repeat: no-repeat;
        background-position: center;
    }}
    {sidebar_landing_css}
    </style>
    """, unsafe_allow_html=True)


def _render_3d_map_explorer(active_accent: str, emblem_b64: str, t: dict, key_suffix: str):
    """Merender jendela Peta 3D Interaktif Nusantara beserta panel rute & tombol berangkat."""
    with st.container(key=f"lp_mockup_box_{key_suffix}"):
        mini_logo = (
            f'<img src="data:image/png;base64,{emblem_b64}" class="mock-logo-img" alt="Logo" />'
            if emblem_b64 else "🧭"
        )
        st.markdown(f"""
        <div class="mockup-topbar">
            <div style="display:flex; align-items:center; gap:12px;">
                <div class="mockup-dots"><span></span><span></span><span></span></div>
                <div class="mockup-brand-mini">{mini_logo}<span>Jelajah<b>Nusantara</b></span></div>
            </div>
            <div class="mockup-pill-right">🗺️ Interactive 3D Route Explorer</div>
        </div>
        """, unsafe_allow_html=True)

        col_map, col_panel = st.columns([0.67, 0.33], gap="medium", vertical_alignment="center")
        with col_panel:
            origin_names = list(ORIGIN_HUBS.keys())
            dest_names = list(DESTINATION_SPOTS.keys())

            o_idx = origin_names.index(st.session_state["map_origin"]) if st.session_state["map_origin"] in origin_names else 0
            d_idx = dest_names.index(st.session_state["map_dest"]) if st.session_state["map_dest"] in dest_names else 0

            chosen_origin = st.selectbox(
                t["lp_map_origin"],
                options=origin_names,
                index=o_idx,
                key=f"lp_map_origin_sel_{key_suffix}"
            )
            chosen_dest = st.selectbox(
                t["lp_map_dest"],
                options=dest_names,
                index=d_idx,
                key=f"lp_map_dest_sel_{key_suffix}",
                help=t["lp_map_dest_help"]
            )

            if chosen_origin != st.session_state["map_origin"] or chosen_dest != st.session_state["map_dest"]:
                st.session_state["map_origin"] = chosen_origin
                st.session_state["map_dest"] = chosen_dest
                st.rerun()

            o_coord = ORIGIN_HUBS[chosen_origin]
            d_info = DESTINATION_SPOTS[chosen_dest]
            dist_km = haversine_km(o_coord["lat"], o_coord["lon"], d_info["lat"], d_info["lon"])

            st.markdown(f"""
            <div class="map-info-panel">
                <div class="map-info-row"><span>{t["lp_map_dist"]}</span><b>~{dist_km:,} km</b></div>
                <div class="map-info-row"><span>{t["lp_map_dur"]}</span><b>{d_info['dur']}</b></div>
                <div class="map-info-row"><span>{t["lp_map_mode"]}</span><b>{d_info['mode']}</b></div>
                <div class="map-info-row" style="margin-bottom:0;"><span>{t["lp_map_tag"]}</span><b>{d_info['tag']}</b></div>
            </div>
            """, unsafe_allow_html=True)

            depart_prompt = t["lp_map_prompt_fmt"].format(
                origin=chosen_origin,
                dest=chosen_dest,
                dur=d_info["dur"]
            )
            st.button(
                t["lp_map_depart"],
                key=f"lp_map_depart_btn_{key_suffix}",
                type="primary",
                use_container_width=True,
                on_click=_cb_enter_chat,
                args=(depart_prompt,)
            )

        with col_map:
            map_html = build_3d_indonesia_map_html(chosen_origin, chosen_dest, active_accent)
            components.html(map_html, height=345, scrolling=False)


def render_landing_page(active_accent: str):
    """Merender Landing Page JelajahNusantara + Peta 3D Interaktif + Fitur + Tentang."""
    ui_lang = st.session_state.get("ui_language", "id")
    t = UI_TEXTS.get(ui_lang, UI_TEXTS["id"])
    emblem_b64 = get_image_base64(str(EMBLEM_IMG_PATH))
    emblem_img_html = (
        f'<img src="data:image/png;base64,{emblem_b64}" class="lp-brand-logo" alt="Logo JelajahNusantara" />'
        if emblem_b64 else '<span style="font-size:1.5rem;">🧭</span>'
    )

    # Top Navbar (Tanpa Kotak Luar, Pill Navbar Transparan 50% Blur)
    nav_brand, nav_links, nav_cta = st.columns([0.28, 0.50, 0.22], vertical_alignment="center")
    with nav_brand:
        st.markdown(f"""
        <div class="lp-brand">
            {emblem_img_html}
            <div class="lp-brand-name">Jelajah<span class="lp-brand-grad">Nusantara</span></div>
        </div>
        """, unsafe_allow_html=True)

    with nav_links:
        with st.container(key="lp_nav_pill_box"):
            cur_tab = st.session_state.get("landing_tab", "beranda")
            t1, t2, t3, t4 = st.columns(4, gap="small")
            tabs_meta = [
                (t1, t["nav_beranda"], "beranda"),
                (t2, t["nav_destinasi"], "destinasi"),
                (t3, t["nav_fitur"], "fitur"),
                (t4, t["nav_tentang"], "tentang"),
            ]
            for col, label, tab_key in tabs_meta:
                btn_kind = "tertiary" if cur_tab == tab_key else "secondary"
                col.button(
                    label,
                    key=f"lp_nav_{tab_key}",
                    type=btn_kind,
                    use_container_width=True,
                    on_click=_cb_set_tab,
                    args=(tab_key,)
                )

    with nav_cta:
        st.button(
            t["nav_cta"],
            key="lp_nav_ai_btn",
            type="primary",
            use_container_width=True,
            on_click=_cb_enter_chat
        )

    cur_tab = st.session_state.get("landing_tab", "beranda")
    with st.container(key=f"lp_tab_body_{cur_tab}"):
        # ---- TAB: BERANDA ----
        if cur_tab == "beranda":
            st.markdown(f"""
            <div style="text-align:center;">
                <div class="lp-tag-pill">{t["lp_tag"]}</div>
            </div>
            <div class="lp-hero-box">
                <h1 class="lp-hero-title">
                    {t["lp_hero_top"]}<br/>
                    <span class="lp-hero-grad">{t["lp_hero_grad"]}</span>
                </h1>
                <p class="lp-hero-sub">
                    {t["lp_hero_sub"]}
                </p>
            </div>
            """, unsafe_allow_html=True)

            _, cta_col1, cta_col2, _ = st.columns([0.28, 0.22, 0.22, 0.28], gap="small")
            with cta_col1:
                st.button(
                    t["lp_cta_start"],
                    key="lp_hero_start",
                    type="primary",
                    use_container_width=True,
                    on_click=_cb_enter_chat
                )
            with cta_col2:
                st.button(
                    t["lp_cta_plan"],
                    key="lp_hero_plan",
                    type="secondary",
                    use_container_width=True,
                    on_click=_cb_set_tab,
                    args=("destinasi",)
                )

            # ---- PETA 3D INTERAKTIF INDONESIA DI BERANDA ----
            _render_3d_map_explorer(active_accent, emblem_b64, t, "beranda")

        # ---- SECTION: FITUR ----
        if cur_tab in ("beranda", "fitur"):
            st.markdown(f"""
            <div class="lp-section-head">
                <h2>{t["feat_title"]}</h2>
                <p>{t["feat_sub"]}</p>
            </div>
            """, unsafe_allow_html=True)

            fc1, fc2, fc3 = st.columns(3, gap="medium")
            features_data = list(zip([fc1, fc2, fc3], t["features"]))
            for col, (icon_kind, f_title, f_desc) in features_data:
                col.markdown(f"""
                <div class="feat-card">
                    {_get_feature_icon_svg(icon_kind)}
                    <div class="feat-title">{f_title}</div>
                    <p class="feat-desc">{f_desc}</p>
                </div>
                """, unsafe_allow_html=True)

        # ---- TAB: DESTINASI ----
        if cur_tab == "destinasi":
            st.markdown(f"""
            <div class="lp-section-head">
                <h2>{t["dest_title"]}</h2>
                <p>{t["dest_sub"]}</p>
            </div>
            """, unsafe_allow_html=True)

            _render_3d_map_explorer(active_accent, emblem_b64, t, "destinasi")

            dc1, dc2, dc3 = st.columns(3, gap="medium")
            dest_cards = list(zip([dc1, dc2, dc3], t["dest_cards"]))
            for idx_d, (col, (label, prompt_val)) in enumerate(dest_cards):
                col.button(
                    label,
                    key=f"lp_dest_{idx_d}",
                    type="secondary",
                    use_container_width=True,
                    on_click=_cb_enter_chat,
                    args=(prompt_val,)
                )

        # ---- SECTION: TENTANG ----
        if cur_tab in ("beranda", "tentang"):
            about_heading = (
                'About Jelajah<span class="lp-brand-grad">Nusantara</span>'
                if ui_lang == "en"
                else 'Tentang Jelajah<span class="lp-brand-grad">Nusantara</span>'
            )
            about_bullets = "".join(f"<li>{item}</li>" for item in t["about_items"])
            st.markdown(f"""
            <div class="lp-section-head" style="margin-top: 2.6rem;">
                <h2>{about_heading}</h2>
                <p>{t["about_sub"]}</p>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
            <div class="about-card">
                <div style="display:flex; align-items:center; gap:14px; margin-bottom:14px; flex-wrap:wrap;">
                    {emblem_img_html}
                    <div>
                        <div class="about-title" style="margin:0;">Jelajah<span class="lp-brand-grad">Nusantara</span> AI Travel Concierge</div>
                        <div style="font-size:0.84rem; color:#A4A0B3;">Powered by Google Gemini &amp; LangChain • Indonesia Tourism Assistant</div>
                    </div>
                </div>
                <p class="about-text">
                    {t["about_p"]}
                </p>
                <ul class="about-list">
                    {about_bullets}
                </ul>
            </div>
            """, unsafe_allow_html=True)

            faq_cards_html = "".join(
                f'<details class="faq-item"><summary class="faq-q">{q}</summary><div class="faq-a">{a}</div></details>'
                for q, a in t["faq_items"]
            )
            st.markdown(f"""
            <div class="faq-section-wrap" id="lp-faq-section">
                <div class="faq-header-row">
                    <div>
                        <h3 class="faq-heading">{t["faq_title"]}</h3>
                        <p class="faq-sub">{t["faq_sub"]}</p>
                    </div>
                </div>
                {faq_cards_html}
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
            _, ab_btn_col, _ = st.columns([0.34, 0.32, 0.34])
            with ab_btn_col:
                st.button(
                    t["about_btn"],
                    key="lp_about_enter",
                    type="primary",
                    use_container_width=True,
                    on_click=_cb_enter_chat
                )

        st.markdown(
            f'<div class="footer-disclaimer" style="margin-top: 2.5rem;">{t["lp_footer"]}</div>',
            unsafe_allow_html=True
        )


def render_user_bubble(text: str):
    """Menampilkan pesan user sebagai bubble rata kanan dengan avatar liburan."""
    safe_html = html.escape(text).replace("\n", "<br>")
    avatar_b64 = get_image_base64(str(USER_AVATAR_PATH))
    if avatar_b64:
        avatar_html = f'<div class="user-msg-avatar"><img src="data:image/png;base64,{avatar_b64}" alt="Traveler" /></div>'
    else:
        avatar_html = '<div class="user-msg-avatar"><span style="font-size: 1.15rem;">🧳</span></div>'
    st.markdown(
        f'<div class="user-msg-row"><div class="user-msg-bubble">{safe_html}</div>{avatar_html}</div>',
        unsafe_allow_html=True
    )


def inject_interactive_background(accent_hex: str):
    """Memasang layer background peta Indonesia batik animasi + efek menyala mengikuti kursor pada parent DOM."""
    r, g, b = _hex_to_rgb(accent_hex)
    accent_rgb_js = f"{r}, {g}, {b}"
    components.html(f"""
    <script>
    (function() {{
        const doc = window.parent.document;
        const win = window.parent;
        if (!doc || !doc.body) return;

        let stage = doc.getElementById("jn-bg-stage");
        if (!stage) {{
            stage = doc.createElement("div");
            stage.id = "jn-bg-stage";
            stage.innerHTML = `
                <div class="jn-bg-map-base"></div>
                <div class="jn-bg-nebula"></div>
                <div class="jn-bg-map-glow"></div>
                <div class="jn-bg-cursor-aura"></div>
                <canvas id="jn-bg-sparks"></canvas>
                <div class="jn-bg-vignette"></div>
            `;
            doc.body.insertBefore(stage, doc.body.firstChild);
        }}
        stage.dataset.accentRgb = "{accent_rgb_js}";

        if (win.__jnBgControllerBound) return;
        win.__jnBgControllerBound = true;

        let targetX = win.innerWidth * 0.5;
        let targetY = win.innerHeight * 0.45;
        let curX = targetX;
        let curY = targetY;
        let lastMoveTime = 0;
        let curOpacity = 0.42;
        let targetOpacity = 0.42;

        const onPointerMove = (clientX, clientY) => {{
            targetX = clientX;
            targetY = clientY;
            targetOpacity = 1.0;
            lastMoveTime = performance.now();
        }};

        doc.addEventListener("mousemove", (e) => {{
            onPointerMove(e.clientX, e.clientY);
        }}, {{ passive: true }});

        doc.addEventListener("touchmove", (e) => {{
            if (e.touches && e.touches[0]) {{
                onPointerMove(e.touches[0].clientX, e.touches[0].clientY);
            }}
        }}, {{ passive: true }});

        doc.addEventListener("mouseleave", () => {{
            targetOpacity = 0.36;
        }}, {{ passive: true }});

        const canvas = doc.getElementById("jn-bg-sparks");
        const ctx = canvas ? canvas.getContext("2d") : null;
        const sparks = Array.from({{ length: 48 }}, (_, i) => ({{
            x: Math.random(),
            y: Math.random(),
            vx: (Math.random() - 0.5) * 0.00022,
            vy: -0.00008 - Math.random() * 0.00020,
            size: 1.0 + Math.random() * 1.8,
            phase: Math.random() * Math.PI * 2,
            cyan: i % 4 === 0
        }}));

        const syncCanvasSize = () => {{
            if (!canvas) return;
            const dpr = win.devicePixelRatio || 1;
            const w = win.innerWidth;
            const h = win.innerHeight;
            if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {{
                canvas.width = Math.floor(w * dpr);
                canvas.height = Math.floor(h * dpr);
                if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
            }}
        }};
        win.addEventListener("resize", syncCanvasSize);
        syncCanvasSize();

        const loop = (now) => {{
            const activeStage = doc.getElementById("jn-bg-stage");
            if (activeStage && win.getComputedStyle(activeStage).display !== "none") {{
                // Bila belum digerakkan atau idle > 4.5s, jalankan sapuan cahaya halus di latar
                if (!lastMoveTime || now - lastMoveTime > 4500) {{
                    targetX = win.innerWidth * (0.5 + Math.cos(now * 0.00045) * 0.28);
                    targetY = win.innerHeight * (0.48 + Math.sin(now * 0.00062) * 0.20);
                    targetOpacity = 0.48;
                }}

                curX += (targetX - curX) * 0.14;
                curY += (targetY - curY) * 0.14;
                curOpacity += (targetOpacity - curOpacity) * 0.10;

                activeStage.style.setProperty("--jn-mx", curX.toFixed(1) + "px");
                activeStage.style.setProperty("--jn-my", curY.toFixed(1) + "px");
                activeStage.style.setProperty("--jn-cursor-opacity", curOpacity.toFixed(3));

                if (ctx && canvas) {{
                    const w = win.innerWidth;
                    const h = win.innerHeight;
                    ctx.clearRect(0, 0, w, h);
                    const rgb = activeStage.dataset.accentRgb || "139, 92, 246";
                    const hoverRadius = 210;

                    for (const sp of sparks) {{
                        sp.x += sp.vx;
                        sp.y += sp.vy;
                        if (sp.y < -0.02) sp.y = 1.02;
                        if (sp.x < -0.02) sp.x = 1.02;
                        if (sp.x > 1.02) sp.x = -0.02;

                        const px = sp.x * w;
                        const py = sp.y * h;
                        const dx = curX - px;
                        const dy = curY - py;
                        const dist = Math.hypot(dx, dy);
                        const boost = dist < hoverRadius ? Math.pow(1 - dist / hoverRadius, 1.5) : 0;
                        const twinkle = 0.45 + 0.55 * Math.sin(now * 0.0022 + sp.phase);
                        const alpha = Math.min(0.98, (0.22 + twinkle * 0.25) + boost * 0.72);
                        const rad = sp.size * (0.85 + twinkle * 0.35 + boost * 1.65);

                        if (boost > 0.16) {{
                            ctx.beginPath();
                            ctx.moveTo(px, py);
                            ctx.lineTo(curX, curY);
                            ctx.strokeStyle = sp.cyan
                                ? `rgba(103, 232, 249, ${{(boost * 0.22).toFixed(3)}})`
                                : `rgba(${{rgb}}, ${{(boost * 0.26).toFixed(3)}})`;
                            ctx.lineWidth = 0.8 + boost * 0.9;
                            ctx.stroke();
                        }}

                        ctx.beginPath();
                        ctx.arc(px, py, rad * 2.2, 0, Math.PI * 2);
                        ctx.fillStyle = sp.cyan
                            ? `rgba(34, 211, 238, ${{(alpha * 0.18).toFixed(3)}})`
                            : `rgba(${{rgb}}, ${{(alpha * 0.22).toFixed(3)}})`;
                        ctx.fill();

                        ctx.beginPath();
                        ctx.arc(px, py, rad, 0, Math.PI * 2);
                        ctx.fillStyle = sp.cyan
                            ? `rgba(165, 243, 252, ${{alpha.toFixed(3)}})`
                            : `rgba(245, 243, 255, ${{alpha.toFixed(3)}})`;
                        ctx.fill();
                    }}
                }}
            }}
            win.requestAnimationFrame(loop);
        }};
        win.requestAnimationFrame(loop);
    }})();
    </script>
    """, height=0)


# ----------------- ROUTING HALAMAN -----------------
active_accent = st.session_state["accent_color"]
ui_lang = st.session_state.get("ui_language", "id")
t = UI_TEXTS.get(ui_lang, UI_TEXTS["id"])
is_landing_page = (st.session_state["active_page"] == "landing")

# Terapkan CSS tema SEBELUM rendering agar frame pertama langsung bersih tanpa flash
apply_custom_styles(active_accent, is_landing=is_landing_page)
if is_landing_page:
    inject_interactive_background(active_accent)

if not is_landing_page:
    # ----------------- SIDEBAR (Hanya tampil di mode Chatbot) -----------------
    with st.sidebar:
        # Klik Logo / Tulisan JelajahNusantara untuk kembali ke Beranda
        st.button(
            "JelajahNusantara",
            key="sidebar_brand_home_btn",
            help=t["brand_home_help"],
            use_container_width=True,
            on_click=_cb_request_exit
        )

        st.button(
            t["new_chat"],
            key="sidebar_new_chat_btn",
            use_container_width=True,
            type="primary",
            on_click=_cb_new_chat,
            args=(ui_lang,)
        )

        search_query = st.text_input(
            "Cari",
            placeholder=t["search_placeholder"],
            label_visibility="collapsed",
            key="history_search"
        ).strip().lower()

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        sessions_dict = st.session_state["sessions"]
        sorted_sids = sorted(
            sessions_dict.keys(),
            key=lambda k: sessions_dict[k].get("created_timestamp", 0),
            reverse=True
        )

        today_str = datetime.now().strftime("%d %b %Y")
        pinned_sids = []
        today_sids = []
        earlier_sids = []

        for sid in sorted_sids:
            s_data = sessions_dict[sid]
            title = s_data.get("title", "Percakapan")
            if search_query and search_query not in title.lower():
                continue
            if s_data.get("pinned"):
                pinned_sids.append(sid)
            elif s_data.get("created_at", "").startswith(today_str):
                today_sids.append(sid)
            else:
                earlier_sids.append(sid)

        def render_history_group(label: str, sids: list):
            if not sids:
                return
            st.markdown(f'<div class="history-group-label">{label}</div>', unsafe_allow_html=True)
            for sid in sids:
                s_data = sessions_dict[sid]
                is_cur = (sid == st.session_state["current_session_id"])
                is_pinned = bool(s_data.get("pinned", False))
                title = s_data.get("title", "Percakapan")
                display_title = title[:23] + "..." if len(title) > 25 else title

                col_t, col_d = st.columns([0.80, 0.20], gap="small", vertical_alignment="center")
                btn_type = "tertiary" if is_cur else "secondary"

                col_t.button(
                    display_title,
                    key=f"sel_{sid}",
                    use_container_width=True,
                    type=btn_type,
                    on_click=_cb_select_session,
                    args=(sid,)
                )

                with col_d:
                    with st.popover("⋮", key=f"pop_{sid}", width="content", help=t["pop_help"]):
                        st.button(
                            t["pop_export_pdf"],
                            key=f"exp_{sid}",
                            use_container_width=True,
                            on_click=_cb_request_export,
                            args=(sid,)
                        )
                        pin_label = t["pop_unpin"] if is_pinned else t["pop_pin"]
                        st.button(
                            pin_label,
                            key=f"pin_{sid}",
                            use_container_width=True,
                            on_click=_cb_toggle_pin,
                            args=(sid,)
                        )

                        st.button(
                            t["pop_rename"],
                            key=f"ren_{sid}",
                            use_container_width=True,
                            on_click=_cb_start_rename,
                            args=(sid,)
                        )

                        st.button(
                            t["pop_delete"],
                            key=f"del_{sid}",
                            use_container_width=True,
                            on_click=_cb_request_delete,
                            args=(sid,)
                        )

                if st.session_state.get("renaming_sid") == sid:
                    with st.form(key=f"rename_form_{sid}", border=False):
                        new_title_val = st.text_input(
                            t["rename_new"],
                            value=title,
                            label_visibility="collapsed",
                            key=f"rename_input_{sid}"
                        )
                        r_ok, r_cancel = st.columns(2)
                        if r_ok.form_submit_button(t["rename_save"], use_container_width=True):
                            cleaned_name = new_title_val.strip()
                            if cleaned_name:
                                s_data["title"] = cleaned_name
                                save_sessions(st.session_state["sessions"])
                            st.session_state.pop("renaming_sid", None)
                            st.rerun()
                        if r_cancel.form_submit_button(t["rename_cancel"], use_container_width=True):
                            st.session_state.pop("renaming_sid", None)
                            st.rerun()

        render_history_group(t["group_pinned"], pinned_sids)
        render_history_group(t["group_today"], today_sids)
        render_history_group(t["group_earlier"], earlier_sids)

        if search_query and not pinned_sids and not today_sids and not earlier_sids:
            st.caption(t["no_search_match"])

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        with st.expander(t["settings_expander"], expanded=False):
            picked_color = st.color_picker(
                t["accent_label"],
                value=st.session_state["accent_color"],
                help=t["accent_help"]
            )
            if picked_color.upper() != st.session_state["accent_color"].upper():
                st.session_state["accent_color"] = picked_color
                st.rerun()

            st.caption(t["quick_pick"])
            preset_cols = st.columns(5, gap="small")
            preset_hexes = ["#8B5CF6", "#3B82F6", "#06B6D4", "#10B981", "#EC4899"]
            presets = list(zip(preset_hexes, t["preset_names"]))
            for pcol, (p_hex, p_name) in zip(preset_cols, presets):
                is_active_swatch = (st.session_state["accent_color"].upper() == p_hex)
                swatch_label = "✓" if is_active_swatch else " "
                pcol.button(
                    swatch_label,
                    key=f"preset_{p_hex}",
                    help=p_name,
                    on_click=_cb_set_accent,
                    args=(p_hex,)
                )

            lang_options = ["id", "en"]
            lang_labels = {"id": "🇮🇩 Bahasa Indonesia", "en": "🇺🇸 English"}
            cur_lang_idx = lang_options.index(ui_lang) if ui_lang in lang_options else 0
            selected_lang = st.selectbox(
                t["lang_label"],
                options=lang_options,
                index=cur_lang_idx,
                format_func=lambda code: lang_labels.get(code, code),
                key="ui_language_selector",
                help=t["lang_help"]
            )
            if selected_lang != ui_lang:
                st.session_state["ui_language"] = selected_lang
                st.rerun()

            cur_idx = MODEL_OPTIONS.index(st.session_state["selected_model"]) if st.session_state["selected_model"] in MODEL_OPTIONS else 0
            selected_model = st.selectbox(
                t["model_label"],
                options=MODEL_OPTIONS,
                index=cur_idx,
                help=t["model_help"]
            )
            if selected_model != st.session_state["selected_model"]:
                st.session_state["selected_model"] = selected_model
                st.rerun()

        footer_avatar_b64 = get_image_base64(str(USER_AVATAR_PATH))
        if footer_avatar_b64:
            footer_avatar_html = f'<div class="footer-avatar"><img src="data:image/png;base64,{footer_avatar_b64}" alt="Traveler" /></div>'
        else:
            footer_avatar_html = '<div class="footer-avatar">🧳</div>'

        st.markdown(f"""
        <div class="sidebar-footer-card">
            {footer_avatar_html}
            <div>
                <div class="footer-name">JelajahNusantara</div>
                <div class="footer-sub">{t["footer_sub"]}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# Tampilkan Landing Page dalam slot st.empty() agar langsung bersih saat pindah ke chatbot
landing_slot = st.empty()
if is_landing_page:
    with landing_slot.container():
        render_landing_page(active_accent)
    st.stop()
else:
    landing_slot.empty()

# ----------------- MODE CHATBOT -----------------
if st.session_state.pop("open_exit_dialog", False) or st.session_state.pop("confirm_exit_chat", False):
    show_exit_confirm_dialog()
elif st.session_state.get("delete_dialog_sid"):
    show_delete_confirm_dialog(st.session_state["delete_dialog_sid"])
elif st.session_state.get("export_dialog_sid"):
    show_export_pdf_dialog(st.session_state["export_dialog_sid"])

current_session_id = st.session_state["current_session_id"]
current_session = st.session_state["sessions"][current_session_id]

if current_session.get("messages") and current_session["messages"][0].get("role") == "system":
    current_session["messages"][0]["content"] = get_tourism_system_prompt(ui_lang)

effective_api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()

if not effective_api_key:
    st.warning(t["api_missing"])
    st.stop()

with st.container(key="page_chat_root"):
    visible_messages = [m for m in current_session["messages"] if m.get("role") in ("user", "assistant")]

    if not visible_messages:
        hero_emblem_b64 = get_image_base64(str(EMBLEM_IMG_PATH))
        if hero_emblem_b64:
            hero_logo_html = f'<div class="hero-camper-frame"><img src="data:image/png;base64,{hero_emblem_b64}" alt="Logo JelajahNusantara" /></div>'
        else:
            hero_logo_html = '<div class="hero-camper-frame"><span style="font-size: 3.4rem;">🧭</span></div>'

        st.markdown(f"""
        <div class="chat-welcome-static-map"></div>
        <div class="hero-wrapper">
            {hero_logo_html}
            <p class="hero-greeting-sub">{t["hero_sub"]}</p>
            <h1 class="hero-greeting-main">{t["hero_main"]}</h1>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f'<div class="saved-prompts-label">{t["saved_prompts"]}</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        cards = list(zip([c1, c2, c3], t["cards"]))
        for idx_c, (col, (label, prompt_val)) in enumerate(cards):
            col.button(
                label,
                key=f"card_{idx_c}",
                use_container_width=True,
                type="secondary",
                on_click=_cb_trigger_prompt,
                args=(prompt_val,)
            )

        st.markdown(
            f'<div class="footer-disclaimer">{t["footer_disclaimer"]}</div>',
            unsafe_allow_html=True
        )

    for chat_msg in visible_messages:
        role = chat_msg.get("role")
        content = extract_text(chat_msg)
        if role == "user":
            render_user_bubble(content)
        else:
            with st.chat_message(name="assistant"):
                st.markdown(content)

    # Slot loading tepat di bawah chat/pertanyaan user
    pending_chat_box = st.empty()

user_prompt = st.chat_input(t["chat_input"])

if "pending_prompt" in st.session_state and st.session_state["pending_prompt"]:
    user_prompt = st.session_state.pop("pending_prompt")

if user_prompt:
    if current_session.get("title", "").startswith("Topik Wisata") or current_session.get("title", "").startswith("Trip Topic") or current_session.get("title") in ("Rencana Wisata", "Travel Plan"):
        clean_title = user_prompt.replace("🌅", "").replace("🏝️", "").replace("🏯", "").replace("🍜", "").strip()
        new_title = clean_title[:24] + ("..." if len(clean_title) > 24 else "")
        current_session["title"] = new_title

    current_session["messages"].append({"role": "user", "content": user_prompt})
    save_sessions(st.session_state["sessions"])

    with pending_chat_box.container():
        render_user_bubble(user_prompt)
        chat_loader_slot = st.empty()
        chat_loader_slot.markdown(
            build_camper_loader_html(
                t["chat_loader"],
                active_accent
            ),
            unsafe_allow_html=True
        )
        try:
            lc_messages = [dict_to_langchain(m) for m in current_session["messages"]]
            response_text, used_model = invoke_gemini_with_fallback(
                st.session_state["selected_model"],
                effective_api_key,
                lc_messages
            )
            if used_model != st.session_state["selected_model"]:
                response_text = (
                    f"{response_text}\n\n"
                    + t["fallback_note_fmt"].format(model=used_model)
                )

            chat_loader_slot.empty()
            with st.chat_message(name="assistant"):
                st.markdown(response_text)

            current_session["messages"].append({"role": "assistant", "content": response_text})
            save_sessions(st.session_state["sessions"])
            st.rerun()
        except Exception as e:
            chat_loader_slot.empty()
            err_msg = str(e)
            if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                st.error(t["err_quota"])
            else:
                st.error(f"{t['err_generic']} {e}")
