# 🧭 JelajahNusantara — AI Travel Concierge Indonesia

**JelajahNusantara** adalah aplikasi chatbot berbasis web yang dibangun menggunakan **Streamlit**, **LangChain**, dan **Google Gemini 3.5 Flash** (`langchain-google-genai`). Aplikasi ini berfungsi sebagai **Asisten Pariwisata Virtual Indonesia (AI Travel Concierge)** untuk membantu wisatawan domestik maupun mancanegara merencanakan perjalanan wisata di Indonesia.

---

## ✨ Fitur Utama

- **AI Travel Concierge Indonesia**:
  - Rekomendasi destinasi wisata di Indonesia (alam, budaya, bahari, kuliner, sejarah, keluarga) sesuai minat, durasi, dan bujet.
  - Informasi destinasi terstruktur: daya tarik utama, lokasi, jam operasional, kisaran tarif tiket (WNI & WNA), estimasi durasi kunjungan, serta tips berkunjung.
  - Perhitungan waktu & estimasi jam keberangkatan ideal beserta opsi moda transportasi.
- **Adaptive Bilingual (ID/EN) & Konteks Budaya**:
  - Menggunakan Bahasa Indonesia secara default dan otomatis beradaptasi ke Bahasa Inggris jika pengguna bertanya dalam Bahasa Inggris.
  - Menyertakan konteks lokal untuk wisatawan mancanegara (mata uang IDR, opsi pembayaran seperti QRIS/kartu internasional/tunai, serta etika budaya & berpakaian di tempat wisata).
- **Batasan Ketat (*Guardrails*)**:
  - Tidak melayani transaksi/pemesanan tiket atau hotel secara langsung.
  - Menolak dengan sopan pertanyaan di luar topik pariwisata, perjalanan, budaya, kuliner, atau transportasi di Indonesia.
  - Menggunakan frasa estimasi/kisaran dan tidak mengklaim data lalu lintas atau cuaca *real-time*.
- **Manajemen Multi-Chat & Riwayat Tersimpan**:
  - Mendukung pembuatan banyak topik percakapan baru (**➕ Tambah Chat Baru**), berpindah antar topik, dan menghapus riwayat topik.
  - Riwayat percakapan disimpan secara persisten di file `chat_sessions.json`.
- **Tema Gelap & Terang (*Dark / Light Mode*)**:
  - Pengaturan tampilan **🌙 Mode Gelap** dan **☀️ Mode Terang** di sidebar, lengkap dengan sidebar yang dapat di-*minimize*.
- **Pilihan Model Gemini**:
  - Mendukung `gemini-3.5-flash` (default), `gemini-3.5-flash-lite`, `gemini-2.5-flash`, dan `gemini-1.5-flash`.

---

## 📁 Struktur Proyek

```text
sains_data/
├── .streamlit/
│   └── config.toml          # Konfigurasi tema dan server Streamlit
├── .env.example             # Template variabel lingkungan (API Key)
├── project_app.py           # Aplikasi utama Streamlit (JelajahNusantara)
├── sains.ipynb              # Jupyter Notebook untuk pengujian model Gemini
└── README.md                # Dokumentasi proyek
```

---

## 🛠️ Persyaratan & Instalasi

1. **Clone repository ini**:
   ```bash
   git clone https://github.com/username/jelajah-nusantara-chatbot.git
   cd jelajah-nusantara-chatbot
   ```

2. **Buat dan aktifkan virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependensi yang dibutuhkan**:
   ```bash
   pip install streamlit langchain-google-genai langchain-core python-dotenv
   ```

4. **Konfigurasi API Key**:
   - Salin file `.env.example` menjadi `.env`:
     ```powershell
     Copy-Item .env.example .env
     ```
   - Isi `GEMINI_API_KEY` dengan API Key Google Gemini Anda di dalam file `.env`:
     ```env
     GEMINI_API_KEY=your_gemini_api_key_here
     ```
   - *(Opsional)* Anda juga dapat memasukkan API Key langsung melalui kolom input di sidebar aplikasi.

---

## 🚀 Cara Menjalankan Aplikasi

Jalankan perintah berikut di terminal (pastikan virtual environment aktif):

```powershell
streamlit run project_app.py
```

Atau langsung menggunakan executable di `.venv`:

```powershell
.\.venv\Scripts\streamlit.exe run project_app.py
```

Setelah berjalan, buka browser dan akses: **`http://localhost:8501`**
