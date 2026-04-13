# 🏪 Kisun Cell Cibubur — Dashboard K-Means Clustering v2

## 🚀 Cara Menjalankan

### 1. Setup MySQL (opsional tapi disarankan)
```bash
mysql -u root -p < db_setup.sql
```

### 2. Konfigurasi koneksi DB (opsional)
Buat file `.streamlit/secrets.toml`:
```toml
db_host     = "localhost"
db_port     = 3306
db_name     = "kisuncell"
db_user     = "root"
db_password = "password_anda"
```
> Jika tidak ada MySQL, app otomatis pakai akun fallback (offline mode).

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Jalankan
```bash
streamlit run app.py
```
Buka: `http://localhost:8501`

---

## 🔑 Akun Login

| Username | Password    | Mode        |
|----------|-------------|-------------|
| admin    | admin123    | MySQL / fallback |
| kisun    | kisun2025   | MySQL / fallback |

---

## 📋 Fitur

- Login session (MySQL atau fallback)
- 8 menu sidebar
- 7-step K-Means manual
- 5 export PDF dengan kolom tanda tangan
- Warna metric card bertema
- Scatter plot compact di Overview
