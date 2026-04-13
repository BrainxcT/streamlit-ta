-- ============================================================
--  Kisun Cell Cibubur — Database Setup
--  Jalankan sekali di MySQL sebelum menjalankan aplikasi
-- ============================================================

CREATE DATABASE IF NOT EXISTS kisuncell CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

USE kisuncell;

-- Tabel pengguna (login session)
CREATE TABLE IF NOT EXISTS users (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    username    VARCHAR(50)  NOT NULL UNIQUE,
    password    VARCHAR(255) NOT NULL,
    full_name   VARCHAR(100),
    role        ENUM('admin','analyst','viewer') DEFAULT 'analyst',
    is_active   TINYINT(1) DEFAULT 1,
    created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
    last_login  DATETIME
);

-- Tabel sesi login
CREATE TABLE IF NOT EXISTS sessions (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    username    VARCHAR(50)  NOT NULL,
    login_time  DATETIME DEFAULT CURRENT_TIMESTAMP,
    logout_time DATETIME,
    ip_address  VARCHAR(45),
    status      ENUM('active','closed') DEFAULT 'active'
);

-- Tabel riwayat analisis
CREATE TABLE IF NOT EXISTS analysis_log (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    username        VARCHAR(50),
    filename        VARCHAR(255),
    total_rows      INT,
    total_products  INT,
    n_clusters      INT,
    n_iterations    INT,
    silhouette_score FLOAT,
    created_at      DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Tabel hasil clustering (simpan tiap run)
CREATE TABLE IF NOT EXISTS clustering_results (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    analysis_id     INT,
    nama_item       VARCHAR(255),
    jumlah_transaksi INT,
    total_penjualan  DECIMAL(15,2),
    cluster_id      INT,
    kategori        VARCHAR(50),
    created_at      DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (analysis_id) REFERENCES analysis_log(id) ON DELETE CASCADE
);

-- Insert default users (password: admin123, kisun2025)
INSERT IGNORE INTO users (username, password, full_name, role) VALUES
('admin',  'admin123',  'Administrator',  'admin'),
('kisun',  'kisun2025', 'Kisun Cell User','analyst');

SELECT 'Database setup selesai!' AS status;
