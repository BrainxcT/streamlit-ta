"""
utils/db.py — Koneksi MySQL untuk Kisun Cell Dashboard
Mendukung login session, audit log, dan simpan hasil clustering.
"""

import streamlit as st
import datetime
from typing import Optional

try:
    import mysql.connector
    MYSQL_AVAILABLE = True
except ImportError:
    MYSQL_AVAILABLE = False

DEFAULT_CONFIG = {
    "host":     "localhost",
    "port":     3306,
    "database": "kisuncell",
    "user":     "root",
    "password": "",
}

FALLBACK_USERS = {
    "admin": {"password": "admin123",  "full_name": "Administrator",   "role": "admin"},
    "kisun": {"password": "kisun2025", "full_name": "Kisun Cell User", "role": "analyst"},
}

def get_db_config():
    try:
        return {
            "host":     st.secrets.get("db_host",     DEFAULT_CONFIG["host"]),
            "port":     int(st.secrets.get("db_port", DEFAULT_CONFIG["port"])),
            "database": st.secrets.get("db_name",     DEFAULT_CONFIG["database"]),
            "user":     st.secrets.get("db_user",     DEFAULT_CONFIG["user"]),
            "password": st.secrets.get("db_password", DEFAULT_CONFIG["password"]),
        }
    except Exception:
        return DEFAULT_CONFIG.copy()

def get_connection():
    if not MYSQL_AVAILABLE:
        return None
    try:
        cfg = get_db_config()
        conn = mysql.connector.connect(
            host=cfg["host"], port=cfg["port"],
            database=cfg["database"], user=cfg["user"],
            password=cfg["password"], connection_timeout=5, autocommit=True,
        )
        return conn if conn.is_connected() else None
    except Exception:
        return None

def test_connection():
    if not MYSQL_AVAILABLE:
        return False, "mysql-connector-python belum terinstall"
    conn = get_connection()
    if conn:
        try:
            cur = conn.cursor()
            cur.execute("SELECT VERSION()")
            ver = cur.fetchone()[0]
            cur.close(); conn.close()
            return True, f"Terhubung ke MySQL {ver}"
        except Exception as e:
            return False, str(e)
    return False, "Tidak dapat terhubung ke MySQL. Periksa konfigurasi."

def verify_login(username, password):
    conn = get_connection()
    if conn:
        try:
            cur = conn.cursor(dictionary=True)
            cur.execute(
                "SELECT username, full_name, role FROM users "
                "WHERE username=%s AND password=%s AND is_active=1",
                (username, password)
            )
            user = cur.fetchone()
            if user:
                cur.execute("UPDATE users SET last_login=%s WHERE username=%s",
                            (datetime.datetime.now(), username))
                cur.execute(
                    "INSERT INTO sessions (username, login_time, status) VALUES (%s,%s,'active')",
                    (username, datetime.datetime.now()))
                conn.commit()
            cur.close(); conn.close()
            if user:
                return user
        except Exception:
            pass
    if username in FALLBACK_USERS:
        u = FALLBACK_USERS[username]
        if u["password"] == password:
            return {"username": username, "full_name": u["full_name"], "role": u["role"]}
    return None

def logout_session(username):
    conn = get_connection()
    if not conn:
        return
    try:
        cur = conn.cursor()
        cur.execute(
            "UPDATE sessions SET logout_time=%s, status='closed' "
            "WHERE username=%s AND status='active' ORDER BY id DESC LIMIT 1",
            (datetime.datetime.now(), username))
        conn.commit(); cur.close(); conn.close()
    except Exception:
        pass

def save_analysis_log(username, filename, total_rows, total_products,
                      n_clusters, n_iterations, silhouette_score):
    conn = get_connection()
    if not conn:
        return None
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO analysis_log "
            "(username,filename,total_rows,total_products,n_clusters,n_iterations,silhouette_score) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s)",
            (username, filename, total_rows, total_products,
             n_clusters, n_iterations, float(silhouette_score)))
        conn.commit()
        aid = cur.lastrowid
        cur.close(); conn.close()
        return aid
    except Exception:
        return None

def save_clustering_results(analysis_id, data_produk):
    if analysis_id is None:
        return False
    conn = get_connection()
    if not conn:
        return False
    try:
        cur = conn.cursor()
        rows = [(analysis_id, str(r["nama_item"]), int(r["jumlah_transaksi"]),
                 float(r["total_penjualan"]), int(r["cluster"]), str(r["kategori"]))
                for _, r in data_produk.iterrows()]
        cur.executemany(
            "INSERT INTO clustering_results "
            "(analysis_id,nama_item,jumlah_transaksi,total_penjualan,cluster_id,kategori) "
            "VALUES (%s,%s,%s,%s,%s,%s)", rows)
        conn.commit(); cur.close(); conn.close()
        return True
    except Exception:
        return False

def get_analysis_history(username=None, limit=10):
    conn = get_connection()
    if not conn:
        return []
    try:
        cur = conn.cursor(dictionary=True)
        if username:
            cur.execute("SELECT * FROM analysis_log WHERE username=%s "
                        "ORDER BY created_at DESC LIMIT %s", (username, limit))
        else:
            cur.execute("SELECT * FROM analysis_log ORDER BY created_at DESC LIMIT %s", (limit,))
        rows = cur.fetchall()
        cur.close(); conn.close()
        return rows
    except Exception:
        return []
