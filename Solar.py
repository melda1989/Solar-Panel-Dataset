import os
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import cv2
from PIL import Image

import streamlit as st
from tensorflow.keras.models import load_model
import mysql.connector

# -----------------------
# Page / UI
# -----------------------
st.set_page_config(page_title="SolarGuard", page_icon="🌞", layout="wide")
st.title("🌞 SolarGuard — Intelligent Defect Detection on Solar Panels")

APP_DIR = Path(__file__).parent.resolve()
DEFAULT_MODEL_1 = APP_DIR / "solarguard_cnn.h5"
DEFAULT_CLASSES_1 = APP_DIR / "label_classes.csv"
DEFAULT_MODEL_2 = Path(r"E:\Guvi Projects\solarguard_cnn.h5")
DEFAULT_CLASSES_2 = Path(r"E:\Guvi Projects\label_classes.csv")

with st.sidebar:
    st.header("Model & Files")
    model_path_str = st.text_input(
        "Model (.h5) path",
        value=str(DEFAULT_MODEL_1 if DEFAULT_MODEL_1.exists() else DEFAULT_MODEL_2)
    )
    classes_path_str = st.text_input(
        "Classes (.csv) path",
        value=str(DEFAULT_CLASSES_1 if DEFAULT_CLASSES_1.exists() else DEFAULT_CLASSES_2)
    )
    st.divider()
    st.header("Database Settings")
    db_host = st.text_input("Host", value="localhost")
    db_user = st.text_input("User", value="root")
    db_pass = st.text_input("Password", type="password", value="Melmir@123")
    db_name = st.text_input("Database", value="david")
    st.caption("First run auto-creates the 'predictions' table if missing.")
    st.divider()
    do_localize = st.checkbox("Show anomaly localization (heuristic)", value=True)
    img_size = st.selectbox("Model input size", options=[224, 256], index=0)
    IMG_SIZE = (img_size, img_size)

# -----------------------
# DB helpers
# -----------------------
def get_conn():
    return mysql.connector.connect(host=db_host, user=db_user, password=db_pass, database=db_name)

def ensure_table():
    try:
        conn = get_conn()
    except mysql.connector.errors.ProgrammingError:
        # create DB if it doesn't exist
        root_conn = mysql.connector.connect(host=db_host, user=db_user, password=db_pass)
        root_cur = root_conn.cursor()
        root_cur.execute(f"CREATE DATABASE IF NOT EXISTS {db_name}")
        root_conn.commit()
        root_cur.close()
        root_conn.close()
        conn = get_conn()

    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            image_name VARCHAR(512),
            prediction VARCHAR(64),
            confidence FLOAT,
            predicted_at DATETIME
        )
    """)
    conn.commit()
    cur.close(); conn.close()

def insert_row(image_name: str, prediction: str, confidence: float):
    try:
        conn = get_conn()
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO predictions (image_name, prediction, confidence, predicted_at) VALUES (%s,%s,%s,%s)",
            (image_name, prediction, confidence, datetime.now())
        )
        conn.commit()
    finally:
        try:
            cur.close(); conn.close()
        except:
            pass

def fetch_df(limit: int = 2000) -> pd.DataFrame:
    conn = get_conn()
    df = pd.read_sql(f"SELECT * FROM predictions ORDER BY predicted_at DESC LIMIT {limit}", conn)
    conn.close()
    return df

# -----------------------
# Model / vision helpers
# -----------------------
@st.cache_resource(show_spinner=True)
def load_artifacts(model_p: str, classes_p: str):
    mp = Path(model_p)
    cp = Path(classes_p)
    if not mp.exists():
        st.error(f"Model file not found: {mp}")
        st.stop()
    if not cp.exists():
        st.error(f"Classes file not found: {cp}")
        st.stop()
    model = load_model(str(mp))
    classes = pd.read_csv(cp, header=None)[0].tolist()
    return model, classes

def preprocess_for_model(pil_img: Image.Image, size=(224,224)):
    arr = np.array(pil_img.convert("RGB"))
    arr_resized = cv2.resize(arr, size).astype("float32")/255.0
    return np.expand_dims(arr_resized, axis=0), arr

def simple_localize(rgb_img: np.ndarray) -> np.ndarray:
    # quick heuristic: darker blobs as potential dust/bird/cracks; tune for your data
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    vis = rgb_img.copy()
    for c in cnts:
        x,y,w,h = cv2.boundingRect(c)
        if w*h > 600:
            cv2.rectangle(vis, (x,y), (x+w,y+h), (255,0,0), 2)
    return vis

# -----------------------
# Load artifacts
# -----------------------
model, CLASSES = load_artifacts(model_path_str, classes_path_str)

# -----------------------
# Layout
# -----------------------
tab_pred, tab_dash = st.tabs(["🔍 Predict", "📊 Dashboard"])

with tab_pred:
    st.subheader("Upload an image to classify")
    up = st.file_uploader("Choose a solar panel image", type=["jpg","jpeg","png"])
    if up:
        ensure_table()
        x, rgb = preprocess_for_model(Image.open(up), size=IMG_SIZE)
        probs = model.predict(x, verbose=0)[0]
        idx = int(np.argmax(probs))
        label = CLASSES[idx]
        conf = float(probs[idx])

        col1, col2 = st.columns([2,1])
        with col1:
            st.image(rgb, caption=f"Prediction: {label}  ({conf*100:.2f}%)", use_column_width=True)
            if do_localize:
                st.caption("Anomaly localization preview (heuristic)")
                st.image(simple_localize(rgb), use_column_width=True)
        with col2:
            st.markdown("### Probabilities")
            prob_df = pd.DataFrame({"class": CLASSES, "prob": probs})
            prob_df = prob_df.sort_values("prob", ascending=False).reset_index(drop=True)
            st.dataframe(prob_df.style.format({"prob": "{:.3f}"}), use_container_width=True)

        try:
            insert_row(up.name, label, conf)
            st.success("Prediction saved to MySQL.")
        except Exception as e:
            st.warning(f"Could not save to MySQL: {e}")

with tab_dash:
    st.subheader("Predictions Dashboard")
    try:
        ensure_table()
        df = fetch_df()
        if df.empty:
            st.info("No data yet. Make a prediction first.")
        else:
            total = len(df)
            latest = df["predicted_at"].max()
            colA, colB = st.columns(2)
            colA.metric("Total logged predictions", f"{total}")
            colB.metric("Latest entry", str(latest))

            st.write("**Defect distribution**")
            counts = df["prediction"].value_counts()
            st.bar_chart(counts)

            maint_set = {"Dusty","Bird-drop","Electrical-damage","Physical-Damage","Snow-Covered"}
            need_maint = counts[counts.index.isin(maint_set)].sum()
            pct_maint = 100.0 * need_maint / max(total, 1)
            st.write(f"**Panels needing maintenance (predicted):** {need_maint}/{total}  ({pct_maint:.2f}%)")

            with st.expander("Recent predictions"):
                st.dataframe(df, use_container_width=True)
    except Exception as e:
        st.warning(f"Dashboard unavailable: {e}")

st.caption("Model: CNN classifier • Localization: OpenCV heuristic • App v1.1")