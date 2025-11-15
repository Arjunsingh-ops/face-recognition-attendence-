"""
Enhanced Streamlit + OpenCV Face Recognition Attendance System
(UI Redesigned for a better look and feel)
"""

import os
import cv2
import json
import numpy as np
from datetime import datetime
import pandas as pd
import pytz
import matplotlib.pyplot as plt
import streamlit as st

# ---------- Configuration ----------
DATASET_DIR = 'dataset'
TRAINER_DIR = 'trainer'
TRAINER_FILE = os.path.join(TRAINER_DIR, 'trainer.yml')
LABELS_FILE = os.path.join('data', 'labels.json')
ATTENDANCE_FILE = 'attendance.csv'
CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
IMG_WIDTH, IMG_HEIGHT = 200, 200
NUM_SAMPLES = 50
CONFIDENCE_THRESHOLD = 70
TIMEZONE = 'Asia/Kolkata'

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(TRAINER_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LABELS_FILE), exist_ok=True)

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

# ---------- Utility Functions ----------
def load_labels():
    if os.path.exists(LABELS_FILE):
        with open(LABELS_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_labels(labels):
    with open(LABELS_FILE, 'w') as f:
        json.dump(labels, f, indent=2)

def mark_attendance(id_, name):
    tz = pytz.timezone(TIMEZONE)
    now = datetime.now(tz)
    today = now.date()
    if os.path.exists(ATTENDANCE_FILE):
        df_existing = pd.read_csv(ATTENDANCE_FILE)
        df_existing['timestamp'] = pd.to_datetime(df_existing['timestamp'], errors='coerce')
        df_existing['date'] = df_existing['timestamp'].dt.date
        if not df_existing[(df_existing['id'] == id_) & (df_existing['date'] == today)].empty:
            return  # Already marked today
    now_str = now.strftime('%Y-%m-%d %H:%M:%S %Z')
    entry = {'id': id_, 'name': name, 'timestamp': now_str}
    df = pd.DataFrame([entry])
    header = not os.path.exists(ATTENDANCE_FILE)
    df.to_csv(ATTENDANCE_FILE, mode='a', index=False, header=header)

# ---------- Core Features ----------
def add_person_native(name, samples=NUM_SAMPLES):
    labels = load_labels()
    if not name:
        return False, 'Please enter a valid name.'

    existing_ids = {int(k): v for k, v in labels.items()} if labels else {}
    next_id = max(existing_ids.keys()) + 1 if existing_ids else 1
    labels[str(next_id)] = name
    save_labels(labels)

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        return False, '❌ Could not access camera.'

    count = 0
    while True:
        ret, frame = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_img, (IMG_WIDTH, IMG_HEIGHT))
            count += 1
            filename = os.path.join(DATASET_DIR, f'User.{next_id}.{count}.jpg')
            cv2.imwrite(filename, face_resized)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 150, 255), 2)
            cv2.putText(frame, f'{name} #{count}', (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,150,255), 2)
        cv2.imshow('📸 Capturing Images - Press "q" to quit', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        if count >= samples:
            break
    cam.release()
    cv2.destroyAllWindows()
    return True, f'✅ Captured {count} samples for {name} (ID {next_id}).'

def get_images_and_labels(path):
    image_paths = [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.jpg')]
    faces, ids = [], []
    for image_path in image_paths:
        filename = os.path.split(image_path)[-1]
        parts = filename.split('.')
        if len(parts) < 3: continue
        try:
            id_ = int(parts[1])
        except:
            continue
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        faces.append(np.array(img, dtype=np.uint8))
        ids.append(id_)
    return faces, ids

def train_model_native():
    faces, ids = get_images_and_labels(DATASET_DIR)
    if not faces:
        return False, '⚠ No training data found.'
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
    except AttributeError:
        return False, '❌ cv2.face not available. Install opencv-contrib-python.'
    recognizer.train(faces, np.array(ids))
    recognizer.write(TRAINER_FILE)
    return True, '✅ Model trained successfully.'

def recognize_and_mark_native(session_limit=None):
    labels = load_labels()
    if not labels:
        return False, '⚠ No labels found. Add people first.'
    if not os.path.exists(TRAINER_FILE):
        return False, '⚠ Train model first.'
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINER_FILE)

    marked_ids = set()
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        return False, '❌ Could not access camera.'

    start_time = datetime.now()
    while True:
        ret, frame = cam.read()
        if not ret: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5)
        for (x, y, w, h) in faces:
            face_resized = cv2.resize(gray[y:y+h, x:x+w], (IMG_WIDTH, IMG_HEIGHT))
            id_pred, conf = recognizer.predict(face_resized)
            name = labels.get(str(id_pred), 'Unknown')
            if conf < CONFIDENCE_THRESHOLD:
                display = f'{name} ({int(conf)})'
                if id_pred not in marked_ids:
                    mark_attendance(id_pred, name)
                    marked_ids.add(id_pred)
            else:
                display = f'Unknown ({int(conf)})'
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,100), 2)
            cv2.putText(frame, display, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,100), 2)
        cv2.imshow('🧠 Face Recognition - Press "q" to stop', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        if session_limit and (datetime.now() - start_time).total_seconds() > session_limit:
            break
    cam.release()
    cv2.destroyAllWindows()
    return True, '✅ Recognition session ended.'

# ---------- Attendance & Visualization ----------
def read_attendance_df():
    if not os.path.exists(ATTENDANCE_FILE):
        return pd.DataFrame(columns=['id', 'name', 'timestamp'])
    df = pd.read_csv(ATTENDANCE_FILE)
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    return df

def visualize_attendance_streamlit():
    df = read_attendance_df()
    if df.empty:
        st.info('No attendance data available yet.')
        return
    df['date'] = df['timestamp'].dt.date
    name_counts = df['name'].value_counts()
    st.subheader('📊 Total Attendance Count per Person')
    st.bar_chart(name_counts)

    daily_counts = df.groupby(['date', 'name']).size().unstack(fill_value=0)
    st.subheader('📈 Attendance Trend Over Time')
    st.line_chart(daily_counts)

    st.subheader('🗓 Recent Attendance Entries')
    st.dataframe(df.sort_values('timestamp', ascending=False).head(50))

# ---------- Streamlit UI ----------

st.set_page_config(page_title='Face Recognition Attendance', layout='wide', page_icon='🧠')

# --- Custom Styling ---
st.markdown("""
    <style>
        .main {background-color:#f9fafc;}
        div[data-testid="stSidebar"] {
            background-color: #1e1e2f;
            color: white;
        }
        .stRadio > label {color:white;}
        h1, h2, h3, h4 {color: #333;}
        .stButton>button {
            background-color:#4CAF50;
            color:white;
            border:none;
            border-radius:8px;
            padding:10px 20px;
            font-weight:600;
        }
        .stButton>button:hover {
            background-color:#45a049;
            color:white;
        }
    </style>
""", unsafe_allow_html=True)

st.title('🧠 Face Recognition Attendance System')

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/4712/4712029.png", width=120)
    st.markdown("### 👋 Welcome!")
    page = st.radio("Select an option", [
        "Add Person 👤", "Train Model 🧩", "Start Recognition 🎥",
        "Attendance Log 📋", "Visualize 📊"
    ])
    st.markdown("---")
    st.markdown("💡 Tip:** Close camera window with q key.")

# --- Pages ---
if "Add Person" in page:
    st.header("👤 Add New Person")
    name_input = st.text_input("Enter Full Name")
    samples = st.slider("Number of samples", 10, 200, NUM_SAMPLES)
    if st.button("📸 Start Capture"):
        st.info("Opening camera... Press 'q' to stop.")
        success, msg = add_person_native(name_input, samples)
        st.success(msg) if success else st.error(msg)

elif "Train Model" in page:
    st.header("🧩 Train Face Recognition Model")
    if st.button("🚀 Train Now"):
        with st.spinner("Training model..."):
            success, msg = train_model_native()
            st.success(msg) if success else st.error(msg)

elif "Start Recognition" in page:
    st.header("🎥 Start Real-Time Recognition")
    duration = st.number_input("Session Duration (seconds, 0 = until manually stopped)", min_value=0, value=0)
    if st.button("▶ Start Recognition"):
        st.info("Starting camera... Press 'q' to stop.")
        success, msg = recognize_and_mark_native(None if duration == 0 else int(duration))
        st.success(msg) if success else st.error(msg)

elif "Attendance Log" in page:
    st.header("📋 Attendance Log")
    df = read_attendance_df()
    if df.empty:
        st.info("No attendance records yet.")
    else:
        st.dataframe(df.sort_values('timestamp', ascending=False))
        st.download_button("⬇ Download Attendance CSV",
                           df.to_csv(index=False).encode('utf-8'),
                           file_name="attendance.csv", mime="text/csv")

elif "Visualize" in page:
    st.header("📊 Attendance Analytics")
    visualize_attendance_streamlit()

st.markdown("---")
st.caption("🔹 Developed with Streamlit + OpenCV | Press 'q' to close camera window.")