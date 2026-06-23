import sys
import os
import cv2
import time
import csv
import webbrowser
import requests   # ✅ NEW
from datetime import datetime
from PyQt5 import QtCore, QtGui, QtWidgets
from pathlib import Path
from face_manager import (get_face_detector, save_face_image,
                          train_lbph_model, load_model, list_registered_people, DATASET_DIR)

# ---------------- TELEGRAM CONFIG ----------------
BOT_TOKEN = "8603239558:AAH1x_qDUhXiPIbuIl6tS8x3ZegU3JFkNoQ"
CHAT_ID = "6802841190"

def send_telegram_alert(image_path):
    try:
        url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
        with open(image_path, "rb") as img:
            files = {"photo": img}
            data = {
                "chat_id": CHAT_ID,
                "caption": "🚨 ALERT: Unknown Person Detected!"
            }
            requests.post(url, files=files, data=data)
    except Exception as e:
        print("Telegram Error:", e)

# ---------------- FOLDERS ----------------
Path("logs").mkdir(parents=True, exist_ok=True)
Path("unknown_faces").mkdir(exist_ok=True)

LOG_FILE = Path("logs/dwell_log.csv")


# ---------------- VIDEO THREAD ----------------
class VideoThread(QtCore.QThread):
    change_pixmap_signal = QtCore.pyqtSignal(object)

    def __init__(self, src=0):
        super().__init__()
        self._run_flag = False
        self.src = src
        self.cap = None

    def run(self):
        self.cap = cv2.VideoCapture(self.src)
        time.sleep(0.5)
        self._run_flag = True
        while self._run_flag:
            ret, frame = self.cap.read()
            if not ret:
                break
            self.change_pixmap_signal.emit(frame)
            self.msleep(20)
        if self.cap:
            self.cap.release()

    def stop(self):
        self._run_flag = False
        self.wait()


# ---------------- MAIN WINDOW ----------------
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Vigilance - Smart Surveillance")
        self.setGeometry(100, 100, 1000, 600)

        self.detector = get_face_detector()
        self.recognizer, self.label_map = load_model()

        self.recognition_threshold = 60.0
        self.unknown_alert_triggered = False

        self._build_ui()

        self.thread = VideoThread(src=0)
        self.thread.change_pixmap_signal.connect(self.process_frame)

    # ---------------- UI ----------------
    def _build_ui(self):
        self.tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(self.tabs)

        # -------- TAB 1 --------
        main_widget = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout()
        main_widget.setLayout(layout)

        left = QtWidgets.QVBoxLayout()

        self.video_label = QtWidgets.QLabel()
        self.video_label.setFixedSize(640, 480)
        self.video_label.setStyleSheet("background-color: black;")
        left.addWidget(self.video_label)

        layout.addLayout(left)

        right = QtWidgets.QVBoxLayout()

        self.start_btn = QtWidgets.QPushButton("Start Camera")
        self.start_btn.clicked.connect(self.start_camera)
        right.addWidget(self.start_btn)

        self.stop_btn = QtWidgets.QPushButton("Stop Camera")
        self.stop_btn.clicked.connect(self.stop_camera)
        right.addWidget(self.stop_btn)

        self.train_btn = QtWidgets.QPushButton("Train Model")
        self.train_btn.clicked.connect(self.train_model)
        right.addWidget(self.train_btn)

        layout.addLayout(right)

        self.tabs.addTab(main_widget, "Live Camera")

        # -------- TAB 2 (ALERT) --------
        self.alert_tab = QtWidgets.QWidget()
        alert_layout = QtWidgets.QVBoxLayout()

        self.alert_image = QtWidgets.QLabel()
        self.alert_text = QtWidgets.QLabel("No Alert")

        alert_layout.addWidget(self.alert_image)
        alert_layout.addWidget(self.alert_text)

        self.alert_tab.setLayout(alert_layout)
        self.tabs.addTab(self.alert_tab, "Alert")

        # -------- TAB 3 (HISTORY) --------
        self.history_tab = QtWidgets.QWidget()
        history_layout = QtWidgets.QVBoxLayout()

        self.history_list = QtWidgets.QListWidget()
        history_layout.addWidget(self.history_list)

        self.history_tab.setLayout(history_layout)
        self.tabs.addTab(self.history_tab, "Unknown History")

    # ---------------- PROCESS FRAME ----------------
    def process_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, 1.1, 5)

        display = frame.copy()

        unknown_found = False
        unknown_face = None

        if self.recognizer is not None:
            for (x, y, w, h) in faces:
                face = gray[y:y+h, x:x+w]
                face = cv2.resize(face, (200, 200))

                label, confidence = self.recognizer.predict(face)

                if confidence < self.recognition_threshold:
                    name = self.label_map.get(label, "Known")
                    cv2.putText(display, name, (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)
                else:
                    unknown_found = True
                    unknown_face = frame[y:y+h, x:x+w]

                    cv2.putText(display, "Unknown", (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        # -------- ALERT + MOBILE --------
        if unknown_found and not self.unknown_alert_triggered:
            self.unknown_alert_triggered = True

            filename = f"unknown_faces/unknown_{int(time.time())}.jpg"
            cv2.imwrite(filename, unknown_face)

            # 📱 SEND TO MOBILE
            send_telegram_alert(filename)

            # UI ALERT
            pixmap = QtGui.QPixmap(filename).scaled(300, 300, QtCore.Qt.KeepAspectRatio)
            self.alert_image.setPixmap(pixmap)
            self.alert_text.setText("⚠ Unknown Person Detected")

            self.history_list.addItem(f"{datetime.now().strftime('%H:%M:%S')} - Unknown detected")

            self.tabs.setCurrentIndex(1)

        if len(faces) == 0:
            self.unknown_alert_triggered = False

        # DISPLAY FRAME
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        img = QtGui.QImage(rgb.data, w, h, ch*w, QtGui.QImage.Format_RGB888)
        self.video_label.setPixmap(QtGui.QPixmap.fromImage(img))

    # ---------------- BUTTONS ----------------
    def start_camera(self):
        self.thread.start()

    def stop_camera(self):
        self.thread.stop()

    def train_model(self):
        train_lbph_model()
        self.recognizer, self.label_map = load_model()


# ---------------- MAIN ----------------
def main():
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()