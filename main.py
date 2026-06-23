
import sys
import cv2
import time
import pyttsx3
import threading

from pathlib import Path
from datetime import datetime
from PyQt5 import QtCore, QtGui, QtWidgets

from face_manager import (
    get_face_detector,
    train_lbph_model,
    load_model,
    list_registered_people
)

# ---------------- VOICE ALERT ----------------
is_speaking = False

def speak_thread():

    global is_speaking

    if is_speaking:
        return

    is_speaking = True

    try:

        engine = pyttsx3.init()

        engine.say("Alert! Unknown person detected")

        engine.runAndWait()

        engine.stop()

    except Exception as e:

        print("Voice Error:", e)

    is_speaking = False


def speak_alert():

    threading.Thread(
        target=speak_thread,
        daemon=True
    ).start()


# ---------------- FOLDERS ----------------
Path("unknown_faces").mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)
Path("dataset").mkdir(exist_ok=True)


# ---------------- VIDEO THREAD ----------------
class VideoThread(QtCore.QThread):

    change_pixmap_signal = QtCore.pyqtSignal(object)

    def __init__(self):

        super().__init__()

        self.running = False
        self.cap = None

    def run(self):

        self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():

            print("Camera not found")

            return

        self.running = True

        while self.running:

            ret, frame = self.cap.read()

            if ret:

                frame = cv2.resize(frame, (800, 500))

                self.change_pixmap_signal.emit(frame)

            self.msleep(30)

        self.cap.release()

    def stop(self):

        self.running = False

        if self.cap is not None:
            self.cap.release()

        self.quit()

        self.wait()


# ---------------- MAIN WINDOW ----------------
class MainWindow(QtWidgets.QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "🛡 Vigilance Smart Surveillance"
        )

        self.setGeometry(100, 100, 1200, 700)

        self.detector = get_face_detector()

        self.recognizer, self.label_map = load_model()

        self.threshold = 60

        self.alert_sent = False

        self.thread = None

        self.build_ui()

    # ---------------- UI ----------------
    def build_ui(self):

        main_widget = QtWidgets.QWidget()

        self.setCentralWidget(main_widget)

        layout = QtWidgets.QHBoxLayout()

        main_widget.setLayout(layout)

        # ---------------- SIDEBAR ----------------
        sidebar = QtWidgets.QVBoxLayout()

        title = QtWidgets.QLabel("🛡 Vigilance")

        title.setStyleSheet("""
            font-size:28px;
            color:cyan;
            font-weight:bold;
        """)

        sidebar.addWidget(title)

        # ---------------- REGISTER BUTTON ----------------
        self.register_btn = QtWidgets.QPushButton(
            "➕ Register Person"
        )

        self.register_btn.clicked.connect(
            self.register_person
        )

        sidebar.addWidget(self.register_btn)

        # ---------------- START BUTTON ----------------
        self.start_btn = QtWidgets.QPushButton(
            "📷 Start Camera"
        )

        self.start_btn.clicked.connect(
            self.start_camera
        )

        sidebar.addWidget(self.start_btn)

        # ---------------- STOP BUTTON ----------------
        self.stop_btn = QtWidgets.QPushButton(
            "🛑 Stop Camera"
        )

        self.stop_btn.clicked.connect(
            self.stop_camera
        )

        sidebar.addWidget(self.stop_btn)

        # ---------------- TRAIN BUTTON ----------------
        self.train_btn = QtWidgets.QPushButton(
            "🧠 Train Model"
        )

        self.train_btn.clicked.connect(
            self.train_model
        )

        sidebar.addWidget(self.train_btn)

        sidebar.addStretch()

        layout.addLayout(sidebar, 1)

        # ---------------- RIGHT SIDE ----------------
        right_layout = QtWidgets.QVBoxLayout()

        heading = QtWidgets.QLabel(
            "Smart Surveillance Dashboard"
        )

        heading.setStyleSheet("""
            font-size:30px;
            color:white;
            font-weight:bold;
        """)

        right_layout.addWidget(heading)

        # ---------------- VIDEO LABEL ----------------
        self.video_label = QtWidgets.QLabel()

        self.video_label.setFixedSize(800, 500)

        self.video_label.setStyleSheet("""
            background:black;
            border:3px solid cyan;
            border-radius:10px;
        """)

        right_layout.addWidget(self.video_label)

        # ---------------- ALERT LABEL ----------------
        self.alert_label = QtWidgets.QLabel(
            "No Alerts"
        )

        self.alert_label.setStyleSheet("""
            color:red;
            font-size:20px;
            font-weight:bold;
        """)

        right_layout.addWidget(self.alert_label)

        # ---------------- USERS ----------------
        users_title = QtWidgets.QLabel(
            "Registered Users"
        )

        users_title.setStyleSheet("""
            color:cyan;
            font-size:18px;
        """)

        right_layout.addWidget(users_title)

        self.users_list = QtWidgets.QListWidget()

        right_layout.addWidget(self.users_list)

        # ---------------- HISTORY ----------------
        history_title = QtWidgets.QLabel(
            "Detection History"
        )

        history_title.setStyleSheet("""
            color:cyan;
            font-size:18px;
        """)

        right_layout.addWidget(history_title)

        self.history_list = QtWidgets.QListWidget()

        right_layout.addWidget(self.history_list)

        layout.addLayout(right_layout, 4)

        # ---------------- STYLE ----------------
        self.setStyleSheet("""

            QMainWindow{
                background:#121212;
            }

            QPushButton{
                background:#1f1f1f;
                color:white;
                padding:12px;
                border-radius:10px;
                font-size:16px;
            }

            QPushButton:hover{
                background:cyan;
                color:black;
            }

            QListWidget{
                background:#1f1f1f;
                color:white;
                border-radius:10px;
                padding:10px;
            }
        """)

        self.load_users()

    # ---------------- REGISTER PERSON ----------------
    def register_person(self):

        name, ok = QtWidgets.QInputDialog.getText(
            self,
            "Register Person",
            "Enter Person Name:"
        )

        if not ok or not name:
            return

        cap = cv2.VideoCapture(0)

        detector = get_face_detector()

        person_dir = Path("dataset") / name

        person_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        count = 0

        total_images = 150

        while count < total_images:

            ret, frame = cap.read()

            if not ret:
                continue

            frame = cv2.resize(frame, (800, 500))

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            faces = detector.detectMultiScale(
                gray,
                1.1,
                5
            )

            # ---------------- FACE POSITION MESSAGE ----------------
            if count < 30:

                direction = "Look Straight"

            elif count < 60:

                direction = "Turn Left Side"

            elif count < 90:

                direction = "Turn Right Side"

            elif count < 120:

                direction = "Look Up"

            else:

                direction = "Look Down"

            # ---------------- DISPLAY TEXT ----------------
            cv2.putText(
                frame,
                direction,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,255),
                3
            )

            cv2.putText(
                frame,
                f"Captured: {count}/{total_images}",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                3
            )

            for (x, y, w, h) in faces:

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x+w, y+h),
                    (255,0,0),
                    2
                )

                face = gray[y:y+h, x:x+w]

                if face.size == 0:
                    continue

                face = cv2.resize(
                    face,
                    (200, 200)
                )

                file_path = (
                    person_dir /
                    f"{name}_{count}.jpg"
                )

                cv2.imwrite(
                    str(file_path),
                    face
                )

                count += 1

                cv2.waitKey(50)

            cv2.imshow(
                "Register Face Dataset",
                frame
            )

            key = cv2.waitKey(1)

            if key == 27:
                break

        cap.release()

        cv2.destroyAllWindows()

        QtWidgets.QMessageBox.information(
            self,
            "Success",
            f"{count} Images Captured Successfully"
        )

        self.load_users()

    # ---------------- LOAD USERS ----------------
    def load_users(self):

        self.users_list.clear()

        users = list_registered_people()

        for user in users:

            self.users_list.addItem(
                f"👤 {user}"
            )

    # ---------------- START CAMERA ----------------
    def start_camera(self):

        if self.thread is None or not self.thread.isRunning():

            self.thread = VideoThread()

            self.thread.change_pixmap_signal.connect(
                self.process_frame
            )

            self.thread.start()

    # ---------------- STOP CAMERA ----------------
    def stop_camera(self):

        if self.thread:

            self.thread.stop()

    # ---------------- TRAIN MODEL ----------------
    def train_model(self):

        train_lbph_model()

        self.recognizer, self.label_map = load_model()

        QtWidgets.QMessageBox.information(
            self,
            "Success",
            "Model Trained Successfully"
        )

    # ---------------- PROCESS FRAME ----------------
    def process_frame(self, frame):

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = self.detector.detectMultiScale(
            gray,
            1.1,
            5
        )

        for (x, y, w, h) in faces:

            face = gray[y:y+h, x:x+w]

            if face.size == 0:
                continue

            face = cv2.resize(
                face,
                (200, 200)
            )

            if self.recognizer is not None:

                label, confidence = self.recognizer.predict(face)

                # ---------------- KNOWN PERSON ----------------
                if confidence < self.threshold:

                    name = self.label_map.get(
                        label,
                        "Known"
                    )

                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x+w, y+h),
                        (0,255,0),
                        2
                    )

                    cv2.putText(
                        frame,
                        name,
                        (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0,255,0),
                        2
                    )

                # ---------------- UNKNOWN PERSON ----------------
                else:

                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x+w, y+h),
                        (0,0,255),
                        2
                    )

                    cv2.putText(
                        frame,
                        "Unknown",
                        (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0,0,255),
                        2
                    )

                    if not self.alert_sent:

                        self.alert_sent = True

                        filename = (
                            f"unknown_faces/"
                            f"unknown_{int(time.time())}.jpg"
                        )

                        unknown_face = frame[y:y+h, x:x+w]

                        cv2.imwrite(
                            filename,
                            unknown_face
                        )

                        # ---------------- VOICE ALERT ----------------
                        speak_alert()

                        self.alert_label.setText(
                            "🚨 ALERT: Unknown Person Detected"
                        )

                        self.history_list.addItem(
                            f"{datetime.now().strftime('%H:%M:%S')} "
                            f"- Unknown Person"
                        )

                        QtCore.QTimer.singleShot(
                            5000,
                            lambda: setattr(
                                self,
                                "alert_sent",
                                False
                            )
                        )

        if len(faces) == 0:

            self.alert_label.setText(
                "No Alerts"
            )

        # ---------------- DISPLAY FRAME ----------------
        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        h, w, ch = rgb.shape

        img = QtGui.QImage(
            rgb.data,
            w,
            h,
            ch * w,
            QtGui.QImage.Format_RGB888
        )

        self.video_label.setPixmap(
            QtGui.QPixmap.fromImage(img)
        )


# ---------------- MAIN ----------------
def main():

    app = QtWidgets.QApplication(sys.argv)

    window = MainWindow()

    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":

    main()

