import tkinter as tk
from tkinter import filedialog, messagebox
from datetime import datetime, time
from pathlib import Path

import cv2
from PIL import Image, ImageTk

from src.inference import ASLPredictor
from src.logger import log_prediction


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

WINDOW_TITLE = "Sign Language Detection System"

START_TIME = time(18, 0)
END_TIME = time(22, 0)

CONFIDENCE_THRESHOLD = 50.0

CAMERA_INDEX = 0
CAMERA_INTERVAL = 100

LOG_INTERVAL = 3.0


# ==================================================
# MAIN APPLICATION
# ==================================================

class SignLanguageApp:

    def __init__(self, root):

        self.root = root
        self.root.title(WINDOW_TITLE)
        self.root.geometry("1050x750")
        self.root.minsize(850, 650)

        self.predictor = ASLPredictor()

        self.cap = None
        self.camera_running = False

        self.current_photo = None

        self.last_logged_label = None
        self.last_log_time = 0

        self.last_prediction_time = 0
        self.last_camera_prediction = ("", 0.0)

        # Prevent repeated letters while holding the same sign.
        self.last_word_label = None

        self.word = ""

        self.build_gui()

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close_application
        )

        self.check_operating_time()

    # ==================================================
    # OPERATING TIME
    # ==================================================

    def is_operating_time(self):

        current_time = datetime.now().time()

        return START_TIME <= current_time < END_TIME

    def check_operating_time(self):

        allowed = self.is_operating_time()

        if allowed:

            self.status_label.config(
                text="SYSTEM ACTIVE - Operating hours: 6 PM to 10 PM",
                fg="green"
            )

            self.upload_button.config(state=tk.NORMAL)
            self.camera_button.config(state=tk.NORMAL)

        else:

            self.status_label.config(
                text="SYSTEM LOCKED - Available only from 6 PM to 10 PM",
                fg="red"
            )

            self.upload_button.config(state=tk.DISABLED)
            self.camera_button.config(state=tk.DISABLED)

            if self.camera_running:
                self.stop_camera()

        self.root.after(
            1000,
            self.check_operating_time
        )

    # ==================================================
    # GUI DESIGN
    # ==================================================

    def build_gui(self):

        title = tk.Label(
            self.root,
            text="SIGN LANGUAGE DETECTION SYSTEM",
            font=("Arial", 22, "bold"),
            fg="white",
            bg="#243447",
            pady=18
        )

        title.pack(fill=tk.X)

        self.status_label = tk.Label(
            self.root,
            text="Checking operating hours...",
            font=("Arial", 11, "bold"),
            pady=10
        )

        self.status_label.pack(fill=tk.X)

        content = tk.Frame(self.root)

        content.pack(
            fill=tk.BOTH,
            expand=True,
            padx=20,
            pady=10
        )

        # LEFT PANEL

        left_panel = tk.Frame(content)

        left_panel.pack(
            side=tk.LEFT,
            fill=tk.BOTH,
            expand=True
        )

        self.image_label = tk.Label(
            left_panel,
            text="Upload an image or start the webcam",
            font=("Arial", 14),
            bg="#eeeeee",
            width=55,
            height=22
        )

        self.image_label.pack(
            fill=tk.BOTH,
            expand=True,
            pady=10
        )

        controls = tk.Frame(left_panel)

        controls.pack(pady=10)

        self.upload_button = tk.Button(
            controls,
            text="Upload Image",
            font=("Arial", 12, "bold"),
            bg="#1976D2",
            fg="white",
            width=16,
            command=self.upload_image
        )

        self.upload_button.pack(
            side=tk.LEFT,
            padx=8
        )

        self.camera_button = tk.Button(
            controls,
            text="Start Webcam",
            font=("Arial", 12, "bold"),
            bg="#2E7D32",
            fg="white",
            width=16,
            command=self.toggle_camera
        )

        self.camera_button.pack(
            side=tk.LEFT,
            padx=8
        )

        # RIGHT PANEL

        right_panel = tk.Frame(
            content,
            width=270,
            bg="#f5f5f5"
        )

        right_panel.pack(
            side=tk.RIGHT,
            fill=tk.Y,
            padx=(15, 0)
        )

        right_panel.pack_propagate(False)

        tk.Label(
            right_panel,
            text="PREDICTION",
            font=("Arial", 16, "bold"),
            bg="#f5f5f5"
        ).pack(pady=(25, 10))

        self.prediction_label = tk.Label(
            right_panel,
            text="--",
            font=("Arial", 42, "bold"),
            fg="#1565C0",
            bg="#f5f5f5"
        )

        self.prediction_label.pack(pady=15)

        self.confidence_label = tk.Label(
            right_panel,
            text="Confidence: --",
            font=("Arial", 13),
            bg="#f5f5f5"
        )

        self.confidence_label.pack(pady=10)

        tk.Label(
            right_panel,
            text="Recognized Word",
            font=("Arial", 14, "bold"),
            bg="#f5f5f5"
        ).pack(pady=(35, 10))

        self.word_label = tk.Label(
            right_panel,
            text="",
            font=("Arial", 20, "bold"),
            fg="#2E7D32",
            bg="white",
            wraplength=230,
            height=4
        )

        self.word_label.pack(
            fill=tk.X,
            padx=10
        )

        tk.Button(
            right_panel,
            text="Clear Word",
            font=("Arial", 11),
            command=self.clear_word
        ).pack(pady=15)

        tk.Label(
            right_panel,
            text=(
                "Supported signs:\n"
                "A-Z, SPACE, DEL, NOTHING\n\n"
                "Note: J and Z involve movement."
            ),
            font=("Arial", 10),
            bg="#f5f5f5",
            justify=tk.LEFT
        ).pack(pady=15)

        footer = tk.Label(
            self.root,
            text="ASL Alphabet Recognition | CNN + PyTorch",
            font=("Arial", 10),
            bg="#243447",
            fg="white",
            pady=10
        )

        footer.pack(fill=tk.X)

    # ==================================================
    # DISPLAY IMAGE
    # ==================================================

    def display_image(self, image):

        display_image = image.copy()

        display_image.thumbnail((650, 500))

        self.current_photo = ImageTk.PhotoImage(
            display_image
        )

        self.image_label.config(
            image=self.current_photo,
            text=""
        )

    # ==================================================
    # UPDATE PREDICTION
    # ==================================================

    def update_prediction(
        self,
        label,
        confidence,
        source
    ):

        self.prediction_label.config(
            text=label
        )

        self.confidence_label.config(
            text=f"Confidence: {confidence:.2f}%"
        )

        if confidence >= CONFIDENCE_THRESHOLD:

            self.update_word(label)

        if source == "Image":

            log_prediction(
                source="Image",
                predicted_sign=label,
                confidence=confidence
            )

    # ==================================================
    # WORD FORMATION
    # ==================================================

    def update_word(self, label):

        if label == "NOTHING":
            return

        if label == "SPACE":

            if self.word and not self.word.endswith(" "):
                self.word += " "

        elif label == "DEL":

            self.word = self.word[:-1]

        elif len(label) == 1 and label.isalpha():

            self.word += label

        self.word_label.config(
            text=self.word
        )

    def clear_word(self):

        self.word = ""
        self.last_word_label = None

        self.word_label.config(
            text=""
        )

    # ==================================================
    # IMAGE UPLOAD
    # ==================================================

    def upload_image(self):

        if not self.is_operating_time():

            messagebox.showwarning(
                "Restricted",
                "Image upload is available only from 6 PM to 10 PM."
            )

            return

        file_path = filedialog.askopenfilename(
            title="Select ASL Image",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp")
            ]
        )

        if not file_path:
            return

        try:

            image = Image.open(
                file_path
            ).convert("RGB")

            self.display_image(image)

            # Predictor returns THREE values.
            label, confidence, top_predictions = (
                self.predictor.predict(image)
            )

            self.update_prediction(
                label,
                confidence,
                "Image"
            )

        except Exception as error:

            messagebox.showerror(
                "Image Error",
                str(error)
            )

    # ==================================================
    # WEBCAM CONTROL
    # ==================================================

    def toggle_camera(self):

        if not self.is_operating_time():

            messagebox.showwarning(
                "Restricted",
                "Webcam is available only from 6 PM to 10 PM."
            )

            return

        if self.camera_running:

            self.stop_camera()

        else:

            self.start_camera()

    def start_camera(self):

        self.cap = cv2.VideoCapture(
            CAMERA_INDEX
        )

        if not self.cap.isOpened():

            self.cap.release()
            self.cap = None

            messagebox.showerror(
                "Camera Error",
                "Could not access the webcam. Check camera permissions."
            )

            return

        self.camera_running = True

        self.last_logged_label = None
        self.last_log_time = 0
        self.last_prediction_time = 0
        self.last_word_label = None

        self.last_camera_prediction = ("", 0.0)

        self.camera_button.config(
            text="Stop Webcam",
            bg="#C62828"
        )

        self.update_camera()

    def stop_camera(self):

        self.camera_running = False

        if self.cap is not None:

            self.cap.release()
            self.cap = None

        self.camera_button.config(
            text="Start Webcam",
            bg="#2E7D32"
        )

    # ==================================================
    # WEBCAM PROCESSING
    # ==================================================

    def update_camera(self):

        if not self.camera_running:
            return

        if not self.is_operating_time():

            self.stop_camera()
            return

        if self.cap is None:

            self.stop_camera()
            return

        success, frame = self.cap.read()

        if not success:

            self.stop_camera()

            messagebox.showerror(
                "Camera Error",
                "Unable to read webcam frame."
            )

            return

        # Mirror webcam image.
        frame = cv2.flip(frame, 1)

        current_time = datetime.now().timestamp()

        # Predict approximately every 0.3 seconds.
        if current_time - self.last_prediction_time >= 0.3:

            try:

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                pil_image = Image.fromarray(
                    rgb_frame
                )

                # Predictor returns THREE values.
                label, confidence, top_predictions = (
                    self.predictor.predict(pil_image)
                )

                self.last_camera_prediction = (
                    label,
                    confidence
                )

                self.last_prediction_time = current_time

                self.prediction_label.config(
                    text=label
                )

                self.confidence_label.config(
                    text=f"Confidence: {confidence:.2f}%"
                )

                if confidence >= CONFIDENCE_THRESHOLD:

                    # Add a letter only when the prediction
                    # changes from the previous accepted sign.
                    if label != self.last_word_label:

                        self.update_word(label)

                        self.last_word_label = label

                    # Avoid logging the same sign every frame.
                    if (
                        label != self.last_logged_label
                        or current_time - self.last_log_time >= LOG_INTERVAL
                    ):

                        log_prediction(
                            source="Webcam",
                            predicted_sign=label,
                            confidence=confidence
                        )

                        self.last_logged_label = label
                        self.last_log_time = current_time

                else:

                    self.last_word_label = None

            except Exception as error:

                self.stop_camera()

                messagebox.showerror(
                    "Prediction Error",
                    str(error)
                )

                return

        # Draw prediction on webcam frame.
        label, confidence = self.last_camera_prediction

        if label:

            cv2.putText(
                frame,
                f"{label} ({confidence:.1f}%)",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        webcam_image = Image.fromarray(
            frame_rgb
        )

        self.display_image(webcam_image)

        self.root.after(
            CAMERA_INTERVAL,
            self.update_camera
        )

    # ==================================================
    # CLOSE APPLICATION
    # ==================================================

    def close_application(self):

        self.stop_camera()

        self.root.destroy()


# ==================================================
# RUN APPLICATION
# ==================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = SignLanguageApp(root)

    root.mainloop()
