import cv2
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
from ultralytics.solutions import SpeedEstimator
import config
import detection_modules


class TrafficDashboard:
    def __init__(self, window, title):
        self.window = window
        self.window.title(title)
        self.window.geometry("1200x720")
        self.window.configure(bg="#1c1c22")

        self.cap       = None
        self.speed_obj = None
        self.setup_layout()

    # UI 
    def setup_layout(self):
        """Builds the sidebar control panel and the main video viewport."""
        sidebar = tk.Frame(self.window, bg="#252530", width=260, height=720)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        sidebar.pack_propagate(False)

        tk.Label(sidebar, text="CONTROL HUD",
                 font=("Arial", 15, "bold"), fg="#ffffff", bg="#252530"
                 ).pack(pady=20)

        btn_cfg = dict(font=("Arial", 11), fg="white", width=22, height=2)
        tk.Button(sidebar, text="  Open Live Webcam",
                  command=self.load_webcam, bg="#e07a5f", **btn_cfg).pack(pady=6)
        tk.Button(sidebar, text="  Upload Video File",
                  command=self.load_video,  bg="#3d5a80", **btn_cfg).pack(pady=6)
        tk.Button(sidebar, text="  Upload Image File",
                  command=self.load_image,  bg="#2a9d8f", **btn_cfg).pack(pady=6)
        tk.Button(sidebar, text="  Stop Current Feed",
                  command=self.kill_feed,   bg="#e63946",
                  font=("Arial", 11, "bold"), fg="white", width=22, height=1
                  ).pack(pady=20)

        # Violation counter display — now includes Zebra count
        self.hud_txt = tk.Label(
            sidebar,
            text="VIOLATION LOG\n\nRed Light:      0\nZebra Cross:  0\nWrong Lane:  0",
            font=("Arial", 12), fg="#ced4da", bg="#252530", justify=tk.LEFT
        )
        self.hud_txt.pack(side=tk.BOTTOM, pady=40)

        # Main video viewport
        self.viewport = tk.Label(self.window, bg="#0b0b0d")
        self.viewport.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH,
                           padx=10, pady=10)

    def load_image(self):
        self.kill_feed()
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png")])
        if path:
            frame     = cv2.imread(path)
            processed = detection_modules.process_frame(
                frame, is_stream=False, speed_obj=None)
            self.render_to_canvas(processed)
            self._refresh_hud()

    def load_video(self):
        self.kill_feed()
        path = filedialog.askopenfilename(
            filetypes=[("Videos", "*.mp4 *.avi *.mov")])
        if path:
            self.cap = cv2.VideoCapture(path)
            self.init_speed_tracker()
            self.stream_update_loop()

    def load_webcam(self):
        self.kill_feed()
        self.cap = cv2.VideoCapture(0)
        self.init_speed_tracker()
        self.stream_update_loop()

    def init_speed_tracker(self):
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        region_pts = [
            (0, config.STOP_LINE_Y),
            (w, config.STOP_LINE_Y),
            (w, config.STOP_LINE_Y + 40),
            (0, config.STOP_LINE_Y + 40),
        ]
        self.speed_obj = SpeedEstimator(
            model="yolov8n.pt", region=region_pts,
            classes=[2, 3, 5, 7], show=False)

   
    def kill_feed(self):
        """Releases the video capture and resets all tracking state."""
        if self.cap:
            self.cap.release()
            self.cap = None
        config.reset_metrics()
        self._refresh_hud()

  
    def stream_update_loop(self):
        """Reads, processes, and displays one frame; reschedules itself."""
        if self.cap and self.cap.isOpened():
            success, frame = self.cap.read()
            if success:
                processed = detection_modules.process_frame(
                    frame, is_stream=True, speed_obj=self.speed_obj)
                self.render_to_canvas(processed)
                self._refresh_hud()
                self.viewport.after(10, self.stream_update_loop)
            else:
                self.kill_feed()

    
    def render_to_canvas(self, bgr_img):
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_img).resize((860, 600),
                                                   Image.Resampling.LANCZOS)
        img_tk            = ImageTk.PhotoImage(image=pil_img)
        self.viewport.img_tk = img_tk
        self.viewport.config(image=img_tk)

    
    def _refresh_hud(self):
        red_count   = len(config.penalized_vehicles)
        zebra_count = len(config.zebra_violators)
        wrong_count = len(config.wrong_lane_violators)
        self.hud_txt.config(
            text=(
                f"VIOLATION LOG\n\n"
                f"Red Light:      {red_count}\n"
                f"Zebra Cross:  {zebra_count}\n"
                f"Wrong Lane:  {wrong_count}"
            )
        )


if __name__ == "__main__":
    root = tk.Tk()
    app  = TrafficDashboard(
        root, "Multi-Inference Modular Traffic Enforcement Dashboard")
    root.mainloop()
