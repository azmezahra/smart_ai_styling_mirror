import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
from tkinter import font as tkfont
from PIL import Image, ImageTk
import time
import os
from picamera2 import Picamera2

# ===================== PICAMERA2 SETUP =====================
picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "XBGR8888"}
)
picam2.configure(config)
picam2.start()
time.sleep(2)

# ===================== MEDIAPIPE =====================
mp_face_mesh = mp.solutions.face_mesh
mp_pose = mp.solutions.pose

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ===================== LOAD SHIRT =====================
script_dir = os.path.dirname(os.path.abspath(__file__))
tshirt_path = os.path.join(script_dir, "tshirt.png")
tshirt_png = cv2.imread(tshirt_path, cv2.IMREAD_UNCHANGED)
if tshirt_png is None:
    print("ERROR: tshirt.png not found.")
    exit()
print("Shirt loaded:", tshirt_png.shape)

# ===================== LANDMARKS =====================
LEFT_CHEEK  = [50, 101, 205, 207, 187, 123]
RIGHT_CHEEK = [280, 330, 425, 427, 411, 352]
OUTER_LIPS  = [61,146,91,181,84,17,314,405,321,375,291,308,
               324,318,402,317,14,87,178,88,95]

# ===================== STYLE DATA =====================
# Each undertone has:
#   palette   — (color_name, BGR) for shirt cycling
#   outfits   — full outfit combinations per occasion
#   avoid     — colors/styles to avoid
STYLE_DATA = {
    "Warm Undertone": {
        "palette": [
            ("Terracotta",    (42,  82, 190)),
            ("Warm Camel",    (71, 130, 195)),
            ("Olive Green",   (60, 128,  85)),
            ("Burnt Orange",  (30,  90, 210)),
            ("Golden Yellow", (30, 190, 220)),
        ],
        "outfits": [
            ("Casual Day",
             "Olive green cargo pants + white linen tee + tan sneakers",
             "Effortless everyday look that highlights your warm skin."),

            ("Office / Work",
             "Camel blazer + cream blouse + dark brown trousers",
             "Professional and polished — earth tones complement you perfectly."),

            ("Evening / Party",
             "Burnt orange wrap dress + gold accessories + nude heels",
             "Warm metallics and rich tones make you glow under evening lights."),

            ("Casual Weekend",
             "Mustard yellow knit top + beige wide-leg jeans + white sneakers",
             "Trendy 2025 combo that suits warm undertones beautifully."),

            ("Formal / Wedding",
             "Deep rust or copper lehenga / gown + antique gold jewellery",
             "Rich warm tones create a stunning formal statement."),
        ],
        "avoid": [
            "Icy pastels (baby blue, mint green)",
            "Cool silver or platinum jewellery",
            "Bubblegum or hot pink",
            "Stark white — opt for off-white or cream instead",
        ]
    },

    "Cool Undertone": {
        "palette": [
            ("Royal Blue",   (180,  60,  60)),
            ("Dusty Rose",   (150, 130, 210)),
            ("Lavender",     (210, 160, 180)),
            ("Slate Gray",   (150, 130, 120)),
            ("Emerald Green",(80,  160,  50)),
        ],
        "outfits": [
            ("Casual Day",
             "Lavender oversized shirt + light gray straight jeans + white sneakers",
             "Cool pastel tones bring out your natural cool undertone freshness."),

            ("Office / Work",
             "Royal blue blazer + white shirt + charcoal trousers",
             "Classic power dressing that complements cool skin tones."),

            ("Evening / Party",
             "Emerald green satin dress + silver drop earrings + nude heels",
             "Jewel tones against cool skin create a striking, elegant look."),

            ("Casual Weekend",
             "Dusty rose hoodie + slate gray joggers + white sneakers",
             "Soft cool tones for a relaxed weekend vibe."),

            ("Formal / Wedding",
             "Sapphire blue or plum gown / lehenga + platinum or silver jewellery",
             "Deep cool jewel tones create a regal formal appearance."),
        ],
        "avoid": [
            "Warm oranges, rust, or terracotta",
            "Mustard or golden yellow",
            "Warm brown or camel tones",
            "Tomato red — opt for berry or wine red instead",
        ]
    },

    "Neutral Undertone": {
        "palette": [
            ("Mocha Mousse",  (90,  110, 160)),
            ("Soft White",    (230, 235, 240)),
            ("Sage Green",    (130, 170, 140)),
            ("Warm Taupe",    (140, 155, 175)),
            ("Muted Mauve",   (160, 130, 170)),
        ],
        "outfits": [
            ("Casual Day",
             "Sage green linen shirt + white wide-leg trousers + tan sandals",
             "Neutral undertones can wear both warm and cool tones — this blend is perfect."),

            ("Office / Work",
             "Warm taupe blazer + soft white blouse + charcoal tailored pants",
             "Versatile neutrals that look clean and professional on you."),

            ("Evening / Party",
             "Muted mauve satin midi dress + gold or rose gold jewellery",
             "Soft muted tones flatter neutral undertones elegantly."),

            ("Casual Weekend",
             "Mocha mousse knit top + beige mom jeans + white sneakers",
             "2025 trending Mocha Mousse — Pantone color of the year — suits you perfectly."),

            ("Formal / Wedding",
             "Champagne or blush pink gown / lehenga + rose gold accessories",
             "Soft warm neutrals create a timeless formal look for you."),
        ],
        "avoid": [
            "Neon or overly bright statement colors",
            "Very heavy black head-to-toe looks",
            "High contrast clashing color combinations",
        ]
    }
}

# ===================== GLOBAL STATE =====================
undertone_locked    = False
undertone           = None
undertone_samples   = []
palette_colors      = []
start_time          = time.time()
shirt_color_index   = 0
last_shirt_change   = time.time()
outfit_index        = 0
last_outfit_change  = time.time()

# ===================== UNDERTONE DETECTION =====================
def detect_undertone(frame, landmarks):
    h, w, _ = frame.shape
    pts = [(int(landmarks[i].x*w), int(landmarks[i].y*h)) for i in LEFT_CHEEK]
    x, y, bw, bh = cv2.boundingRect(np.array(pts))
    region = frame[y:y+bh, x:x+bw]
    if region.size == 0:
        return None
    lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    return np.mean(a), np.mean(b)

def lock_undertone():
    global undertone, palette_colors
    avg_a = np.mean([x[0] for x in undertone_samples])
    avg_b = np.mean([x[1] for x in undertone_samples])
    if avg_b > avg_a:
        undertone = "Warm Undertone"
    elif avg_a > avg_b:
        undertone = "Cool Undertone"
    else:
        undertone = "Neutral Undertone"
    palette_colors = STYLE_DATA[undertone]["palette"]

# ===================== MAKEUP =====================
def apply_blush(frame, landmarks):
    h, w, _ = frame.shape
    overlay = frame.copy()
    for cheek in [LEFT_CHEEK, RIGHT_CHEEK]:
        pts = [(int(landmarks[i].x*w), int(landmarks[i].y*h)) for i in cheek]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [np.array(pts)], 255)
        mask = cv2.GaussianBlur(mask, (25, 25), 20)
        color = np.zeros_like(frame)
        color[:] = (80, 80, 200)
        alpha = (mask/255.0)*0.35
        alpha = np.dstack([alpha]*3)
        overlay = overlay*(1-alpha)+color*alpha
    return overlay.astype(np.uint8)

def apply_lipstick(frame, landmarks):
    h, w, _ = frame.shape
    pts = [(int(landmarks[i].x*w), int(landmarks[i].y*h)) for i in OUTER_LIPS]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(pts)], 255)
    mask = cv2.GaussianBlur(mask, (15, 15), 10)
    color = np.zeros_like(frame)
    color[:] = (40, 30, 150)
    alpha = (mask/255.0)*0.6
    alpha = np.dstack([alpha]*3)
    return (frame*(1-alpha)+color*alpha).astype(np.uint8)

# ===================== SHIRT OVERLAY =====================
def apply_shirt(frame, pose_landmarks):
    global shirt_color_index, last_shirt_change

    h, w, _ = frame.shape
    lm = pose_landmarks.landmark

    ls = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
    rs = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
    lh = lm[mp_pose.PoseLandmark.LEFT_HIP]

    if ls.visibility < 0.4 or rs.visibility < 0.4:
        return frame

    x1, y1 = int(ls.x * w), int(ls.y * h)
    x2, y2 = int(rs.x * w), int(rs.y * h)
    hip_y   = int(lh.y * h)

    shoulder_width = abs(x2 - x1)
    if shoulder_width < 40:
        return frame

    scale = shoulder_width / tshirt_png.shape[1] * 1.7
    new_w = int(tshirt_png.shape[1] * scale)
    new_h = int(tshirt_png.shape[0] * scale)
    if new_w <= 0 or new_h <= 0:
        return frame

    resized  = cv2.resize(tshirt_png, (new_w, new_h))
    shirt_rgb = resized[:, :, :3]
    alpha_ch  = resized[:, :, 3] / 255.0

    # Cycle shirt color every 3 seconds
    if undertone_locked and len(palette_colors) > 0:
        if time.time() - last_shirt_change > 3:
            shirt_color_index = (shirt_color_index + 1) % len(palette_colors)
            last_shirt_change = time.time()
        _, bgr = palette_colors[shirt_color_index]
        colored_shirt = shirt_rgb.copy()
        mask = alpha_ch > 0.1
        colored_shirt[mask] = [bgr[0], bgr[1], bgr[2]]
        colored_shirt = cv2.addWeighted(colored_shirt, 0.85, shirt_rgb, 0.15, 0)
    else:
        colored_shirt = shirt_rgb.copy()

    alpha_3ch = np.dstack([alpha_ch] * 3)

    center_x = (x1 + x2) // 2
    top_y    = y1 - int(new_h * 0.2)
    mid_limit = hip_y - int((hip_y - y1) * 0.3)

    x_start = max(0, center_x - new_w // 2)
    y_start = max(0, top_y)
    x_end   = min(w, x_start + new_w)
    y_end   = min(h, min(top_y + new_h, mid_limit))

    if x_end <= x_start or y_end <= y_start:
        return frame

    crop_h = y_end - y_start
    crop_w = x_end - x_start

    shirt_crop = colored_shirt[0:crop_h, 0:crop_w]
    alpha_crop = alpha_3ch[0:crop_h, 0:crop_w]
    roi        = frame[y_start:y_end, x_start:x_end]

    if roi.shape[:2] != shirt_crop.shape[:2]:
        return frame

    blended = roi * (1 - alpha_crop) + shirt_crop * alpha_crop
    frame[y_start:y_end, x_start:x_end] = blended.astype(np.uint8)
    return frame

# ===================== UI =====================
root = tk.Tk()
root.title("AI Stylist Mirror")
root.geometry("1280x720")
root.configure(bg="#1a1a2e")

main_frame = tk.Frame(root, bg="#1a1a2e")
main_frame.pack(fill="both", expand=True)

camera_label = tk.Label(main_frame, bg="#1a1a2e")
camera_label.pack(side="left", expand=True)

# Scrollable side panel
side_canvas = tk.Canvas(main_frame, width=360, bg="#1a1a2e",
                         highlightthickness=0)
scrollbar = tk.Scrollbar(main_frame, orient="vertical",
                          command=side_canvas.yview)
side_panel = tk.Frame(side_canvas, bg="#1a1a2e", width=340)

side_panel.bind("<Configure>",
    lambda e: side_canvas.configure(
        scrollregion=side_canvas.bbox("all")))

side_canvas.create_window((0, 0), window=side_panel, anchor="nw")
side_canvas.configure(yscrollcommand=scrollbar.set)

side_canvas.pack(side="right", fill="y")
scrollbar.pack(side="right", fill="y")

# Header
tk.Label(side_panel, text="✦ AI STYLIST ✦",
         font=("Arial", 14, "bold"), fg="#e0c080",
         bg="#1a1a2e").pack(pady=(15, 5))

info_label = tk.Label(side_panel, text="Scanning your undertone...",
                       font=("Arial", 11), fg="#aaaaaa",
                       bg="#1a1a2e", justify="center")
info_label.pack(pady=5)

current_color_label = tk.Label(side_panel, text="",
                                font=("Arial", 9, "italic"),
                                fg="#888888", bg="#1a1a2e")
current_color_label.pack(pady=2)

# Outfit display frame — updated every few seconds
outfit_frame = tk.Frame(side_panel, bg="#1a1a2e")
outfit_frame.pack(fill="x", padx=10, pady=5)

def build_side_panel():
    """Build the full recommendation panel after undertone is locked."""
    # Clear existing widgets below info_label
    for widget in side_panel.winfo_children():
        if widget not in (info_label, current_color_label, outfit_frame):
            widget.destroy()

    data = STYLE_DATA[undertone]

    # --- Undertone badge ---
    info_label.config(text=f"✦ {undertone} ✦",
                      font=("Arial", 13, "bold"), fg="#e0c080")

    # --- Color palette ---
    tk.Label(side_panel, text="YOUR COLORS",
             font=("Arial", 9, "bold"), fg="#666666",
             bg="#1a1a2e").pack(pady=(12, 3))

    for name, bgr in data["palette"]:
        r, g, b = bgr[2], bgr[1], bgr[0]
        row = tk.Frame(side_panel, bg="#1a1a2e")
        row.pack(fill="x", padx=12, pady=2)
        tk.Frame(row, bg=f'#{r:02x}{g:02x}{b:02x}',
                 width=28, height=20).pack(side="left", padx=(0, 8))
        tk.Label(row, text=name, font=("Arial", 10),
                 fg="#dddddd", bg="#1a1a2e", anchor="w").pack(side="left")

    # --- Outfit recommendations ---
    tk.Label(side_panel, text="OUTFIT RECOMMENDATIONS",
             font=("Arial", 9, "bold"), fg="#666666",
             bg="#1a1a2e").pack(pady=(16, 3))

    for occasion, combo, tip in data["outfits"]:
        card = tk.Frame(side_panel, bg="#2a2a3e",
                        relief="flat", bd=0)
        card.pack(fill="x", padx=10, pady=4)

        tk.Label(card, text=f"  {occasion}",
                 font=("Arial", 9, "bold"), fg="#e0c080",
                 bg="#2a2a3e", anchor="w").pack(fill="x", pady=(6, 1))

        tk.Label(card, text=combo,
                 font=("Arial", 9), fg="#cccccc",
                 bg="#2a2a3e", anchor="w", justify="left",
                 wraplength=300).pack(fill="x", padx=8, pady=(0, 2))

        tk.Label(card, text=f"💡 {tip}",
                 font=("Arial", 8, "italic"), fg="#888888",
                 bg="#2a2a3e", anchor="w", justify="left",
                 wraplength=300).pack(fill="x", padx=8, pady=(0, 6))

    # --- Avoid ---
    tk.Label(side_panel, text="AVOID",
             font=("Arial", 9, "bold"), fg="#cc4444",
             bg="#1a1a2e").pack(pady=(14, 3))

    for a in data["avoid"]:
        tk.Label(side_panel, text=f"✗  {a}",
                 font=("Arial", 9), fg="#cc6666",
                 bg="#1a1a2e", anchor="w", justify="left",
                 wraplength=320).pack(fill="x", padx=12, pady=1)

    tk.Label(side_panel, text="",
             bg="#1a1a2e").pack(pady=10)

# ===================== MAIN LOOP =====================
def update_frame():
    global undertone_locked, outfit_index, last_outfit_change

    frame = picam2.capture_array("main")
    frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
    frame = cv2.flip(frame, 1)
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results_face = face_mesh.process(rgb)
    if results_face.multi_face_landmarks:
        for face_lm in results_face.multi_face_landmarks:

            if not undertone_locked:
                val = detect_undertone(frame, face_lm.landmark)
                if val:
                    undertone_samples.append(val)
                if time.time() - start_time > 3 and len(undertone_samples) > 5:
                    lock_undertone()
                    undertone_locked = True
                    build_side_panel()

            frame = apply_blush(frame, face_lm.landmark)
            frame = apply_lipstick(frame, face_lm.landmark)

    results_pose = pose.process(rgb)
    if results_pose.pose_landmarks:
        frame = apply_shirt(frame, results_pose.pose_landmarks)
        if undertone_locked and len(palette_colors) > 0:
            current_color_label.config(
                text=f"Showing: {palette_colors[shirt_color_index][0]}"
            )

    img   = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    imgtk = ImageTk.PhotoImage(image=img)
    camera_label.imgtk = imgtk
    camera_label.configure(image=imgtk)

    root.after(10, update_frame)

def exit_app(event=None):
    picam2.stop()
    root.destroy()

root.bind("<Escape>", exit_app)
update_frame()
root.mainloop()
