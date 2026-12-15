
import cv2
import numpy as np
import easyocr
import os
from ultralytics import YOLO
import config

# ── Model & OCR initialisation
try:
    reader        = easyocr.Reader(["en"], gpu=False)
    vehicle_model = YOLO("yolov8n.pt")
    plate_model   = YOLO("license_plate_detector.pt")
except Exception as e:
    print(f"Engine Loading Exception: Check weights file. Details: {e}")

# YOLO class names that count as vehicles
VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck"}

# Wrong-lane: how many frames of upward movement before we flag
WRONG_LANE_FRAMES = 8
# Minimum upward pixel movement per frame to count as "moving up"
MIN_UP_MOVEMENT   = 3


# traffic-light colour
def get_traffic_light_color(crop_img):

    """Returns 'RED', 'GREEN', or 'UNKNOWN' for a cropped traffic-light image."""
    if crop_img is None or crop_img.size == 0:
        return "UNKNOWN"
    hsv      = cv2.cvtColor(crop_img, cv2.COLOR_BGR2HSV)
    mask_red = (
        cv2.inRange(hsv, np.array([0,   70, 50]), np.array([10,  255, 255])) +
        cv2.inRange(hsv, np.array([170, 70, 50]), np.array([180, 255, 255]))
    )
    mask_green = cv2.inRange(hsv, np.array([35, 70, 50]), np.array([85, 255, 255]))
    r_pix = cv2.countNonZero(mask_red)
    g_pix = cv2.countNonZero(mask_green)

    if r_pix > g_pix and r_pix > 15:
        return "RED"
    if g_pix > r_pix and g_pix > 15:
        return "GREEN"
    return "UNKNOWN"


# licence-plate OCR 
def read_plate_text(crop_img):
    """Returns the best plate-text guess, or '' if OCR confidence is too low."""
    if crop_img is None or crop_img.size == 0:
        return ""
    
    gray    = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    res     = reader.readtext(resized, paragraph=False)
    if res and res[0][2] > 0.4:

        return res[0][1].upper().replace(" ", "")
    return ""


#save proof image + log violation 
def _log_violation(frame, v_id, violation_type, plate_text):
    """Saves a proof screenshot and writes the record to CSV and MySQL."""
    output_folder  = "violation_proofs"

    os.makedirs(output_folder, exist_ok=True)

    image_filename = f"{output_folder}/car_{v_id}_{violation_type}.jpg"
    cv2.imwrite(image_filename, frame)

    print(f"  Saved proof image: {image_filename}")
    config.log_to_csv(v_id, violation_type, plate_text)
    config.log_to_mysql(v_id, violation_type, plate_text)



def _is_going_wrong_way(v_id, cx, cy, frame_width):
    # Initialise history list
    if v_id not in config.vehicle_x_history:
        config.vehicle_x_history[v_id] = []

    history = config.vehicle_x_history[v_id]
    history.append((cx, cy))

    # Keep only the last WRONG_LANE_FRAMES+1 entries
    if len(history) > WRONG_LANE_FRAMES + 1:
        history.pop(0)

    if len(history) < WRONG_LANE_FRAMES:
        return False  # not enough data yet

    # Count frames where the vehicle moved upward (cy decreased)
    upward_frames = sum(
        1 for i in range(1, len(history))
        if (history[i - 1][1] - history[i][1]) >= MIN_UP_MOVEMENT
    )

    # Vehicle must be on the right half and mostly moving upward
    on_right_half   = cx > frame_width // 2
    mostly_upward   = upward_frames >= WRONG_LANE_FRAMES - 2

    return on_right_half and mostly_upward


# ── Main per-frame processing function 
def process_frame(frame, is_stream=True, speed_obj=None):

    current_light_state = "UNKNOWN"
    original_frame      = frame.copy()

    # speed estimator 
    if is_stream and speed_obj:
        try:
            speed_results = speed_obj.process(frame)
            if hasattr(speed_results, "plot_im"):
                frame = speed_results.plot_im
        except Exception as e:
            print(f"Speed estimator error: {e}")

    
    results = vehicle_model.track(original_frame, persist=is_stream, verbose=False)

    if results[0].boxes is None:
        # Nothing detected – still draw lines and return
        _draw_zone_lines(frame, current_light_state)
        return frame

    boxes = results[0].boxes.xyxy.cpu().numpy()
    clss  = results[0].boxes.cls.cpu().numpy()
    ids   = (
        results[0].boxes.id.cpu().numpy()
        if (is_stream and results[0].boxes.id is not None)
        else np.zeros(len(clss))
    )

    frame_h, frame_w = frame.shape[:2]

    # Pass 1: find the traffic light and read its colour
    for box, cls in zip(boxes, clss):
        if vehicle_model.names[int(cls)] == "traffic light":
            x1, y1, x2, y2     = map(int, box)
            current_light_state = get_traffic_light_color(frame[y1:y2, x1:x2])
            lbl_color = (0, 0, 255) if current_light_state == "RED" else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), lbl_color, 2)
            cv2.putText(frame, f"Light: {current_light_state}",
                        (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, lbl_color, 2)
            break  # only need the first traffic light

    # Pass 2: evaluate each vehicle for violations 
    for box, cls, track_id in zip(boxes, clss, ids):
        name = vehicle_model.names[int(cls)]
        if name not in VEHICLE_CLASSES:
            continue

        x1, y1, x2, y2 = map(int, box)
        v_id = int(track_id)
        cx   = (x1 + x2) // 2   # horizontal centre of vehicle
        cy   = (y1 + y2) // 2   # vertical centre

        
        prev_y            = config.previous_y_positions.get(v_id, y2)
        movement_distance = y2 - prev_y   # positive = moving down (normal flow)
        if v_id != 0:
            config.previous_y_positions[v_id] = y2

        is_red_light_violation  = False
        is_zebra_violation      = False

        is_wrong_lane_violation = False
        detected_plate          = ""

        if current_light_state == "RED" and y2 > config.STOP_LINE_Y:
            if is_stream and movement_distance >= 3:
                if v_id not in config.penalized_vehicles and v_id != 0:
                    config.penalized_vehicles.add(v_id)
                    is_red_light_violation = True

       
        vehicle_in_zebra = (
            (config.ZEBRA_TOP_Y <= y1 <= config.ZEBRA_BOTTOM_Y) or
            (config.ZEBRA_TOP_Y <= y2 <= config.ZEBRA_BOTTOM_Y) or
            (y1 < config.ZEBRA_TOP_Y and y2 > config.ZEBRA_BOTTOM_Y)
        )
        if current_light_state == "RED" and vehicle_in_zebra:
            if is_stream and movement_distance >= 3:
                if v_id not in config.zebra_violators and v_id != 0:
                    config.zebra_violators.add(v_id)
                    is_zebra_violation = True

        
        if is_stream and v_id != 0:
            if _is_going_wrong_way(v_id, cx, y2, frame_w):
                if v_id not in config.wrong_lane_violators:
                    config.wrong_lane_violators.add(v_id)
                    is_wrong_lane_violation = True

        if is_red_light_violation or is_zebra_violation or is_wrong_lane_violation:
            proof_snapshot = frame.copy()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

            # Attempt licence-plate reading
            car_crop = original_frame[y1:y2, x1:x2]
            if car_crop.size > 0:
                p_res = plate_model(car_crop, verbose=False)
                if p_res[0].boxes is not None and len(p_res[0].boxes) > 0:
                    px1, py1, px2, py2 = map(int, p_res[0].boxes.xyxy.cpu().numpy()[0])
                    detected_plate = read_plate_text(car_crop[py1:py2, px1:px2])

            # Determine violation label 
            if is_red_light_violation:
                violation_type = "RED_LIGHT"
            elif is_zebra_violation:
                violation_type = "ZEBRA_CROSSING"
            else:
                violation_type = "WRONG_LANE"

            _log_violation(proof_snapshot, v_id, violation_type, detected_plate)

        # ── Persistent label for already-confirmed violators ───────────────
        all_violators = (
            config.penalized_vehicles |
            config.zebra_violators    |
            config.wrong_lane_violators
        )
        if v_id in all_violators:
            
            if v_id in config.penalized_vehicles:
                label_text  = f"RED LIGHT #{v_id}"
                label_color = (0, 0, 255)
            elif v_id in config.zebra_violators:
                label_text  = f"ZEBRA CROSS #{v_id}"
                label_color = (0, 128, 255)
            else:
                label_text  = f"WRONG LANE #{v_id}"
                label_color = (255, 0, 128)

            cv2.rectangle(frame, (x1, y1), (x2, y2), label_color, 2)
            cv2.putText(frame, label_text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, label_color, 2)
        else:
            # Normal bounding box for clean vehicles
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)
            cv2.putText(frame, f"{name} #{v_id}", (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

    
    _draw_zone_lines(frame, current_light_state)
    return frame


def _draw_zone_lines(frame, light_state):
    """Draws the stop line and the zebra-crossing zone onto the frame."""
    line_color = (0, 0, 255) if light_state == "RED" else (0, 255, 0)

    # Stop line
    cv2.line(frame,
             (0, config.STOP_LINE_Y),
             (frame.shape[1], config.STOP_LINE_Y),
             line_color, 2)
    cv2.putText(frame, "STOP LINE", (5, config.STOP_LINE_Y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, line_color, 2)

    # Zebra crossing zoneyellow dashed rectangle
    overlay = frame.copy()
    cv2.rectangle(overlay,
                  (0, config.ZEBRA_TOP_Y),
                  (frame.shape[1], config.ZEBRA_BOTTOM_Y),
                  (0, 255, 255), -1)
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
    cv2.rectangle(frame,
                  (0, config.ZEBRA_TOP_Y),
                  (frame.shape[1], config.ZEBRA_BOTTOM_Y),
                  (0, 200, 200), 2)
    cv2.putText(frame, "ZEBRA CROSSING",
                (5, config.ZEBRA_TOP_Y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 200), 2)
