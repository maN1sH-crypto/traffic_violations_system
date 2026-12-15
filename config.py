import csv
import os
from datetime import datetime
import mysql.connector as mysql


STOP_LINE_Y      = 350          # vehicles must halt ABOVE this line on red
ZEBRA_TOP_Y      = 360          # top edge of the pedestrian crossing zone
ZEBRA_BOTTOM_Y   = 400          # bottom edge of the pedestrian crossing zone


penalized_vehicles   = set()   # vehicle IDs already flagged for red-light
zebra_violators      = set()   # vehicle IDs already flagged for zebra crossing
wrong_lane_violators = set()   # vehicle IDs already flagged for wrong lane


vehicle_start_positions = {}   # v_id → first-seen bottom-Y  (for wrong-lane)
previous_y_positions    = {}   # v_id → previous-frame bottom-Y (for motion)
vehicle_x_history       = {}   # v_id → list of centre-X values  (for wrong-lane)

# CSV output file
CSV_FILE = "traffic_violations.csv"

#  MySQL connection settings
DB_CONFIG = {
    "host":     os.getenv("TRAFFIC_DB_HOST", "localhost"),
    "user":     os.getenv("TRAFFIC_DB_USER", "root"),
    "password": os.getenv("TRAFFIC_DB_PASSWORD", ""),
    "database": os.getenv("TRAFFIC_DB_NAME", "traffic_system"),
}


# Logging helpers
def init_csv():
    """Creates the CSV file with headers if it doesn't exist yet."""
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Vehicle ID", "Violation Type", "License Plate"])


def log_to_csv(vehicle_id, violation_type, license_plate):
    """Appends a violation record to the local CSV file."""
    init_csv()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(CSV_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([timestamp, vehicle_id, violation_type,
                         license_plate if license_plate else "UNKNOWN"])


def log_to_mysql(vehicle_id, violation_type, license_plate):
    """Inserts a violation into MySQL (duplicates are silently skipped)."""
    try:
        conn   = mysql.connect(**DB_CONFIG)
        cursor = conn.cursor()
        query  = """
            INSERT IGNORE INTO violations (vehicle_id, violation_type, license_plate)
            VALUES (%s, %s, %s)
        """
        plate = license_plate if license_plate else "UNKNOWN"
        cursor.execute(query, (int(vehicle_id), violation_type, plate))
        conn.commit()
        cursor.close()
        conn.close()
    except Exception as e:
        print(f"Database Storage Error: {e}")


def reset_metrics():
    """Clears all in-memory tracking state between sessions."""
    global penalized_vehicles, zebra_violators, wrong_lane_violators
    global vehicle_start_positions, previous_y_positions, vehicle_x_history
    penalized_vehicles.clear()
    zebra_violators.clear()
    wrong_lane_violators.clear()
    vehicle_start_positions.clear()
    previous_y_positions.clear()
    vehicle_x_history.clear()
