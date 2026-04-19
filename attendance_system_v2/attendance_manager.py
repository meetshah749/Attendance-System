import csv
import os
from datetime import datetime

def save_attendance(class_name, lecture, present_list, all_students):
    os.makedirs("attendance_data", exist_ok=True)
    
    # Isolate data by Class AND Subject to prevent collision
    file_path = f"attendance_data/{class_name}_{lecture}.csv"

    date = datetime.now().strftime("%Y-%m-%d")

    file_exists = os.path.isfile(file_path)

    with open(file_path, "a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(["Date", "Lecture", "Student", "Status"])

        for student in all_students:
            status = "Present" if student in present_list else "Absent"
            writer.writerow([date, lecture, student, status])