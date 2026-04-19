import customtkinter as ctk
from tkinter import messagebox
import json
import cv2
import face_recognition
import numpy as np
import os
import csv
import glob
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from attendance_manager import save_attendance

# ========= THEME =========
BG = "#1A1B26"
CARD = "#24283B"
PRIMARY = "#7AA2F7"
TEXT = "#FFFFFF"
TEXT_MUTED = "#A9B1D6"

ctk.set_appearance_mode("dark")

# ========= LOAD DATA =========
with open("students.json") as f:
    students_data = json.load(f)

with open("teachers.json") as f:
    teachers = json.load(f)

if os.path.exists("student_credentials.json"):
    with open("student_credentials.json", encoding="utf-8") as f:
        student_credentials = json.load(f)
else:
    student_credentials = {}

if os.path.exists("timetable.json"):
    with open("timetable.json", encoding="utf-8") as f:
        timetable_data = json.load(f)
else:
    timetable_data = {}

if os.path.exists("reminders.json"):
    with open("reminders.json", encoding="utf-8") as f:
        reminders_data = json.load(f)
else:
    reminders_data = {}

current_teacher = None
current_teacher_email = None
current_student = None
current_student_class = None

# ========= NAME NORMALIZER =========
def normalize(name):
    return name.lower().replace(" ", "").replace("_", "")

# ========= FACE =========
def load_faces():
    encodings, names = [], []
    for file in os.listdir("images"):
        path = f"images/{file}"
        img = cv2.imread(path)
        if img is None: continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face_enc = face_recognition.face_encodings(rgb)
        if len(face_enc) == 0: continue
        encodings.append(face_enc[0])
        names.append(os.path.splitext(file)[0])
    return encodings, names

# ========= ATTENDANCE CAMERA =========
def run_attendance(cls, subject):
    encodings, names = load_faces()
    if len(encodings) == 0:
        messagebox.showerror("Error", "No face data found!")
        return

    cap = cv2.VideoCapture(0)
    cap.set(3, 1280)
    cap.set(4, 720)
    present = set()
    verification_counts = {}
    REQUIRED_FRAMES = 5
    messagebox.showinfo("Info", "Press ENTER to stop")

    while True:
        ret, frame = cap.read()
        if not ret: break

        small = cv2.resize(frame, (0,0), None, 0.25, 0.25)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        faces = face_recognition.face_locations(rgb)
        encodes = face_recognition.face_encodings(rgb, faces)

        for encode, faceLoc in zip(encodes, faces):
            matches = face_recognition.compare_faces(encodings, encode, tolerance=0.50) 
            faceDis = face_recognition.face_distance(encodings, encode)

            if len(faceDis) == 0: continue
            idx = np.argmin(faceDis)

            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4

            if matches[idx]:
                detected = names[idx]
                matched_in_class = False

                for student in students_data[cls]:
                    if normalize(student) == normalize(detected):
                        matched_in_class = True
                        
                        if student not in verification_counts:
                            verification_counts[student] = 0
                        verification_counts[student] += 1
                        
                        if verification_counts[student] >= REQUIRED_FRAMES:
                            present.add(student)
                            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                            cv2.putText(frame, student, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                        else:
                            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,255), 2)
                            cv2.putText(frame, f"Scanning... {verification_counts[student]}/{REQUIRED_FRAMES}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
                        break
                
                if not matched_in_class:
                    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,0,255), 2)
                    cv2.putText(frame, "Not in Roster", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            else:
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,0,255), 2)
                cv2.putText(frame, "Unknown", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

        cv2.imshow("Attendance Camera", frame)
        if cv2.waitKey(1) == 13: break

    cap.release()
    cv2.destroyAllWindows()

    all_students = students_data[cls]
    missing = list(set(all_students) - set(present))
    show_missing_ui(cls, subject, present, missing, all_students)

# ========= CONTENT CLEAR =========
def clear_content():
    for w in content_frame.winfo_children(): w.destroy()

def clear_student_content():
    for w in student_content_frame.winfo_children(): w.destroy()

# ========= MISSING UI =========
def show_missing_ui(cls, subject, present, missing, all_students):
    show_frame("dashboard")
    clear_content()

    frame = ctk.CTkScrollableFrame(content_frame, fg_color="transparent")
    frame.pack(fill="both", expand=True, padx=40, pady=40)

    selected = set(present)

    ctk.CTkLabel(frame, text="Manual Attendance Fallback",
                 font=("Segoe UI", 24, "bold"), text_color=TEXT).pack(pady=(0, 20), anchor="w")

    def toggle(name):
        if name in selected: selected.remove(name)
        else: selected.add(name)

    for m in missing:
        cb = ctk.CTkCheckBox(frame, text=m, font=("Segoe UI", 16),
                             fg_color=PRIMARY, text_color=TEXT, hover_color="#5a82c7",
                             command=lambda s=m: toggle(s))
        cb.pack(anchor="w", pady=8)

    def submit():
        save_attendance(cls, subject, list(selected), all_students)
        messagebox.showinfo("Done", "Attendance Saved")
        load_dashboard_home()

    ctk.CTkButton(frame, text="Submit Final Attendance", fg_color=PRIMARY, 
                  hover_color="#5a82c7", text_color="#1A1B26", font=("Segoe UI", 16, "bold"),
                  height=45, corner_radius=8, command=submit).pack(pady=30, anchor="w")

# ========= APP =========
app = ctk.CTk()
app.geometry("1100x700")
app.title("Face Recognition Attendance System")
app.configure(fg_color=BG)

frames = {}

def show_frame(name):
    frames[name].tkraise()

# ========= LOGIN =========
login_frame = ctk.CTkFrame(app, fg_color=BG)
login_frame.place(relwidth=1, relheight=1)
frames["login"] = login_frame

card = ctk.CTkFrame(login_frame, width=450, height=550, fg_color=CARD, corner_radius=20)
card.place(relx=0.5, rely=0.5, anchor="center")

ctk.CTkLabel(card, text="Welcome Back", font=("Segoe UI", 32, "bold"), text_color=TEXT).pack(pady=(40, 5))
ctk.CTkLabel(card, text="Access your portal", font=("Segoe UI", 14), text_color=TEXT_MUTED).pack(pady=(0, 20))

tabs = ctk.CTkTabview(card, width=380, height=350, fg_color="transparent", text_color=TEXT, 
                      segmented_button_selected_color=PRIMARY, segmented_button_selected_hover_color="#5a82c7")
tabs.pack(pady=10)

t_tab = tabs.add("Teacher")
s_tab = tabs.add("Student")

# Teacher Login Tab
email = ctk.CTkEntry(t_tab, placeholder_text="Email", width=320, height=45, font=("Segoe UI", 14), 
                     corner_radius=8, border_color=PRIMARY, fg_color="#1F2335")
email.pack(pady=15)

password = ctk.CTkEntry(t_tab, placeholder_text="Password", show="*", width=320, height=45, font=("Segoe UI", 14),
                        corner_radius=8, border_color=PRIMARY, fg_color="#1F2335")
password.pack(pady=15)

def teacher_login():
    global current_teacher, current_teacher_email
    if email.get() in teachers and teachers[email.get()]["password"] == password.get():
        current_teacher_email = email.get()
        current_teacher = teachers[current_teacher_email]
        setup_dashboard()
        show_frame("dashboard")
    else:
        messagebox.showerror("Error", "Invalid Login")

ctk.CTkButton(t_tab, text="Login as Teacher", width=320, height=45,
              fg_color=PRIMARY, hover_color="#5a82c7", text_color="#1A1B26", font=("Segoe UI", 16, "bold"),
              corner_radius=8, command=teacher_login).pack(pady=30)

# Student Login Tab
s_username = ctk.CTkEntry(s_tab, placeholder_text="Username or Email", width=320, height=45, font=("Segoe UI", 14), 
                     corner_radius=8, border_color=PRIMARY, fg_color="#1F2335")
s_username.pack(pady=15)

s_password = ctk.CTkEntry(s_tab, placeholder_text="Password", show="*", width=320, height=45, font=("Segoe UI", 14),
                        corner_radius=8, border_color=PRIMARY, fg_color="#1F2335")
s_password.pack(pady=15)

def student_login():
    global current_student, current_student_class
    uname_or_email = s_username.get()
    pwd = s_password.get()
    
    logged_in_name = None
    logged_in_class = None
    
    for s_name, data in student_credentials.items():
        if (s_name == uname_or_email or data.get("email") == uname_or_email):
            if data.get("password") == pwd:
                logged_in_name = s_name
                logged_in_class = data.get("class")
                break

    if logged_in_name:
        current_student = logged_in_name
        current_student_class = logged_in_class
        setup_student_dashboard()
        show_frame("student_dashboard")
    else:
        messagebox.showerror("Error", "Invalid Student Login")

ctk.CTkButton(s_tab, text="Login as Student", width=320, height=45,
              fg_color=PRIMARY, hover_color="#5a82c7", text_color="#1A1B26", font=("Segoe UI", 16, "bold"),
              corner_radius=8, command=student_login).pack(pady=30)

# ========= TEACHER DASHBOARD =========
dashboard = ctk.CTkFrame(app, fg_color=BG)
dashboard.place(relwidth=1, relheight=1)
frames["dashboard"] = dashboard

sidebar_frame = ctk.CTkFrame(dashboard, width=250, corner_radius=0, fg_color=CARD)
sidebar_frame.pack(side="left", fill="y")
sidebar_frame.pack_propagate(False)

content_frame = ctk.CTkFrame(dashboard, fg_color=BG, corner_radius=0)
content_frame.pack(side="right", fill="both", expand=True)

def setup_dashboard():
    for w in sidebar_frame.winfo_children(): w.destroy()
    ctk.CTkLabel(sidebar_frame, text="Attendance\nSystem", font=("Segoe UI", 24, "bold"), text_color=PRIMARY, 
                 justify="left").pack(pady=(40, 10), padx=20, anchor="w")
    ctk.CTkLabel(sidebar_frame, text=f"Hi, {current_teacher['name']}", font=("Segoe UI", 14), 
                 text_color=TEXT_MUTED).pack(pady=(0, 40), padx=20, anchor="w")

    def create_nav_btn(text, cmd):
        ctk.CTkButton(sidebar_frame, text=text, fg_color="transparent", text_color=TEXT, hover_color="#1F2335",
                      anchor="w", font=("Segoe UI", 15), height=40, command=cmd).pack(fill="x", padx=10, pady=5)

    create_nav_btn("Teacher Dashboard", load_dashboard_home)
    create_nav_btn("Mark Attendance", load_mark)
    create_nav_btn("Manual Attendance", manual_attendance)
    create_nav_btn("View Attendance", view_attendance)
    create_nav_btn("Register Student", register_student)
    ctk.CTkButton(sidebar_frame, text="Logout", fg_color="#F7768E", hover_color="#db667b", text_color="#1A1B26",
                  font=("Segoe UI", 15, "bold"), height=40, command=lambda: show_frame("login")).pack(side="bottom", fill="x", padx=20, pady=30)
    load_dashboard_home()

def load_dashboard_home():
    clear_content()
    ctk.CTkLabel(content_frame, text="Dashboard Overview", font=("Segoe UI", 28, "bold"), text_color=TEXT).pack(pady=(40, 20), padx=40, anchor="w")

    taken_lectures = set()
    perfect_attendance = []
    
    for cls, subjects in current_teacher["classes"].items():
        stu_presences = {s: 0 for s in students_data.get(cls, [])}
        total_class_lecs = 0
        for sub in subjects:
            fpath = f"attendance_data/{cls}_{sub}.csv"
            if os.path.exists(fpath):
                unique_lecs = set()
                with open(fpath, "r", encoding="utf-8") as f:
                    reader = csv.reader(f)
                    next(reader, None)
                    for row in reader:
                        if len(row) >= 4:
                            date, lecture, student, status = row
                            unique_lecs.add(date) 
                            taken_lectures.add((cls, sub, date))
                            if status == "Present" and student in stu_presences:
                                stu_presences[student] += 1
                total_class_lecs += len(unique_lecs)
        
        if total_class_lecs > 0:
            for s, pres in stu_presences.items():
                if pres == total_class_lecs: perfect_attendance.append(f"{cls} - {s}")

    stats_frame = ctk.CTkFrame(content_frame, fg_color="transparent")
    stats_frame.pack(fill="x", padx=40, pady=10)

    card1 = ctk.CTkFrame(stats_frame, fg_color=CARD, corner_radius=15, height=120)
    card1.pack(side="left", fill="x", expand=True, padx=(0, 10))
    ctk.CTkLabel(card1, text="Total Lectures Driven", font=("Segoe UI", 16), text_color=TEXT_MUTED).pack(pady=(20, 5))
    ctk.CTkLabel(card1, text=str(len(taken_lectures)), font=("Segoe UI", 36, "bold"), text_color=PRIMARY).pack(pady=(0, 20))

    card2 = ctk.CTkFrame(stats_frame, fg_color=CARD, corner_radius=15, height=120)
    card2.pack(side="left", fill="x", expand=True, padx=(10, 0))
    schedule_text = ", ".join([f"{c} ({len(s)} sub)" for c, s in current_teacher["classes"].items()])
    if not schedule_text: schedule_text = "No Classes"
    ctk.CTkLabel(card2, text="Assigned Classes", font=("Segoe UI", 16), text_color=TEXT_MUTED).pack(pady=(20, 5))
    ctk.CTkLabel(card2, text=schedule_text, font=("Segoe UI", 20, "bold"), text_color=PRIMARY).pack(pady=(10, 20))

    split_frame = ctk.CTkFrame(content_frame, fg_color="transparent")
    split_frame.pack(fill="both", expand=True, padx=40, pady=10)
    
    rem_frame = ctk.CTkFrame(split_frame, fg_color=CARD, corner_radius=15)
    rem_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))
    ctk.CTkLabel(rem_frame, text="Quick Reminders", font=("Segoe UI", 18, "bold"), text_color=TEXT).pack(pady=10)
    
    rem_text = ctk.CTkTextbox(rem_frame, fg_color="#1F2335", text_color=TEXT, font=("Segoe UI", 14), corner_radius=10)
    rem_text.pack(fill="both", expand=True, padx=20, pady=(0, 10))
    saved_rem = reminders_data.get(current_teacher_email, "")
    rem_text.insert("1.0", saved_rem)
    
    def save_rem():
        txt = rem_text.get("1.0", "end-1c")
        reminders_data[current_teacher_email] = txt
        with open("reminders.json", "w", encoding="utf-8") as f: json.dump(reminders_data, f, indent=4)
        messagebox.showinfo("Saved", "Reminder updated!")
        
    ctk.CTkButton(rem_frame, text="Save Notes", command=save_rem, fg_color=PRIMARY, text_color="#1A1B26").pack(pady=(0, 20))

    perf_frame = ctk.CTkScrollableFrame(split_frame, fg_color=CARD, corner_radius=15)
    perf_frame.pack(side="right", fill="both", expand=True, padx=(10, 0))
    ctk.CTkLabel(perf_frame, text="Perfect Attendance", font=("Segoe UI", 18, "bold"), text_color=TEXT).pack(pady=10)
    
    if not perfect_attendance:
        ctk.CTkLabel(perf_frame, text="No flawless records found.", text_color=TEXT_MUTED).pack(pady=20)
    else:
        for p in perfect_attendance:
            ctk.CTkLabel(perf_frame, text=f"\u2605 {p}", text_color="#10B981", font=("Segoe UI", 14, "bold")).pack(anchor="w", padx=20, pady=2)


# ========= MARK =========
def load_mark():
    clear_content()
    ctk.CTkLabel(content_frame, text="Timetable - Select Lecture to Scan", font=("Segoe UI", 28, "bold"), text_color=TEXT).pack(pady=(40, 5), padx=40, anchor="w")
    ctk.CTkLabel(content_frame, text="Click on any highlighted slot to start attendance camera instantly", font=("Segoe UI", 14), text_color=TEXT_MUTED).pack(pady=(0, 20), padx=40, anchor="w")

    tt_frame = ctk.CTkFrame(content_frame, fg_color="transparent")
    tt_frame.pack(fill="both", expand=True, padx=40, pady=(0,20))

    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    times = ["09:00 - 10:00", "10:00 - 11:00", "11:00 - 12:00", "12:00 - 13:00", "13:00 - 14:00", "14:00 - 15:00"]
    
    ctk.CTkLabel(tt_frame, text="Time \ Day", font=("Segoe UI", 16, "bold"), text_color=TEXT_MUTED).grid(row=0, column=0, padx=5, pady=5)

    for c, day in enumerate(days):
        ctk.CTkLabel(tt_frame, text=day, font=("Segoe UI", 16, "bold"), text_color=TEXT).grid(row=0, column=c+1, padx=5, pady=5)

    teacher_tt = timetable_data.get(current_teacher_email, {})

    for r, time_slot in enumerate(times):
        ctk.CTkLabel(tt_frame, text=time_slot, font=("Segoe UI", 14, "bold"), text_color=TEXT_MUTED).grid(row=r+1, column=0, padx=10, pady=5)
        for c, day in enumerate(days):
            day_schedule = teacher_tt.get(day, {})
            slot_data = day_schedule.get(time_slot)
            box = ctk.CTkFrame(tt_frame, width=110, height=75, fg_color=CARD, corner_radius=10)
            box.grid(row=r+1, column=c+1, padx=5, pady=5, sticky="nsew")
            box.grid_propagate(False)

            if slot_data:
                cls_val = slot_data["class"]
                sub_val = slot_data["subject"]
                btn = ctk.CTkButton(box, text=f"{cls_val}\n{sub_val}", fg_color=PRIMARY, text_color="#1A1B26", font=("Segoe UI", 14, "bold"), hover_color="#5a82c7", corner_radius=10, command=lambda c_val=cls_val, s_val=sub_val: run_attendance(c_val, s_val))
                btn.place(relx=0.5, rely=0.5, anchor="center", relwidth=1, relheight=1)
            else:
                ctk.CTkLabel(box, text="-", font=("Segoe UI", 18), text_color="#444b6e").place(relx=0.5, rely=0.5, anchor="center")
                
    for i in range(len(days) + 1): tt_frame.grid_columnconfigure(i, weight=1)
    for i in range(len(times) + 1): tt_frame.grid_rowconfigure(i, weight=1)


# ========= VIEW =========
def view_attendance():
    clear_content()
    ctk.CTkLabel(content_frame, text="Attendance Analytics", font=("Segoe UI", 28, "bold"), text_color=TEXT).pack(pady=(40, 10), padx=40, anchor="w")
    ctk.CTkLabel(content_frame, text="Review automatically calculated attendance metrics per student", font=("Segoe UI", 14), text_color=TEXT_MUTED).pack(pady=(0, 20), padx=40, anchor="w")

    if not current_teacher["classes"]:
        ctk.CTkLabel(content_frame, text="No classes assigned", text_color=TEXT_MUTED).pack(padx=40)
        return

    classes_list = list(current_teacher["classes"].keys())
    class_var = ctk.StringVar(value=classes_list[0])

    top_bar = ctk.CTkFrame(content_frame, fg_color="transparent")
    top_bar.pack(fill="x", padx=40, pady=(0, 10))
    ctk.CTkLabel(top_bar, text="Filter Class:", font=("Segoe UI", 16, "bold"), text_color=TEXT).pack(side="left", padx=(0,10))

    teacher_chart_frame = ctk.CTkFrame(content_frame, fg_color=CARD, corner_radius=15, height=300)
    teacher_chart_frame.pack(fill="x", padx=40, pady=(0, 10))

    scroll_area = ctk.CTkScrollableFrame(content_frame, fg_color="transparent")
    scroll_area.pack(fill="both", expand=True, padx=40, pady=10)

    def load_class_analytics(*args):
        for w in scroll_area.winfo_children(): w.destroy()
        for w in teacher_chart_frame.winfo_children(): w.destroy()
        
        cls = class_var.get()
        if cls not in students_data or not students_data[cls]:
            ctk.CTkLabel(scroll_area, text="No students found for this class.", text_color=TEXT_MUTED).pack(pady=10)
            return

        student_stats = {s: {"present": 0, "total": 0} for s in students_data[cls]}
        
        if os.path.exists("attendance_data"):
            import csv
            for file in os.listdir("attendance_data"):
                if file.startswith(cls + "_") and file.endswith(".csv"):
                    try:
                        with open(os.path.join("attendance_data", file), "r", encoding="utf-8") as f:
                            reader = csv.reader(f)
                            next(reader, None)
                            for row in reader:
                                if len(row) < 4: continue
                                s_name = row[2]
                                status = row[3]
                                if s_name in student_stats:
                                    student_stats[s_name]["total"] += 1
                                    if status == "Present":
                                        student_stats[s_name]["present"] += 1
                    except Exception:
                        pass
        
        safe, moderate, critical = 0, 0, 0
        names_list, percs_list = [], []

        for s_name, stats in student_stats.items():
            card = ctk.CTkFrame(scroll_area, fg_color=CARD, corner_radius=10)
            card.pack(fill="x", pady=5)
            
            ctk.CTkLabel(card, text=s_name, font=("Segoe UI", 16, "bold"), text_color=TEXT).pack(side="left", padx=20, pady=15)
            
            total = stats["total"]
            present = stats["present"]
            perc = (present / total * 100) if total > 0 else 0
            
            if perc >= 75: safe += 1
            elif perc >= 50: moderate += 1
            else: critical += 1
            names_list.append(s_name.split("_")[-1])
            percs_list.append(perc)
            
            perc_color = "#10B981" if perc >= 75 else "#F59E0B" if perc >= 50 else "#EF4444"
            
            stats_text = f"Present: {present} / {total}"
            ctk.CTkLabel(card, text=f"{perc:.1f}%", font=("Segoe UI", 20, "bold"), text_color=perc_color).pack(side="right", padx=10)
            ctk.CTkLabel(card, text=stats_text, font=("Segoe UI", 14), text_color=TEXT_MUTED).pack(side="right", padx=20)
            
        if len(names_list) > 0:
            total_class_p = sum([s["present"] for s in student_stats.values()])
            total_class_a = sum([s["total"] - s["present"] for s in student_stats.values()])
            raw_p_list = [s["present"] for s in student_stats.values()]
        
            fig = Figure(figsize=(8, 3), facecolor="#24283B")
            ax1 = fig.add_subplot(121)
            ax1.pie([total_class_p, total_class_a], labels=["Total Present", "Total Absent"], colors=["#10B981", "#EF4444"], autopct='%1.1f%%', textprops=dict(color="white"))
            ax1.set_title("Class Aggregate Headcounts", color="white")
            
            ax2 = fig.add_subplot(122)
            bars = ax2.bar(names_list, raw_p_list, color="#7AA2F7")
            ax2.set_title("Total Present Days per Student", color="white")
            ax2.tick_params(axis='x', colors='white', rotation=15)
            ax2.tick_params(axis='y', colors='white')
            
            for bar, p in zip(bars, percs_list):
                if p >= 75: bar.set_color("#10B981")
                elif p >= 50: bar.set_color("#F59E0B")
                else: bar.set_color("#EF4444")
                
            fig.tight_layout()
            canvas = FigureCanvasTkAgg(fig, master=teacher_chart_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True, pady=10, padx=10)

    cls_combo = ctk.CTkOptionMenu(top_bar, variable=class_var, values=classes_list, command=load_class_analytics,
                                  width=200, height=40, fg_color=CARD, button_color=PRIMARY, button_hover_color="#5a82c7")
    cls_combo.pack(side="left")

    load_class_analytics()

# ========= REGISTER =========
def register_student():
    popup = ctk.CTkToplevel(app)
    popup.geometry("450x450")
    popup.title("Register New Student")
    popup.configure(fg_color=BG)
    popup.grab_set()

    ctk.CTkLabel(popup, text="Register Student", font=("Segoe UI", 22, "bold"), text_color=TEXT).pack(pady=(20,10))
    name_entry = ctk.CTkEntry(popup, placeholder_text="RollNo_Name", width=300, height=40, corner_radius=8, border_color=PRIMARY, fg_color="#1F2335")
    name_entry.pack(pady=5)

    email_entry = ctk.CTkEntry(popup, placeholder_text="Email ID", width=300, height=40, corner_radius=8, border_color=PRIMARY, fg_color="#1F2335")
    email_entry.pack(pady=5)
    
    pass_entry = ctk.CTkEntry(popup, placeholder_text="Password", show="*", width=300, height=40, corner_radius=8, border_color=PRIMARY, fg_color="#1F2335")
    pass_entry.pack(pady=5)

    class_var = ctk.StringVar(value=list(students_data.keys())[0])
    ctk.CTkOptionMenu(popup, variable=class_var, values=list(students_data.keys()), width=300, height=40, fg_color=CARD, button_color=PRIMARY, button_hover_color="#5a82c7").pack(pady=10)

    def capture():
        name = name_entry.get()
        email = email_entry.get()
        pwd = pass_entry.get()
        cls = class_var.get()
        
        if not name or not pwd or not email: 
            return messagebox.showwarning("Warning", "Name, Email, and Password are all required")
            
        cap = cv2.VideoCapture(0)
        messagebox.showinfo("Info", "Press ENTER to capture image")
        while True:
            ret, frame = cap.read()
            cv2.imshow("Capture Image", frame)
            if cv2.waitKey(1) == 13:
                cv2.imwrite(f"images/{name}.jpg", frame)
                break
        cap.release()
        cv2.destroyAllWindows()

        students_data[cls].append(name)
        with open("students.json", "w", encoding="utf-8") as f: json.dump(students_data, f, indent=4)
            
        student_credentials[name] = {"password": pwd, "email": email, "class": cls}
        with open("student_credentials.json", "w", encoding="utf-8") as f: json.dump(student_credentials, f, indent=4)

        popup.destroy()
        messagebox.showinfo("Success", f"{name} registered successfully!")

    ctk.CTkButton(popup, text="Open Camera & Capture", width=300, height=45, fg_color=PRIMARY, hover_color="#5a82c7", text_color="#1A1B26", font=("Segoe UI", 16, "bold"), command=capture).pack(pady=20)

# ========= MANUAL =========
def manual_attendance():
    clear_content()
    ctk.CTkLabel(content_frame, text="Manual Attendance", font=("Segoe UI", 28, "bold"), text_color=TEXT).pack(pady=(40, 10), padx=40, anchor="w")
    ctk.CTkLabel(content_frame, text="Select class and check present students", font=("Segoe UI", 14), text_color=TEXT_MUTED).pack(pady=(0, 20), padx=40, anchor="w")
    
    if not current_teacher["classes"]:
        ctk.CTkLabel(content_frame, text="No classes assigned", text_color=TEXT_MUTED).pack()
        return

    classes_list = list(current_teacher["classes"].keys())
    class_var = ctk.StringVar(value=classes_list[0])
    
    top_bar = ctk.CTkFrame(content_frame, fg_color="transparent")
    top_bar.pack(fill="x", padx=40, pady=(0, 10))
    ctk.CTkLabel(top_bar, text="Class:", font=("Segoe UI", 16, "bold"), text_color=TEXT).pack(side="left", padx=(0,10))

    scroll_area = ctk.CTkScrollableFrame(content_frame, fg_color="transparent")
    scroll_area.pack(fill="both", expand=True, padx=40, pady=10)

    bottom_bar = ctk.CTkFrame(content_frame, fg_color="transparent")
    bottom_bar.pack(fill="x", padx=40, pady=20)

    selected = set()

    def render_students(choice):
        for w in scroll_area.winfo_children(): w.destroy()
        selected.clear()
        
        def toggle_manual(student):
            if student in selected: selected.remove(student)
            else: selected.add(student)

        cls = class_var.get()
        if cls in students_data:
            for student in students_data[cls]:
                cb = ctk.CTkCheckBox(scroll_area, text=student, font=("Segoe UI", 16), fg_color=PRIMARY, text_color=TEXT, hover_color="#5a82c7", command=lambda s=student: toggle_manual(s))
                cb.pack(anchor="w", pady=8)
        else:
            ctk.CTkLabel(scroll_area, text="No students found for this class.", text_color=TEXT_MUTED).pack(pady=10)
            
    cls_combo = ctk.CTkOptionMenu(top_bar, variable=class_var, values=classes_list, command=render_students,
                                  width=200, height=40, fg_color=CARD, button_color=PRIMARY, button_hover_color="#5a82c7")
    cls_combo.pack(side="left")

    def submit():
        cls = class_var.get()
        if cls in students_data:
            save_attendance(cls, "Manual", list(selected), students_data[cls])
            messagebox.showinfo("Done", f"Manual Attendance Saved for {cls}")
            load_dashboard_home()
            
    ctk.CTkButton(bottom_bar, text="Submit Attendance", fg_color=PRIMARY, hover_color="#5a82c7", text_color="#1A1B26", font=("Segoe UI", 16, "bold"), height=45, command=submit).pack(side="left")

    render_students(class_var.get())


# ========= STUDENT DASHBOARD =========
student_dashboard = ctk.CTkFrame(app, fg_color=BG)
student_dashboard.place(relwidth=1, relheight=1)
frames["student_dashboard"] = student_dashboard

student_sidebar_frame = ctk.CTkFrame(student_dashboard, width=250, corner_radius=0, fg_color=CARD)
student_sidebar_frame.pack(side="left", fill="y")
student_sidebar_frame.pack_propagate(False)

student_content_frame = ctk.CTkFrame(student_dashboard, fg_color=BG, corner_radius=0)
student_content_frame.pack(side="right", fill="both", expand=True)

def setup_student_dashboard():
    for w in student_sidebar_frame.winfo_children(): w.destroy()
    ctk.CTkLabel(student_sidebar_frame, text="Student\nPortal", font=("Segoe UI", 24, "bold"), text_color=PRIMARY, justify="left").pack(pady=(40, 10), padx=20, anchor="w")
    ctk.CTkLabel(student_sidebar_frame, text=f"Hi, {current_student.split('_')[-1]}", font=("Segoe UI", 14), text_color=TEXT_MUTED).pack(pady=(0, 40), padx=20, anchor="w")
    ctk.CTkButton(student_sidebar_frame, text="My Attendance", fg_color="transparent", text_color=TEXT, hover_color="#1F2335", anchor="w", font=("Segoe UI", 15), height=40, command=load_student_home).pack(fill="x", padx=10, pady=5)
    ctk.CTkButton(student_sidebar_frame, text="Logout", fg_color="#F7768E", hover_color="#db667b", text_color="#1A1B26", font=("Segoe UI", 15, "bold"), height=40, command=lambda: show_frame("login")).pack(side="bottom", fill="x", padx=20, pady=30)
    load_student_home()

def load_student_home():
    clear_student_content()
    ctk.CTkLabel(student_content_frame, text="My Attendance Dashboard", font=("Segoe UI", 28, "bold"), text_color=TEXT).pack(pady=(40, 20), padx=40, anchor="w")

    total_lectures = 0
    present_count = 0
    subject_stats = {}

    for fpath in glob.glob(f"attendance_data/{current_student_class}_*.csv"):
        with open(fpath, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) >= 4:
                    date, lecture, student, status = row
                    if student == current_student:
                        total_lectures += 1
                        if lecture not in subject_stats: subject_stats[lecture] = {"total": 0, "present": 0}
                        subject_stats[lecture]["total"] += 1
                        if status == "Present":
                            present_count += 1
                            subject_stats[lecture]["present"] += 1

    stats_frame = ctk.CTkFrame(student_content_frame, fg_color="transparent")
    stats_frame.pack(fill="x", padx=40, pady=10)

    card1 = ctk.CTkFrame(stats_frame, fg_color=CARD, corner_radius=15, height=100)
    card1.pack(side="left", fill="x", expand=True, padx=(0, 10))
    ctk.CTkLabel(card1, text="Total Lectures", font=("Segoe UI", 16), text_color=TEXT_MUTED).pack(pady=(15, 5))
    ctk.CTkLabel(card1, text=str(total_lectures), font=("Segoe UI", 32, "bold"), text_color=TEXT).pack(pady=(0, 15))

    card2 = ctk.CTkFrame(stats_frame, fg_color=CARD, corner_radius=15, height=100)
    card2.pack(side="left", fill="x", expand=True, padx=10)
    overall_perc = (present_count/total_lectures*100) if total_lectures > 0 else 0
    ctk.CTkLabel(card2, text="Overall %", font=("Segoe UI", 16), text_color=TEXT_MUTED).pack(pady=(15, 5))
    color = "#10B981" if overall_perc >= 75 else ("#F59E0B" if overall_perc >= 50 else "#EF4444")
    ctk.CTkLabel(card2, text=f"{overall_perc:.1f}%", font=("Segoe UI", 32, "bold"), text_color=color).pack(pady=(0, 15))

    card3 = ctk.CTkFrame(stats_frame, fg_color="#1F2335", corner_radius=15, height=100)
    card3.pack(side="left", fill="x", expand=True, padx=(0, 0))
    if overall_perc >= 75: r_t, r_c = ("Safe", "#10B981")
    elif overall_perc >= 50: r_t, r_c = ("Moderate Risk", "#F59E0B")
    else: r_t, r_c = ("CRITICAL RISK", "#EF4444")
    ctk.CTkLabel(card3, text="Risk Status", font=("Segoe UI", 16), text_color=TEXT_MUTED).pack(pady=(15, 5))
    ctk.CTkLabel(card3, text=r_t, font=("Segoe UI", 24, "bold"), text_color=r_c).pack(pady=(4, 15))

    split_frame = ctk.CTkFrame(student_content_frame, fg_color="transparent")
    split_frame.pack(fill="both", expand=True, padx=40, pady=20)

    list_frame = ctk.CTkScrollableFrame(split_frame, fg_color=CARD, corner_radius=15)
    list_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))
    ctk.CTkLabel(list_frame, text="Subject-wise Breakdown", font=("Segoe UI", 18, "bold"), text_color=TEXT).pack(pady=10)

    if not subject_stats:
        ctk.CTkLabel(list_frame, text="No attendance records found.", text_color=TEXT_MUTED).pack(pady=20)
    else:
        for sub, data in subject_stats.items():
            sub_perc = (data["present"] / data["total"] * 100)
            
            sub_card = ctk.CTkFrame(list_frame, fg_color="#1F2335", corner_radius=8)
            sub_card.pack(fill="x", padx=20, pady=8)
            
            top_row = ctk.CTkFrame(sub_card, fg_color="transparent")
            top_row.pack(fill="x", padx=15, pady=(10, 2))
            
            ctk.CTkLabel(top_row, text=sub, font=("Segoe UI", 16, "bold"), text_color=TEXT).pack(side="left")
            ctk.CTkLabel(top_row, text=f"{data['present']}/{data['total']} ({sub_perc:.1f}%)", font=("Segoe UI", 14, "bold"), text_color=TEXT_MUTED).pack(side="right")
            
            if sub_perc >= 75: r_t, r_c = ("Good Standing", "#10B981")
            elif sub_perc >= 50: r_t, r_c = ("Moderate Risk", "#F59E0B")
            else: r_t, r_c = ("Critical Risk", "#EF4444")
            
            ctk.CTkLabel(sub_card, text=f"• {r_t}", font=("Segoe UI", 12, "bold"), text_color=r_c).pack(anchor="w", padx=15, pady=(0, 10))

    chart_frame = ctk.CTkFrame(split_frame, fg_color=CARD, corner_radius=15)
    chart_frame.pack(side="right", fill="both", expand=True, padx=(10, 0))
    ctk.CTkLabel(chart_frame, text="Attendance Distribution Analytics", font=("Segoe UI", 18, "bold"), text_color=TEXT).pack(pady=(10, 0))

    if total_lectures > 0:
        fig = Figure(figsize=(8, 4), facecolor="#24283B")
        ax1 = fig.add_subplot(121)
        absent_count = total_lectures - present_count
        ax1.pie([present_count, absent_count], labels=["Present", "Absent"],
                colors=["#10B981", "#EF4444"], autopct='%1.1f%%', startangle=90,
                textprops=dict(color="white"))
        ax1.set_title("Overall Rating", color="white")

        if subject_stats:
            ax2 = fig.add_subplot(122)
            subjects = list(subject_stats.keys())
            percs = [(data["present"]/data["total"]*100) for data in subject_stats.values()]
            bars = ax2.bar(subjects, percs, color="#7AA2F7")
            ax2.set_ylim(0, 100)
            ax2.set_title("Subject Efficiency", color="white")
            ax2.tick_params(axis='x', colors='white', rotation=15)
            ax2.tick_params(axis='y', colors='white')
            
            for bar, p in zip(bars, percs):
                if p >= 75: bar.set_color("#10B981")
                elif p >= 50: bar.set_color("#F59E0B")
                else: bar.set_color("#EF4444")
        
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(side="top", fill="both", expand=True, pady=10)
    else:
        ctk.CTkLabel(chart_frame, text="Not enough data for chart.", text_color=TEXT_MUTED).pack(pady=50)

# ========= START =========
show_frame("login")
app.mainloop()
