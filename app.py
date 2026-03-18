from flask import Flask, render_template, request, redirect, Response, send_file, jsonify
import cv2
import mysql.connector
import numpy as np
import os
from PIL import Image
from datetime import datetime
import pandas as pd

app = Flask(__name__)

# -----------------------------
# GLOBAL CAMERA (FASTER)
# -----------------------------

camera = None
latest_frame = None


# -----------------------------
# DATABASE CONNECTION
# -----------------------------

def db():
    return mysql.connector.connect(
        host="localhost",
        port='3307',
        user="root",
        password="PatiHasini@2004",
        database="face_attendance"
    )

# -----------------------------
# HOME
# -----------------------------

@app.route("/")
def index():
    return render_template("index.html")

# -----------------------------
# REGISTER STUDENT
# -----------------------------

@app.route("/register", methods=["GET","POST"])
def register():

    if request.method == "POST":

        sid = request.form["id"]
        name = request.form["name"]
        course = request.form["course"]

        conn = db()
        cursor = conn.cursor()

        cursor.execute(
            "INSERT INTO students VALUES(%s,%s,%s)",
            (sid,name,course)
        )

        conn.commit()
        conn.close()

        return redirect("/capture/"+sid)

    return render_template("register.html")


# -----------------------------
# CAPTURE DATASET
# -----------------------------

@app.route("/capture/<sid>")
def capture(sid):

    cam = cv2.VideoCapture(0)

    detector = cv2.CascadeClassifier(
        "haarcascade_frontalface_default.xml"
    )

    count = 0

    if not os.path.exists("dataset"):
        os.makedirs("dataset")

    while True:

        ret,img = cam.read()

        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

        faces = detector.detectMultiScale(gray,1.3,5)

        for (x,y,w,h) in faces:

            count += 1

            cv2.imwrite(
                f"dataset/User.{sid}.{count}.jpg",
                gray[y:y+h,x:x+w]
            )

            cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)

        cv2.imshow("Capturing Face",img)

        if cv2.waitKey(1)==27 or count>=40:
            break

    cam.release()
    cv2.destroyAllWindows()

    return redirect("/train")


# -----------------------------
# TRAIN MODEL
# -----------------------------

@app.route("/train")
def train():

    path = "dataset"

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    faces = []
    ids = []

    for image in os.listdir(path):

        img_path = os.path.join(path,image)

        img = Image.open(img_path).convert('L')

        imgNp = np.array(img,'uint8')

        sid = int(image.split(".")[1])

        faces.append(imgNp)
        ids.append(sid)

    recognizer.train(faces,np.array(ids))

    if not os.path.exists("trainer"):
        os.makedirs("trainer")

    recognizer.save("trainer/trainer.yml")

    return redirect("/face_login")


# -----------------------------
# FACE LOGIN PAGE
# -----------------------------

@app.route("/face_login")
def face_login():
    return render_template("face_login.html")


# -----------------------------
# VIDEO STREAM
# -----------------------------

def gen_frames():
    global camera
    global latest_frame

    if camera is None:
        camera = cv2.VideoCapture(0)

    global latest_frame

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("trainer/trainer.yml")

    faceCascade = cv2.CascadeClassifier(
        "haarcascade_frontalface_default.xml"
    )

    conn = db()
    cursor = conn.cursor()

    while True:

        success, frame = camera.read()

        if not success:
            break

        latest_frame = frame.copy()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = faceCascade.detectMultiScale(gray,1.2,5)

        for (x,y,w,h) in faces:

            sid,conf = recognizer.predict(gray[y:y+h,x:x+w])

            if conf < 60:

                cursor.execute(
                "SELECT name FROM students WHERE id=%s",(sid,)
                )

                result = cursor.fetchone()

                if result:
                    name = result[0]
                else:
                    name = "Unknown"

                color = (0,255,0)

            else:

                name = "Unknown"
                color = (0,0,255)

            cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)

            cv2.putText(frame,name,(x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,color,2)

        ret, buffer = cv2.imencode('.jpg', frame)

        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n'+frame+b'\r\n')


@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame')



@app.route("/verify_attendance")
def verify_attendance():

    global latest_frame

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("trainer/trainer.yml")

    detector = cv2.CascadeClassifier(
        "haarcascade_frontalface_default.xml"
    )

    conn = db()
    cursor = conn.cursor()

    now = datetime.now()
    today = now.strftime("%Y-%m-%d")

    status = "INVALID"

    if latest_frame is None:
        return jsonify({"status":"SCANNING"})

    gray = cv2.cvtColor(latest_frame,cv2.COLOR_BGR2GRAY)

    faces = detector.detectMultiScale(gray,1.2,5)

    for (x,y,w,h) in faces:

        sid,conf = recognizer.predict(gray[y:y+h,x:x+w])

        if conf < 60:

            cursor.execute(
            "SELECT * FROM attendance WHERE id=%s AND date=%s",
            (sid,today)
            )

            exist = cursor.fetchone()

            if exist:

                status = "ALREADY MARKED"

            else:

                cursor.execute(
                "SELECT name FROM students WHERE id=%s",
                (sid,)
                )

                name = cursor.fetchone()[0]

                time = now.strftime("%H:%M:%S")

                cursor.execute(
                "INSERT INTO attendance VALUES(%s,%s,%s,%s)",
                (sid,name,today,time)
                )

                conn.commit()

                status = "SUCCESS"

    return jsonify({"status":status})

@app.route("/attendance_camera")
def attendance_camera():
    return render_template("attendance_camera.html")


# -----------------------------
# VERIFY FACE LOGIN
# -----------------------------

@app.route("/verify_face")
def verify_face():

    global latest_frame

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("trainer/trainer.yml")

    detector = cv2.CascadeClassifier(
        "haarcascade_frontalface_default.xml"
    )

    status = "SCANNING"

    if latest_frame is None:
        return jsonify({"status":status})

    gray = cv2.cvtColor(latest_frame,cv2.COLOR_BGR2GRAY)

    faces = detector.detectMultiScale(gray,1.2,5)

    for (x,y,w,h) in faces:

        sid,conf = recognizer.predict(gray[y:y+h,x:x+w])

        if conf < 60:
            status = "VALID"
        else:
            status = "INVALID"

    return jsonify({"status":status})


# -----------------------------
# DASHBOARD
# -----------------------------

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


# -----------------------------
# MARK ATTENDANCE
# -----------------------------

@app.route("/mark_attendance")
def mark_attendance():

    global latest_frame

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("trainer/trainer.yml")

    detector = cv2.CascadeClassifier(
        "haarcascade_frontalface_default.xml"
    )

    conn = db()
    cursor = conn.cursor()

    now = datetime.now()
    today = now.strftime("%Y-%m-%d")

    gray = cv2.cvtColor(latest_frame,cv2.COLOR_BGR2GRAY)

    faces = detector.detectMultiScale(gray,1.2,5)

    for (x,y,w,h) in faces:

        sid,conf = recognizer.predict(gray[y:y+h,x:x+w])

        if conf < 60:

            cursor.execute(
            "SELECT * FROM attendance WHERE id=%s AND date=%s",
            (sid,today)
            )

            exist = cursor.fetchone()

            if not exist:

                cursor.execute(
                "SELECT name FROM students WHERE id=%s",
                (sid,)
                )

                name = cursor.fetchone()[0]

                time = now.strftime("%H:%M:%S")

                cursor.execute(
                "INSERT INTO attendance VALUES(%s,%s,%s,%s)",
                (sid,name,today,time)
                )

                conn.commit()

            return redirect("/attendance")

    return redirect("/dashboard")


# -----------------------------
# VIEW ATTENDANCE
# -----------------------------

@app.route("/attendance")
def attendance():

    conn = db()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM attendance ORDER BY date DESC,time DESC"
    )

    data = cursor.fetchall()

    conn.close()

    return render_template("attendance.html",data=data)


# -----------------------------
# DOWNLOAD REPORT
# -----------------------------

@app.route("/download_report")
def download_report():

    conn = db()

    df = pd.read_sql("SELECT * FROM attendance",conn)

    file = "attendance_report.xlsx"

    df.to_excel(file,index=False)

    return send_file(file,as_attachment=True)

@app.route("/stop_camera")
def stop_camera():

    global camera

    if camera is not None:
        camera.release()
        camera = None

    return "Camera Stopped"
# -----------------------------
# RUN APP
# -----------------------------

if __name__ == "__main__":
    app.run(debug=True)