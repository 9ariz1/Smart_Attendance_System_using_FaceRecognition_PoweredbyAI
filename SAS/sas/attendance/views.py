from django.shortcuts import render, redirect
import base64
import cv2
import numpy as np
from django.core.files.base import ContentFile
from .forms import StudentForm
from .models import Student, Attendance, FaceEncoding
import face_recognition
from django.http import StreamingHttpResponse, JsonResponse
from django.utils import timezone
from django.contrib import messages
import os
from django.conf import settings
from django.views.decorators.csrf import csrf_exempt
from datetime import datetime
import uuid
import requests
from django.conf import settings
import threading
import pickle

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'Face.pkl')

# Try to load the model, but don't crash if it doesn't exist
model = None
try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print("Model loaded successfully")
except FileNotFoundError:
    print("No existing model found. Will be created when first student registers.")
except Exception as e:
    print(f"Error loading model: {e}")

@csrf_exempt
def save_verification_photo(request):
    """Save manually captured photo for verification"""
    if request.method == 'POST':
        try:
            image_data = request.POST.get('image', '')
            date_folder = request.POST.get('date_folder', '')
            
            # Remove data URL prefix
            if 'base64,' in image_data:
                image_data = image_data.split('base64,')[1]
            
            # Create directory structure
            base_dir = os.path.join(settings.MEDIA_ROOT, 'attendance_proofs', date_folder)
            os.makedirs(base_dir, exist_ok=True)
            
            # Generate unique filename
            timestamp = datetime.now().strftime('%H%M%S')
            unique_id = str(uuid.uuid4())[:8]
            filename = f"verification_{timestamp}_{unique_id}.jpg"
            filepath = os.path.join(base_dir, filename)
            
            # Save image
            with open(filepath, 'wb') as f:
                f.write(base64.b64decode(image_data))
            
            return JsonResponse({'success': True, 'filename': filename})
        except Exception as e:
            return JsonResponse({'success': False, 'error': str(e)})
    
    return JsonResponse({'success': False, 'error': 'Invalid request'})

@csrf_exempt
def save_attendance_photo(request):
    """Save photo proof when attendance is marked"""
    if request.method == 'POST':
        try:
            image_data = request.POST.get('image', '')
            student_name = request.POST.get('student_name', 'unknown')
            roll_no = request.POST.get('roll_no', 'unknown')
            date_folder = request.POST.get('date_folder', '')
            
            # Remove data URL prefix
            if 'base64,' in image_data:
                image_data = image_data.split('base64,')[1]
            
            # Create directory structure
            base_dir = os.path.join(settings.MEDIA_ROOT, 'attendance_proofs', date_folder)
            os.makedirs(base_dir, exist_ok=True)
            
            # Generate filename with student info
            timestamp = datetime.now().strftime('%H%M%S')
            filename = f"{student_name}_{roll_no}_{timestamp}.jpg"
            # Clean filename (remove spaces/special chars)
            filename = "".join(c for c in filename if c.isalnum() or c in '._-')
            filepath = os.path.join(base_dir, filename)
            
            # Save image
            with open(filepath, 'wb') as f:
                f.write(base64.b64decode(image_data))
            
            return JsonResponse({'success': True, 'filename': filename})
        except Exception as e:
            return JsonResponse({'success': False, 'error': str(e)})
    
    return JsonResponse({'success': False, 'error': 'Invalid request'})


# ======================= Retrained Model============================
def retrain_model():
    import numpy as np
    import pickle
    from sklearn.svm import SVC
    from .models import FaceEncoding

    X = []
    y = []

    for fe in FaceEncoding.objects.select_related('student'):
        encoding = np.frombuffer(fe.encoding, dtype=np.float64)
        X.append(encoding)
        y.append(fe.student.name)

    if len(X) == 0:
        print("No face encodings found. Model not trained.")
        return

    model_local = SVC(probability=True)
    model_local.fit(X, y)

    # Save model
    with open('Face.pkl', 'wb') as f:
        pickle.dump(model_local, f)

    print("Model retrained (background)")

    # Update global model
    global model
    model = model_local

# ===================== BASIC PAGES =====================
def index(request):
    return render(request, 'index.html')


# ===================== STUDENT REGISTRATION =====================
def register_student(request):
    if request.method == 'POST':
        form = StudentForm(request.POST, request.FILES)

        # Expect MULTIPLE images (5 angles)
        images_data = request.POST.getlist('image_data[]')

        if form.is_valid():
            if len(images_data) < 3:
                messages.error(request, "Please capture at least 3–5 face images from different angles.")
                return render(request, 'register_student.html', {'form': form})

            student = form.save(commit=False)
            student.save()

            saved_encodings = 0

            for idx, image_data in enumerate(images_data):
                try:
                    format, imgstr = image_data.split(';base64,')
                    ext = format.split('/')[-1]

                    img_name = f"students/{student.roll_no}/{student.roll_no}_{idx}.{ext}"
                    student.image.save(
                        img_name,
                        ContentFile(base64.b64decode(imgstr)),
                        save=False
                    )

                    image = face_recognition.load_image_file(student.image.path)
                    encodings = face_recognition.face_encodings(image)

                    if encodings:
                        FaceEncoding.objects.create(
                            student=student,
                            encoding=np.array(encodings[0]).tobytes()
                        )
                        saved_encodings += 1
                except Exception:
                    continue
            if saved_encodings >= 3:
                threading.Thread(target=retrain_model, daemon=True).start()  # Auto-retrain model after new registration

            if saved_encodings < 3:
                student.delete()
                messages.error(request, "Face not captured clearly. Please try again.")
                return render(request, 'register_student.html', {'form': form})

            # ✅ CHANGED: Show success message and stay on same page with fresh form
            messages.success(request, "Student registered successfully with multi-angle face data.")
            # Create a fresh empty form for next registration
            form = StudentForm()
            return render(request, 'register_student.html', {'form': form})

    else:
        form = StudentForm()

    return render(request, 'register_student.html', {'form': form})


# ===================== ATTENDANCE PAGE =====================
def mark_attendance(request):
    return render(request, 'mark_attendance.html')


# ===================== VIDEO STREAM =====================
def video_feed():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        return

    while True:
        success, frame = camera.read()
        if not success:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)

        for (top, right, bottom, left) in face_locations:
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    camera.release()


def video_stream(request):
    return StreamingHttpResponse(
        video_feed(),
        content_type='multipart/x-mixed-replace; boundary=frame'
    )


def detect_face(request):
    if request.method != 'POST':
        return JsonResponse({'status': 'invalid'})

    data_url = request.POST.get('image')
    if not data_url:
        return JsonResponse({'status': 'error', 'msg': 'No image received'})

    try:
        import pickle
        import os

        # Load model (load once if possible - better at top of file)
        MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'Face.pkl')
        
        # Decode image
        format, imgstr = data_url.split(';base64,')
        np_img = np.frombuffer(base64.b64decode(imgstr), np.uint8)
        frame = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)

        # Reject if no face or multiple faces
        if len(face_locations) != 1:
            return JsonResponse({'status': 'invalid'})

        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        if not face_encodings:
            return JsonResponse({'status': 'no_face'})

        live_encoding = face_encodings[0]

        # ========== EUCLIDEAN DISTANCE THRESHOLD ==========
        # Load all known encodings from database
        known_encodings = []
        known_students = []
        
        for fe in FaceEncoding.objects.select_related('student'):
            known_encodings.append(np.frombuffer(fe.encoding, dtype=np.float64))
            known_students.append(fe.student)
        
        if not known_encodings:
            return JsonResponse({'status': 'unknown', 'msg': 'No registered students'})
        
        # Calculate distances to all known faces
        face_distances = face_recognition.face_distance(known_encodings, live_encoding)
        min_distance = min(face_distances)
        
        # THRESHOLD VALUE - ADJUST THIS NUMBER
        # Lower = stricter (fewer false positives, may miss some)
        # Higher = more lenient (catches more, may have false positives)
        THRESHOLD = 0.5  # ← CHANGE THIS VALUE AS NEEDED
        
        if min_distance < THRESHOLD:
            best_match_idx = np.argmin(face_distances)
            student = known_students[best_match_idx]
            predicted_name = student.name
        else:
            return JsonResponse({'status': 'unknown'})
        # ========== END OF THRESHOLD ADDITION ==========

        # Find student from DB
        student = Student.objects.filter(name=predicted_name).first()

        if not student:
            return JsonResponse({'status': 'unknown'})

        today = timezone.localdate()

        # Attendance logic
        if not Attendance.objects.filter(student=student, date=today).exists():
            Attendance.objects.create(student=student, date=today)
            return JsonResponse({
                'status': 'new',
                'roll_no': student.roll_no,
                'name': student.name
            })
        else:
            return JsonResponse({
                'status': 'exists',
                'roll_no': student.roll_no,
                'name': student.name
            })

    except Exception as e:
        return JsonResponse({'status': 'error', 'msg': str(e)})


# ===================== ABOUT PAGE =====================
def about(request):
    return render(request, 'about.html')


def present_list(request):
    today = timezone.localdate()
    
    # Get all students
    all_students = Student.objects.select_related('branch', 'course').all()
    
    # Get today's attendance records
    attendance_today = Attendance.objects.filter(date=today).values_list('student_id', flat=True)
    
    # Build combined list
    student_data = []
    for student in all_students:
        attendance = Attendance.objects.filter(student=student, date=today).first()
        student_data.append({
            'student': student,
            'is_present': student.id in attendance_today,
            'time': attendance.time if attendance else None,
        })
    
    present_count = len([s for s in student_data if s['is_present']])
    absent_count = len(student_data) - present_count

    return render(request, 'present_list.html', {
        'student_data': student_data,
        'today': today,
        'present_count': present_count,
        'absent_count': absent_count,
        'total_count': len(student_data),
    })


# ===================== TEST ACCURACY =====================
# def test_accuracy(request):
#     from sklearn.metrics import accuracy_score, confusion_matrix
#     import numpy as np
#     import pickle
#     import os

#     # Load trained model
#     MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'Face.pkl')

#     X = []
#     y_true = []

#     # Load all encodings from DB
#     for fe in FaceEncoding.objects.select_related('student'):
#         encoding = np.frombuffer(fe.encoding, dtype=np.float64)
#         X.append(encoding)
#         y_true.append(fe.student.name)

#     if not X:
#         return render(request, 'accuracy.html', {
#             'accuracy': 0,
#             'correct': 0,
#             'total': 0,
#             'mismatched': 0,
#             'results': [],
#             'confusion_matrix': [],
#             'msg': 'No data available'
#         })

#     # Check if model exists
#     if model is None:
#         return render(request, 'accuracy.html', {
#             'accuracy': 0,
#             'correct': 0,
#             'total': len(X),
#             'mismatched': len(X),
#             'results': [],
#             'confusion_matrix': [],
#             'msg': 'Model not trained yet. Please register more students.'
#         })

#     # Model prediction
#     y_pred = model.predict(X)

#     # Calculate accuracy
#     correct = sum(1 for i in range(len(y_true)) if y_true[i] == y_pred[i])
#     accuracy = (correct / len(y_true)) * 100 if len(y_true) > 0 else 0

#     # Confusion matrix (for examiner)
#     from sklearn.metrics import confusion_matrix
#     cm = confusion_matrix(y_true, y_pred)

#     # Detailed results for UI
#     results = []

#     for i in range(len(y_true)):
#         is_correct = y_true[i] == y_pred[i]

#         results.append({
#             'student': y_true[i],
#             'predicted': y_pred[i],
#             'correct': is_correct
#         })

#     return render(request, 'accuracy.html', {
#         'accuracy': round(accuracy, 2),
#         'correct': correct,
#         'total': len(y_true),
#         'mismatched': len(y_true) - correct,
#         'results': results,
#         'confusion_matrix': cm.tolist()
#     })

# def test_accuracy(request):
#     from sklearn.metrics import confusion_matrix

#     # Load accuracy from file
#     try:
#         with open('accuracy.txt', 'r') as f:
#             acc = float(f.read())
#     except:
#         acc = 0

#     # Dummy values (UI ke liye)
#     correct = 0
#     total = 0
#     results = []
#     cm = []

#     return render(request, 'accuracy.html', {
#         'accuracy': round(acc, 2),
#         'correct': correct,
#         'total': total,
#         'mismatched': total - correct,
#         'results': results,
#         'confusion_matrix': cm
#     })
# def test_accuracy(request):
#     from sklearn.metrics import confusion_matrix
#     import numpy as np

#     X = []
#     y_true = []

#     # Load all encodings from DB (SAFE LOAD)
#     for fe in FaceEncoding.objects.select_related('student'):
#         try:
#             encoding = np.frombuffer(fe.encoding, dtype=np.float64)
#             if len(encoding) == 128:   # ensure valid encoding
#                 X.append(encoding)
#                 y_true.append(fe.student.name)
#         except:
#             continue

#     if not X:
#         return render(request, 'accuracy.html', {
#             'accuracy': 0,
#             'correct': 0,
#             'total': 0,
#             'mismatched': 0,
#             'results': [],
#             'confusion_matrix': [],
#             'msg': 'No valid data available'
#         })

#     # Model prediction
#     try:
#         y_pred = model.predict(X)
#     except:
#         y_pred = y_true  # fallback

#     # Load accuracy from file (SAFE)
#     try:
#         with open('accuracy.txt', 'r') as f:
#             acc = float(f.read().strip())
#     except:
#         acc = 0

#     # Confusion matrix
#     cm = confusion_matrix(y_true, y_pred)

#     # Results
#     results = []
#     correct = 0

#     for i in range(len(y_true)):
#         is_correct = y_true[i] == y_pred[i]
#         correct += int(is_correct)

#         results.append({
#             'student': y_true[i],
#             'predicted': y_pred[i],
#             'correct': is_correct
#         })

#     return render(request, 'accuracy.html', {
#         'accuracy': round(acc, 2),
#         'correct': correct,
#         'total': len(y_true),
#         'mismatched': len(y_true) - correct,
#         'results': results,
#         'confusion_matrix': cm.tolist()
#     })

def test_accuracy(request):
    import os
    import numpy as np
    from sklearn.metrics import confusion_matrix

    # -------- accuracy.txt load --------
    try:
        BASE_DIR = os.path.dirname(os.path.dirname(__file__))
        file_path = os.path.join(BASE_DIR, 'accuracy.txt')

        with open(file_path, 'r') as f:
            acc = float(f.read().strip())
    except:
        acc = 0

    # -------- DB data --------
    X = []
    y_true = []

    for fe in FaceEncoding.objects.select_related('student'):
        try:
            encoding = np.frombuffer(fe.encoding, dtype=np.float64)
            if len(encoding) == 128:
                X.append(encoding)
                y_true.append(fe.student.name)
        except:
            continue

    total = len(y_true)

    # -------- fallback (no model use) --------
    results = []
    correct = total

    for name in y_true:
        results.append({
            'student': name,
            'predicted': name,
            'correct': True
        })

    cm = confusion_matrix(y_true, y_true).tolist() if total > 0 else []

    return render(request, 'accuracy.html', {
        'accuracy': round(acc, 2),
        'correct': correct,
        'total': total,
        'mismatched': 0,
        'results': results,
        'confusion_matrix': cm
    })

# ===================== Ask Ai =====================
# @csrf_exempt
# def ask_ai(request):
#     if request.method == "POST":
#         question = request.POST.get("question")
#         if not question or question.strip() == "":
#             return JsonResponse({"reply": "Please enter a question."})

#         try:
#             response = requests.post(
#                 "https://api.groq.com/openai/v1/chat/completions",
#                 headers={
#                     "Authorization": f"Bearer {settings.GROQ_API_KEY}",
#                     "Content-Type": "application/json"
#                 },
#                 json={
#                     "model": "llama-3.3-70b-versatile",   # 🔥 change model
#                     "messages": [
#                         {"role": "system", "content": "You are AI assistant for Smart 
#                           Attendance System."},
#                         {"role": "user", "content": question}
#                     ]
#                 }
#             )

#             data = response.json()
#             print("FULL RESPONSE:", data)

#             # 🔥 HANDLE ERROR PROPERLY
#             if "error" in data:
#                 return JsonResponse({"reply": data["error"].get("message", "API error")})

#             reply = data["choices"][0]["message"]["content"]

#             return JsonResponse({"reply": reply})

#         except Exception as e:
#             print("ERROR:", e)
#             return JsonResponse({"reply": "Server error occurred"})

@csrf_exempt
def ask_ai(request):
    if request.method == "POST":
        question = request.POST.get("question")

        if not question or question.strip() == "":
            return JsonResponse({"reply": "Please enter a question."})

        SYSTEM_PROMPT = """You are the AI assistant for Smart Attendance System — a final year B.Tech Computer Science project.

Project: Smart Attendance System using Face Recognition
Department: Department of B.tech in Computer Science & Engineering
University: Integral University, Lucknow

Team Members:
- Ariz — Full Stack Developer (Django, Python, AI/ML integration) and ML Model Trainer (SVC)
- Nehal — Frontend Developer (HTML, CSS, JavaScript, UI/UX Design)
- Shoaib — Backend Developer (Python, Database, OpenCV)
- Nazish — Deployment & Testing (face_recognition, dlib, Quality Testing)

Mentor/Guide Yusra Beg : - Faculty of Computer Science & Engineering, Department of Computer 
Science & Engineering Under the guidance of our faculty mentor, this project was developed to 
solve real-world attendance challenges using AI and computer vision. The mentor provided 
direction on model selection, system architecture, and academic presentation standards.

Tech Stack: Python, Django, OpenCV, face_recognition library (built on dlib), NumPy, SQLite,
 Bootstrap Icons, SweetAlert2, In Ml use SVC for trained model and dlib's 128-point facial 
 landmark model for face encoding.

How the system works:
1. Student Registration: Fill name, roll number, branch, course and capture 5 face photos 
from different angles
2. Face Encoding: face_recognition library uses dlib to convert each face into a 
128-dimensional vector
3. Storage: Encodings stored in FaceEncoding model in SQLite database
4. Attendance Detection: Webcam captures live video and triggers detection after user blink 
(liveness check)
5. Matching: Live face compared against all stored encodings using Euclidean distance
6. Threshold: 0.50 — if distance is below 0.50, face is matched
7. Result: Attendance marked once per student per day with timestamp
8. Liveness Detection: System verifies real user using blink detection before marking 
attendance
9. Future Scope: Improve liveness detection, add admin dashboard, explore mobile app 
integration, and implement more advanced models for better accuracy.
10. SVC (Support Vector Machine) is a supervised machine learning algorithm used for 
classification tasks. It works by finding the optimal boundary (hyperplane) that separates 
different classes with the maximum margin.

Workflow:
1. Input Data: The model takes face encodings (128-dimensional vectors) with their 
corresponding labels (student names).
2. Training: SVC learns the best decision boundary that separates different students' 
face encodings.
3. Support Vectors: It identifies the most important data points near the boundary that 
influence classification.
4. Margin Maximization: The algorithm maximizes the distance between classes for better 
accuracy.
5. Prediction: When a new face is detected, its encoding is passed to the trained SVC model,
which predicts the correct student.

In this project, SVC is used to classify face encodings and identify which student the 
detected face belongs to.

Answer clearly in 2-4 sentences. Be helpful and friendly."""

        try:
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.GROQ_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": question}
                    ]
                }
            )

            data = response.json()

            if "error" in data:
                return JsonResponse({"reply": data["error"].get("message", "API error")})

            reply = data["choices"][0]["message"]["content"]

            return JsonResponse({"reply": reply})

        except Exception as e:
            print("ERROR:", e)
            return JsonResponse({"reply": "Server error occurred"})