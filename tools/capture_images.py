
import cv2
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from database.database import add_student, add_embedding_to_student, get_student
from src.face_encoder import get_embedding

def get_name_and_roll():
    # Try interactive input first
    if sys.stdin.isatty():
        name = input("Enter student name: ")
        roll = input("Enter student roll number: ")
        return name, roll
    # Fallback to command-line arguments
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    print("Error: This script must be run in an interactive terminal or with name and roll as arguments.")
    print("Usage: python capture_images.py <name> <roll>")
    sys.exit(1)


name, roll = get_name_and_roll()

# Debug: print current working directory
print(f"[DEBUG] Current working directory: {os.getcwd()}")


# Add student to database
print(f"[DEBUG] Adding student: {name}, roll: {roll}")
add_student(name, roll)
print(f"[DEBUG] Student {name} should now be in the database.")

path = os.path.join(os.path.dirname(__file__), '..', 'datasets', name)
path = os.path.abspath(path)
print(f"[DEBUG] Dataset path to create: {path}")
try:
    os.makedirs(path, exist_ok=True)
    print(f"[DEBUG] Directory created or already exists: {path}")
except Exception as e:
    print(f"[ERROR] Could not create directory {path}: {e}")
    sys.exit(1)

cap = None
for cam_index in (1, 0):
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    if cap.isOpened():
        print(f"Camera opened on index {cam_index}")
        break
if cap is None or not cap.isOpened():
    raise RuntimeError("Could not open webcam (external or laptop camera)")

# Get existing image count from database
student_data = get_student(name)
if student_data and student_data["embeddings"]:
    count = len(student_data["embeddings"])
else:
    count = 0

while True:
    ret, frame = cap.read()

    cv2.imshow("Capture - Press S to Save", frame)

    key = cv2.waitKey(1)


    if key == ord('s'):
        img_filename = os.path.join(path, f"img{count}.jpg")
        try:
            success = cv2.imwrite(img_filename, frame)
            if success:
                print(f"[DEBUG] Saved image: {img_filename}")
            else:
                print(f"[ERROR] Failed to save image: {img_filename}")
        except Exception as e:
            print(f"[ERROR] Exception while saving image: {e}")
            continue
        # Generate face embedding from the captured frame
        print("Generating face embedding...")
        embedding = get_embedding(frame)
        if embedding is None:
            print(f"[ERROR] No embedding generated for {img_filename}. No face detected.")
        elif isinstance(embedding, list) and len(embedding) == 0:
            print(f"[ERROR] Empty embedding list for {img_filename}. No face detected.")
        elif isinstance(embedding, list):
            # If get_embedding returns a list of (embedding, bbox), take the first
            emb_val = embedding[0][0] if len(embedding) > 0 and isinstance(embedding[0], (tuple, list)) else embedding[0]
            add_embedding_to_student(name, img_filename, emb_val)
            print(f"[DEBUG] Embedding stored in database for {name} (Count: {count})")
        else:
            # If get_embedding returns a single embedding
            add_embedding_to_student(name, img_filename, embedding)
            print(f"[DEBUG] Embedding stored in database for {name} (Count: {count})")
        count += 1

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()