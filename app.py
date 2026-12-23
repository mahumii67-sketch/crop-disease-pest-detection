
import os
import sqlite3
import uuid
import json

import numpy as np
from PIL import Image

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash
)

from werkzeug.utils import secure_filename

app = Flask(__name__)

# ---------------- CONFIGURATION ----------------

app.secret_key = os.environ.get(
    "SECRET_KEY", "crop_detection_project_secret_key"
)

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "crop_disease_model.keras"
)

CLASS_NAMES_PATH = os.path.join(
    BASE_DIR, "models", "class_names.json"
)

UPLOAD_FOLDER = os.path.join(
    BASE_DIR, "static", "uploads"
)

DATABASE = os.path.join(
    BASE_DIR, "database", "crop_detection.db"
)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(os.path.dirname(DATABASE), exist_ok=True)

# ---------------- AI MODEL ----------------

model = None
class_names = None


def load_ai_model():

    global model, class_names

    if model is not None and class_names is not None:
        return model, class_names

    import tensorflow as tf

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("AI model file not found in models folder.")

    if not os.path.exists(CLASS_NAMES_PATH):
        raise FileNotFoundError("class_names.json not found in models folder.")

    model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

    with open(CLASS_NAMES_PATH, "r") as file:
        class_names = json.load(file)

    if len(class_names) != model.output_shape[-1]:
        raise ValueError("Model output and class names do not match.")

    return model, class_names


# ---------------- DISEASE ADVICE ----------------

def get_advice(prediction):

    advice = {
        "healthy": (
            "The crop appears healthy. Continue regular watering, "
            "monitoring and proper field maintenance."
        ),

        "Early_blight": (
            "Remove affected leaves, avoid overhead watering and "
            "use an appropriate fungicide according to local guidance."
        ),

        "Late_blight": (
            "Remove infected plant material, avoid wet foliage and "
            "seek local agricultural guidance for suitable treatment."
        ),

        "Bacterial_spot": (
            "Remove severely affected leaves, avoid handling wet plants "
            "and use disease-free planting material."
        ),

        "Powdery_mildew": (
            "Improve air circulation, remove affected leaves and "
            "follow recommended disease management practices."
        ),

        "Spider_mites": (
            "Inspect the undersides of leaves, remove heavily affected "
            "leaves and seek suitable pest management advice."
        ),

        "Leaf_Mold": (
            "Improve ventilation, reduce excess humidity and remove "
            "infected leaves."
        ),

        "Septoria": (
            "Remove infected leaves, avoid splashing water and "
            "maintain proper spacing between plants."
        )
    }

    for keyword, suggestion in advice.items():
        if keyword.lower() in prediction.lower():
            return suggestion

    return (
        "Monitor the crop regularly, remove severely affected plant "
        "parts and consult a local agricultural expert for suitable treatment."
    )


# ---------------- IMAGE VALIDATION ----------------

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ---------------- DATABASE ----------------

def get_db_connection():

    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row

    return connection


def create_table():

    connection = get_db_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_name TEXT NOT NULL,
            detection_type TEXT NOT NULL,
            result TEXT DEFAULT 'Pending AI analysis',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.commit()
    connection.close()


# ---------------- AI PREDICTION ----------------

def predict_image(image_path):

    ai_model, names = load_ai_model()

    image = Image.open(image_path).convert("RGB")
    image = image.resize((128, 128))

    image_array = np.array(image, dtype=np.float32)

    image_array = np.expand_dims(image_array, axis=0)

    predictions = ai_model.predict(image_array, verbose=0)

    predicted_index = int(np.argmax(predictions[0]))

    prediction = names[predicted_index]

    confidence = float(predictions[0][predicted_index]) * 100

    return prediction, confidence


# ---------------- COMMON DETECTION FUNCTION ----------------

def process_upload(detection_type):

    if "crop_image" not in request.files:
        flash("Please select an image.")
        return redirect(url_for(detection_type))

    file = request.files["crop_image"]

    if file.filename == "":
        flash("No image selected.")
        return redirect(url_for(detection_type))

    if not allowed_file(file.filename):
        flash("Upload JPG, JPEG, PNG or WEBP images only.")
        return redirect(url_for(detection_type))

    original_name = secure_filename(file.filename)

    extension = original_name.rsplit(".", 1)[1].lower()

    unique_name = f"{uuid.uuid4().hex}.{extension}"

    image_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        unique_name
    )

    file.save(image_path)

    connection = get_db_connection()

    cursor = connection.execute(
        """
        INSERT INTO detections
        (image_name, detection_type, result)
        VALUES (?, ?, ?)
        """,
        (unique_name, detection_type.capitalize(), "Processing")
    )

    record_id = cursor.lastrowid
    connection.commit()

    try:

        prediction, confidence = predict_image(image_path)

        advice = get_advice(prediction)

        if detection_type == "pest":

            if "Spider_mites" in prediction:
                result = (
                    f"Pest-related category: {prediction} "
                    f"({confidence:.2f}%)"
                )
            else:
                result = (
                    f"Predicted category: {prediction} "
                    f"({confidence:.2f}%). "
                    "This model is not a general-purpose pest detector."
                )

        else:

            result = (
                f"Prediction: {prediction} "
                f"({confidence:.2f}%)"
            )

        connection.execute(
            "UPDATE detections SET result = ? WHERE id = ?",
            (result, record_id)
        )

        connection.commit()

    except Exception as error:

        print("AI Prediction Error:", error)

        prediction = None
        confidence = None
        advice = None

        result = (
            "Image uploaded, but AI prediction failed. "
            "Please check the TensorFlow environment and model files."
        )

        connection.execute(
            "UPDATE detections SET result = ? WHERE id = ?",
            (result, record_id)
        )

        connection.commit()

    finally:

        connection.close()

    page = "disease.html" if detection_type == "disease" else "pest.html"

    return render_template(
        page,
        uploaded_image=unique_name,
        result=result,
        prediction=prediction,
        confidence=confidence,
        advice=advice
    )


# ---------------- HOME PAGE ----------------

@app.route("/")
def home():

    return render_template("index.html")


# ---------------- DISEASE DETECTION ----------------

@app.route("/disease", methods=["GET", "POST"])
def disease():

    if request.method == "POST":
        return process_upload("disease")

    return render_template("disease.html")


# ---------------- PEST DETECTION ----------------

@app.route("/pest", methods=["GET", "POST"])
def pest():

    if request.method == "POST":
        return process_upload("pest")

    return render_template("pest.html")


# ---------------- CROP MANAGEMENT ----------------

@app.route("/management")
def management():

    return render_template("management.html")


# ---------------- DETECTION HISTORY ----------------

@app.route("/history")
def history():

    connection = get_db_connection()

    records = connection.execute(
        "SELECT * FROM detections ORDER BY id DESC"
    ).fetchall()

    connection.close()

    return render_template(
        "history.html",
        records=records
    )


# ---------------- ERROR HANDLING ----------------

@app.errorhandler(413)
def file_too_large(error):

    flash("Image size must be less than 10 MB.")

    return redirect(url_for("home"))


# Create database table when application starts
create_table()


# ---------------- MAIN ----------------

if __name__ == "__main__":

    app.run(debug=True)
