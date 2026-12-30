import os
import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request, jsonify
from PIL import Image
from io import BytesIO

from keras.initializers import GlorotUniform
from keras.layers import Dense, BatchNormalization


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


CLASS_NAMES = [
    "daisy",
    "dandelion",
    "roses",
    "sunflowers",
    "tulips"
]


# Model paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

cnn_path = os.path.join(BASE_DIR, "flower_cnn_model.keras")
mobilenet_path = os.path.join(BASE_DIR, "flower_mobilenetv2_model.keras")


# --------------------------------------------------
# KERAS COMPATIBILITY PATCHES
# --------------------------------------------------

# Patch 1: GlorotUniform
_original_glorot_init = GlorotUniform.__init__

def compatible_glorot_init(
    self, *args, input_axes=None, output_axes=None, **kwargs
):
    _original_glorot_init(self, *args, **kwargs)

GlorotUniform.__init__ = compatible_glorot_init


# Patch 2: Dense
_original_dense_init = Dense.__init__

def compatible_dense_init(self, *args, **kwargs):
    kwargs.pop("quantization_config", None)
    _original_dense_init(self, *args, **kwargs)

Dense.__init__ = compatible_dense_init


# Patch 3: BatchNormalization
_original_bn_init = BatchNormalization.__init__

def compatible_bn_init(self, *args, **kwargs):
    kwargs.pop("renorm", None)
    kwargs.pop("renorm_clipping", None)
    kwargs.pop("renorm_momentum", None)
    _original_bn_init(self, *args, **kwargs)

BatchNormalization.__init__ = compatible_bn_init


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

print("Loading Custom CNN...")

cnn_model = tf.keras.models.load_model(
    cnn_path,
    compile=False
)

print("Custom CNN loaded successfully!")


print("Loading MobileNetV2...")

mobilenet_model = tf.keras.models.load_model(
    mobilenet_path,
    compile=False
)

print("MobileNetV2 loaded successfully!")
print("Both models loaded successfully!")


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def prepare_image(image):

    image = image.convert("RGB")
    image = image.resize((180, 180))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    return image_array


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict(model, image_array):

    predictions = model.predict(image_array, verbose=0)[0]

    index = int(np.argmax(predictions))

    return {
        "flower": CLASS_NAMES[index],
        "confidence": round(
            float(predictions[index]) * 100, 2
        )
    }


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------------------------
# PREDICTION API
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict_flower():

    if "image" not in request.files:
        return jsonify({
            "error": "Please upload an image."
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "error": "No image selected."
        }), 400

    try:
        image = Image.open(BytesIO(file.read()))
        image_array = prepare_image(image)

        cnn_result = predict(cnn_model, image_array)
        mobilenet_result = predict(
            mobilenet_model, image_array
        )

        return jsonify({
            "cnn": cnn_result,
            "mobilenet": mobilenet_result
        })

    except Exception:
        return jsonify({
            "error": "Could not process this image. Please try another image."
        }), 400


# --------------------------------------------------
# RUN FLASK
# --------------------------------------------------

if __name__ == "__main__":
    app.run(
        debug=True,
        use_reloader=False
    )
