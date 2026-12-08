from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH = r'C:\Users\abida\Desktop\corn_disease_app\model\corn_model_inceptionV3.h5'
model = load_model(MODEL_PATH)

class_labels = ['Corn_Common_Rust', 'Corn_Gray_Leaf_Spot', 'Corn_Healthy', 'Corn_Northern_Leaf_Blight']

def prepare_image(image_path):
    img = load_img(image_path, target_size=(299, 299))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

@app.route('/', methods=['GET', 'POST'])
def index():
    predicted_class = None
    image_path = None

    if request.method == 'POST':
        file = request.files['image']
        if file:
            image_path = os.path.join('static', file.filename)
            file.save(image_path)

            img = prepare_image(image_path)
            prediction = model.predict(img)
            predicted_class = class_labels[np.argmax(prediction)]

    return render_template('index.html', label=predicted_class, image=image_path)

if __name__ == '__main__':
    app.run(debug=True)
