import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import layers, models
from tensorflow.keras.applications.vgg16 import VGG16
from google.colab import drive

# Mount Google Drive to access the shared model file
drive.mount('/content/drive')

# This is the path to the model file in your friend's own Google Drive
model_path = '/content/drive/MyDrive/Colab Notebooks/lung_colon_cancer_model.h5' 

# Load the trained model
try:
    model = tf.keras.models.load_model(model_path)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please check that the file is in the correct location on your Google Drive.")
    exit()

# Define the labels for the classes
class_labels = ['Colon Adenocarcinoma', 'Colon Benign Tissue', 'Lung Adenocarcinoma', 'Lung Benign Tissue', 'Lung Squamous Cell Carcinoma']

# Define the prediction function your friend will use in the UI
def predict_image(image_file):
    
    img = image_file.resize((224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    predictions = model.predict(img_array)[0]
    
    predicted_probabilities = {label: float(prob) for label, prob in zip(class_labels, predictions)}
    
    return predicted_probabilities