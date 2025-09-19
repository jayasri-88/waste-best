import streamlit as st
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import random
model = load_model("waste_classifier.h5")
classes = ["cardboard", "paper", "plastic", "trash"]
suggestions = {
    "cardboard": [
        "You can make a shoe rack ",
        "Create a DIY bookshelf ",
        "You can make a stationery holder ",
        "You can make a phone stand 📱",
        "Recycle into new cardboard or paper products.",
        "You can make a kids’ playhouse ",
        "You can make a kitchen spice organizer ",
        "Shred and use as compost material.",
        "You can make a desktop organizer ",
        "Use for packaging or protective padding.",
        "You can make a magazine holder ",
    ],
    "paper": [
        "Recycle into tissues or packaging.",
        "You can make a paper basket ",
        "You can make a photo frame ",
        "You can make a notebook cover ",
        "You can make a picture frame ",
        "You can make a wall decoration ",
        "Use shredded paper for packing fragile items.",
        "You can make a table lamp shade ",
        "You can make a origami flower pot ",
        "Make DIY organizers from paper waste.",
    ],
    "plastic": [
        "You can make a bird feeder ",
        "You can make a self-watering planter ",
        "You can make a pencil holder ",
        "You can make a candle holder ",
        "You can make a toothbrush holder ",
        "You can make a kids’ toy car ",
        "You can make a hanging garden ",
        "You can make a lamp stand ",
        "Recycle at a local plastic recycling facility.",
        "Reuse bottles as watering cans.",
        "Turn containers into kitchen storage.",
        "Transform it into a plant pot 🌱",
    ],
    "trash": [
        "Dispose responsibly to avoid pollution.",
        "Segregate to reduce landfill waste.",
        "Try composting organic waste instead.",
        "You can make a coin pouch from a toothpaste tube 💰",
        "You can make a shopping bag from polythene covers 🛍️",
        "You can make a raincoat for school bag using polythene covers 🎒",
        "You can make a rope by braiding polythene covers 🪢",
        "You can make a toy boat from toothpaste packs 🚤",
    ]
}
st.title("♻️ Waste to Best Classifier")
st.write("Upload a waste image and get a prediction with an eco-friendly suggestion.")
st.write("This app assists you only with [cardboard, paper, plastic, trash].")
uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])
if uploaded_file:
    try:
        img = Image.open(uploaded_file).convert("RGB").resize((224, 224))
        st.image(img, caption="Uploaded Image", use_container_width=True)
        img_array = np.expand_dims(np.array(img) / 255.0, axis=0)
        prediction = model.predict(img_array)
        class_index = np.argmax(prediction)
        class_name = classes[class_index]
        confidence = prediction[0][class_index] * 100

        st.success(f"Prediction: {class_name.capitalize()} ({confidence:.2f}% confidence)")
        st.write("Eco-friendly suggestions:")
        for suggestion in random.sample(suggestions[class_name], 3):  
            st.write(f"- {suggestion}")
        if confidence < 50:
            st.warning("The prediction confidence is low. Please upload a clear image of cardboard, paper, plastic, or trash for best results.")
    except Exception as e:
        st.error(f"Error: {e}")
else:
    st.warning("Please upload an image to classify.")