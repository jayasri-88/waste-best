import streamlit as st
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import random
import os

# ✅ Load model safely
MODEL_PATH = "waste_classifier.keras"  # make sure the file exists in the same folder

if os.path.exists(MODEL_PATH):
    model = load_model(MODEL_PATH)
else:
    st.error(f"Model file not found! Please ensure `{MODEL_PATH}` exists in the project directory.")
    st.stop()

# Classes
classes = ["cardboard", "paper", "plastic", "trash"]

# Suggestions for reuse/recycle
suggestions = {
    "cardboard": [
        "You can make a shoe rack.",
        "Create a DIY bookshelf.",
        "You can make a stationery holder.",
        "You can make a phone stand 📱.",
        "Recycle into new cardboard or paper products.",
        "You can make a kids’ playhouse.",
        "You can make a kitchen spice organizer.",
        "Shred and use as compost material.",
        "You can make a desktop organizer.",
        "Use for packaging or protective padding.",
        "You can make a magazine holder."
    ],
    "paper": [
        "Recycle into tissues or packaging.",
        "You can make a paper basket.",
        "You can make a photo frame.",
        "You can make a notebook cover.",
        "You can make a wall decoration.",
        "Use shredded paper for packing fragile items.",
        "You can make a table lamp shade.",
        "You can make an origami flower pot.",
        "Make DIY organizers from paper waste."
    ],
    "plastic": [
        "You can make a bird feeder.",
        "You can make a self-watering planter.",
        "You can make a pencil holder.",
        "You can make a candle holder.",
        "You can make a toothbrush holder.",
        "You can make a kids’ toy car.",
        "You can make a hanging garden.",
        "Recycle at a local plastic recycling facility.",
        "Reuse bottles as watering cans.",
        "Turn containers into kitchen storage.",
        "Transform it into a plant pot 🌱."
    ],
    "trash": [
        "Dispose responsibly to avoid pollution.",
        "Segregate to reduce landfill waste.",
        "Try composting organic waste instead.",
        "You can make a coin pouch from a toothpaste tube 💰.",
        "You can make a shopping bag from polythene covers 🛍️.",
        "You can make a raincoat for school bag using polythene covers 🎒.",
        "You can make a rope by braiding polythene covers 🪢.",
        "You can make a toy boat from toothpaste packs 🚤."
    ]
}

# Streamlit UI
st.title("♻️ Waste to Best Classifier")
st.write("Upload a waste image and get a prediction with eco-friendly suggestions.")
st.info("This app currently supports: **cardboard, paper, plastic, trash**.")

# File uploader
uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    try:
        # Preprocess image
        img = Image.open(uploaded_file).convert("RGB").resize((224, 224))
        st.image(img, caption="Uploaded Image", use_container_width=True)

        img_array = np.expand_dims(np.array(img) / 255.0, axis=0)

        # Predict
        prediction = model.predict(img_array)
        class_index = np.argmax(prediction)
        class_name = classes[class_index]
        confidence = prediction[0][class_index] * 100

        # Display results
        st.success(f"Prediction: **{class_name.capitalize()}** ({confidence:.2f}% confidence)")
        st.subheader("♻️ Eco-friendly suggestions:")
        for suggestion in random.sample(suggestions[class_name], min(3, len(suggestions[class_name]))):
            st.write(f"- {suggestion}")

        if confidence < 50:
            st.warning("⚠️ The prediction confidence is low. Please upload a clearer image for better results.")

    except Exception as e:
        st.error(f"❌ Error during prediction: {e}")
else:
    st.warning("Please upload an image to classify.")
