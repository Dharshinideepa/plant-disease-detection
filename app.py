import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")

@st.cache_resource
def load():
    model = tf.keras.models.load_model("model2b_finetuned.keras")   # changed: MobileNetV2
    names = json.load(open("class_names.json"))
    return model, names

model, class_names = load()

def pretty(name):
    crop, disease = name.split("___")
    return crop.replace("_", " "), disease.replace("_", " ")

st.title("🌿 Plant Leaf Disease Detection")
st.write("Upload a clear photo of a single leaf. The model recognises 38 crop-disease classes.")

file = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded leaf", width=300)

    x = np.array(img.resize((128, 128), Image.BILINEAR), dtype="float32")
    # changed: no preprocess_input here, because the MobileNetV2 model
    # already rescales pixels inside its first layer
    probs = model.predict(x[None], verbose=0)[0]

    top3 = probs.argsort()[::-1][:3]
    crop, disease = pretty(class_names[top3[0]])
    conf = probs[top3[0]] * 100

    st.subheader(f"{crop}: {disease}")
    st.write(f"Confidence: **{conf:.1f}%**")
    if conf < 60:
        st.warning("Low confidence. Try a clearer, closer photo of one leaf.")

    st.write("Top 3 predictions:")
    for i in top3:
        c, d = pretty(class_names[i])
        st.progress(float(probs[i]), text=f"{c}: {d} ({probs[i]*100:.1f}%)")