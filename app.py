import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="LeafCare", page_icon="🌿", layout="centered")

# ---------------- Styling ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input {font-family: 'Inter', sans-serif;}
#MainMenu, footer, header {visibility: hidden;}
.block-container {max-width: 780px; padding-top: 1.2rem; padding-bottom: 3rem;}

.hero {background: linear-gradient(135deg, #0b3d2e 0%, #1b7a4b 60%, #38b26d 100%);
  border-radius: 22px; padding: 34px 30px; color: #fff; margin-bottom: 22px;
  box-shadow: 0 10px 30px rgba(27,122,75,.25);}
.hero .tag {display:inline-block; background: rgba(255,255,255,.16); padding: 4px 12px;
  border-radius: 999px; font-size: .78rem; font-weight: 600; letter-spacing: .04em; margin-bottom: 12px;}
.hero h1 {margin: 0; font-size: 2.3rem; font-weight: 800; color: #fff; letter-spacing: -.02em;}
.hero p {margin: 8px 0 0; font-size: 1.02rem; opacity: .92; max-width: 560px;}

.step {display:flex; align-items:center; gap:10px; margin: 18px 0 8px; font-weight:700; font-size:1.05rem;}
.step .n {background:#1b7a4b; color:#fff; width:26px; height:26px; border-radius:50%;
  display:flex; align-items:center; justify-content:center; font-size:.85rem;}

.result {display:flex; align-items:center; gap:22px; padding: 22px; border-radius: 20px;
  border: 1px solid #e6ece8; background:#fff; box-shadow: 0 6px 22px rgba(0,0,0,.06); margin: 6px 0 16px;}
.ring {width:92px; height:92px; border-radius:50%; flex-shrink:0; display:flex;
  align-items:center; justify-content:center;}
.ring .in {width:70px; height:70px; border-radius:50%; background:#fff; display:flex;
  align-items:center; justify-content:center; font-weight:800; font-size:1.05rem; color:#14342a;}
.result .crop {font-size:.8rem; font-weight:600; color:#6b7f76; text-transform:uppercase; letter-spacing:.06em;}
.result .name {font-size:1.55rem; font-weight:800; color:#14342a; margin:2px 0 8px; line-height:1.2;}
.badge {display:inline-block; padding:4px 12px; border-radius:999px; font-size:.78rem; font-weight:700;}
.b-ok {background:#e3f6ea; color:#12683a;}
.b-mid {background:#fff0d6; color:#9a5b00;}
.b-high {background:#fde4e4; color:#a12020;}

.tip {display:flex; gap:12px; padding:12px 14px; background:#f5faf7; border:1px solid #e1eee6;
  border-radius:12px; margin-bottom:8px; color:#1d3a2f;}
.disclaimer {font-size:.82rem; color:#6b7f76; background:#f6f8f7; border-radius:12px;
  padding:12px 14px; margin-top:18px;}
div[data-testid="stTabs"] button {font-weight:600;}
</style>
<div class="hero">
  <div class="tag">AI · DEEP LEARNING · 38 CLASSES</div>
  <h1>🌿 LeafCare</h1>
  <p>Upload or capture a leaf photo and get an instant disease check with simple, practical advice.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- Model ----------------
@st.cache_resource
def load():
    model = tf.keras.models.load_model("model2b_finetuned.keras")
    names = json.load(open("class_names.json"))
    return model, names

model, class_names = load()

def pretty(name):
    crop, disease = name.split("___")
    return crop.replace("_", " ").strip(), disease.replace("_", " ").strip()

crops = sorted({pretty(n)[0] for n in class_names})

# ---------------- Advice ----------------
HEALTHY = ("No disease detected. The leaf looks healthy.",
           ["Water at the base of the plant, not over the leaves.",
            "Check your plants weekly so problems are caught early.",
            "Keep the field free of weeds and fallen leaves."])

HIGH = {"Late blight", "Haunglongbing (Citrus greening)", "Esca (Black Measles)",
        "Tomato Yellow Leaf Curl Virus", "Tomato mosaic virus"}

ADVICE = {
 "Apple scab": ("A fungal disease causing dark, scabby spots on leaves and fruit.",
    ["Remove and destroy fallen and infected leaves.", "Prune to improve air flow.",
     "Ask your local agriculture officer about a suitable fungicide."]),
 "Black rot": ("A fungal disease causing dark rotting spots on leaves and fruit.",
    ["Remove infected leaves, fruit and dead wood.", "Avoid overhead watering.",
     "Use a locally recommended fungicide if it spreads."]),
 "Cedar apple rust": ("A fungal disease causing bright orange-yellow spots on leaves.",
    ["Remove nearby juniper or cedar plants if possible.", "Remove infected leaves.",
     "Ask an expert about preventive fungicide timing."]),
 "Powdery mildew": ("A fungal disease that leaves a white powdery coating on leaves.",
    ["Remove badly affected leaves.", "Improve air circulation; avoid crowding plants.",
     "Use a recommended fungicide or sulphur-based spray if it spreads."]),
 "Cercospora leaf spot Gray leaf spot": ("A fungal disease causing grey, rectangular spots on corn leaves.",
    ["Rotate crops (do not plant corn after corn).", "Plough under crop residue after harvest.",
     "Choose resistant varieties next season."]),
 "Common rust": ("A fungal disease with small reddish-brown pustules on corn leaves.",
    ["Plant resistant hybrids next season.", "Monitor early; fungicide helps only if started early."]),
 "Northern Leaf Blight": ("A fungal disease causing long, tan, cigar-shaped lesions on corn.",
    ["Rotate crops and bury crop residue.", "Use resistant varieties.",
     "Consult an expert about fungicide if severe."]),
 "Esca (Black Measles)": ("A serious grapevine disease causing stripes and dark spots on leaves.",
    ["Prune out and burn infected wood.", "Disinfect pruning tools between vines.",
     "Contact an agriculture officer; there is no easy cure."]),
 "Leaf blight (Isariopsis Leaf Spot)": ("A fungal disease causing dark spots on grape leaves.",
    ["Remove infected leaves.", "Keep vines open to sun and air.",
     "Use a recommended fungicide if it spreads."]),
 "Haunglongbing (Citrus greening)": ("A serious bacterial disease spread by insects; leaves yellow in patches.",
    ["Isolate and report the tree to your agriculture officer immediately.",
     "Control the insect (psyllid) that spreads it.", "Infected trees usually cannot be cured."]),
 "Bacterial spot": ("A bacterial disease causing small, dark, water-soaked spots.",
    ["Remove infected leaves; avoid working in wet fields.", "Do not water over the leaves.",
     "Use disease-free seeds and rotate crops."]),
 "Early blight": ("A fungal disease causing brown spots with ring patterns on older leaves.",
    ["Remove the lowest infected leaves.", "Mulch to stop soil splashing onto leaves.",
     "Rotate crops and ask about a recommended fungicide."]),
 "Late blight": ("A fast-spreading disease causing large dark, water-soaked patches.",
    ["Act quickly: remove and destroy infected plants (do not compost).", "Avoid wet foliage.",
     "Contact an agriculture officer; it can spread across a field in days."]),
 "Leaf scorch": ("A fungal disease causing purple-brown spots that merge and dry the leaf.",
    ["Remove infected leaves.", "Water at the base and space plants well.",
     "Use clean planting material."]),
 "Leaf Mold": ("A fungal disease causing yellow patches with mold under the leaf.",
    ["Reduce humidity and improve ventilation.", "Remove infected leaves.", "Avoid wetting the leaves."]),
 "Septoria leaf spot": ("A fungal disease causing many small round spots with dark borders.",
    ["Remove infected lower leaves.", "Mulch and water at the base.",
     "Rotate crops; ask about a suitable fungicide."]),
 "Spider mites Two-spotted spider mite": ("Tiny pests that suck sap, causing speckled yellow leaves and fine webbing.",
    ["Spray leaves with a strong jet of water, including the underside.",
     "Neem-based sprays are a common low-toxicity option.", "Avoid very dry, dusty conditions."]),
 "Target Spot": ("A fungal disease causing brown spots with target-like rings.",
    ["Remove infected leaves.", "Improve air flow between plants.",
     "Rotate crops and ask about a suitable fungicide."]),
 "Tomato Yellow Leaf Curl Virus": ("A virus spread by whiteflies; leaves curl upwards and turn yellow.",
    ["Remove and destroy infected plants.", "Control whiteflies (yellow sticky traps, neem spray).",
     "Use resistant varieties and nets in the nursery."]),
 "Tomato mosaic virus": ("A virus causing mottled light and dark green leaves.",
    ["Remove and destroy infected plants.", "Wash hands and disinfect tools after handling.",
     "Do not handle tobacco before touching plants."]),
}

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("### 🌿 About LeafCare")
    st.write("A deep-learning system that recognises **38** crop-disease classes from a leaf photo.")
    st.markdown("**Model:** MobileNetV2 (fine-tuned)")
    st.markdown("**Validation accuracy:** 96.2%")
    st.markdown("**Model size:** about 9 MB")
    st.markdown("**Dataset:** PlantVillage (54,305 images)")
    st.divider()
    st.caption("Limitation: trained on single-leaf photos with plain backgrounds. "
               "It cannot reject non-leaf images.")

# ---------------- Input ----------------
st.markdown('<div class="step"><span class="n">1</span> Choose your crop</div>', unsafe_allow_html=True)
choice = st.selectbox("Crop", ["Not sure (detect automatically)"] + crops, label_visibility="collapsed")

st.markdown('<div class="step"><span class="n">2</span> Add a leaf photo</div>', unsafe_allow_html=True)
tab_up, tab_cam = st.tabs(["📁 Upload", "📷 Take photo"])
with tab_up:
    up = st.file_uploader("Upload", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
with tab_cam:
    cam = st.camera_input("Camera", label_visibility="collapsed")
file = up or cam
st.caption("Tip: a close-up of ONE leaf on a plain background gives the best result.")

# ---------------- Prediction ----------------
if file:
    img = Image.open(file).convert("RGB")
    x = np.array(img.resize((128, 128), Image.BILINEAR), dtype="float32")
    probs = model.predict(x[None], verbose=0)[0]

    if not choice.startswith("Not sure"):
        mask = np.array([pretty(n)[0] == choice for n in class_names], dtype="float32")
        probs = probs * mask
        if probs.sum() > 0:
            probs = probs / probs.sum()

    top3 = probs.argsort()[::-1][:3]
    crop, disease = pretty(class_names[top3[0]])
    conf = float(probs[top3[0]] * 100)
    healthy = disease.lower() == "healthy"

    if healthy:
        badge = '<span class="badge b-ok">● Healthy</span>'
    elif disease in HIGH:
        badge = '<span class="badge b-high">● High severity: act quickly</span>'
    else:
        badge = '<span class="badge b-mid">● Disease detected</span>'

    ring_color = "#1b7a4b" if conf >= 70 else "#e09b1a"
    title = "Healthy leaf" if healthy else disease

    st.markdown('<div class="step"><span class="n">3</span> Result</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 2])
    c1.image(img, use_container_width=True)
    c2.markdown(
        f'<div class="result"><div class="ring" style="background:conic-gradient({ring_color} {conf*3.6}deg,#e6ece8 0deg);">'
        f'<div class="in">{conf:.0f}%</div></div>'
        f'<div><div class="crop">{crop}</div><div class="name">{title}</div>{badge}</div></div>',
        unsafe_allow_html=True)

    if conf < 70:
        st.warning("Low confidence. Try a clearer, closer photo of a single leaf, and select the crop above.")

    about, steps = HEALTHY if healthy else ADVICE.get(
        disease, ("Please consult a local agriculture expert.", ["Show a clear photo to an expert."]))

    t1, t2, t3 = st.tabs(["ℹ️ About", "💡 What to do", "📊 Top 3"])
    with t1:
        st.write(about)
    with t2:
        for s in steps:
            st.markdown(f'<div class="tip"><div>✔</div><div>{s}</div></div>', unsafe_allow_html=True)
    with t3:
        for i in top3:
            c, d = pretty(class_names[i])
            st.progress(float(probs[i]), text=f"{c}: {d} ({probs[i]*100:.1f}%)")

    st.markdown('<div class="disclaimer">This is an AI aid, not a certified diagnosis. '
                'For chemicals and doses, follow advice from your local agriculture officer '
                'or Krishi Vigyan Kendra.</div>', unsafe_allow_html=True)
