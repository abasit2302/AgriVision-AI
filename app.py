
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import hashlib
import time
import os
from pathlib import Path
from PIL import Image
from groq import Groq

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "agrivision_mobilenetv2.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"

st.set_page_config(
    page_title="AgriVision AI",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- DESIGN --------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --green: #176B45;
    --green-dark: #10452F;
    --green-light: #E8F3EC;
    --ink: #18352A;
    --muted: #718078;
    --background: #F4F7F4;
    --border: #E3EAE4;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--ink);
}

.block-container {
    max-width: 1450px;
    padding-top: 1.4rem;
}

h1, h2, h3, h4, p, label {
    color: var(--ink);
}

h1 {
    font-size: 2rem !important;
    font-weight: 800 !important;
}

h2 {
    font-size: 1.35rem !important;
    font-weight: 700 !important;
}

h3 {
    font-size: 1.05rem !important;
    font-weight: 700 !important;
}

.small-muted {
    color: var(--muted);
    font-size: 0.88rem;
}

.eyebrow {
    color: var(--green);
    font-size: 0.75rem;
    font-weight: 800;
    letter-spacing: 1.5px;
}

.hero {
    background: linear-gradient(115deg, #10452F, #176B45, #26865A);
    border-radius: 20px;
    padding: 27px 30px;
    color: white;
    margin-bottom: 18px;
}

.hero h1, .hero p {
    color: white !important;
}

.hero p {
    opacity: 0.9;
}

.panel, .feature-card, .metric-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 19px;
    margin-bottom: 10px;
}

.feature-card {
    min-height: 125px;
}

.feature-card p {
    color: var(--muted);
    font-size: 0.88rem;
}

.metric-value {
    color: var(--green);
    font-size: 1.65rem;
    font-weight: 800;
}

.metric-label {
    color: var(--muted);
    font-size: 0.8rem;
}

.section-heading {
    font-size: 1.1rem;
    font-weight: 750;
    margin: 15px 0 12px;
}

.result-banner {
    background: var(--green-light);
    border: 1px solid #CDE4D4;
    border-radius: 14px;
    padding: 17px;
}

.result-banner h2, .result-banner p {
    color: var(--green-dark) !important;
}

div.stButton > button {
    background: var(--green);
    color: white !important;
    border: 1px solid var(--green);
    border-radius: 10px;
    min-height: 42px;
    font-weight: 700;
}

div.stButton > button:hover {
    background: var(--green-dark);
    border-color: var(--green-dark);
}

div.stButton > button[kind="secondary"] {
    background: white;
    color: var(--ink) !important;
    border: 1px solid var(--border);
}

[data-testid="stSidebar"] {
    background: #103D2B;
}

[data-testid="stSidebar"] * {
    color: #F5FAF6;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #C7D9CE;
}

[data-testid="stSidebar"] div.stButton > button {
    background: transparent;
    border: 1px solid transparent;
    color: #EAF4ED !important;
    text-align: left;
    justify-content: flex-start;
}

[data-testid="stSidebar"] div.stButton > button:hover {
    background: #20583D;
}

.sidebar-brand {
    font-size: 1.3rem;
    font-weight: 800;
    letter-spacing: 1px;
}

.sidebar-sub {
    color: #BBD0C1;
    font-size: 0.72rem;
    letter-spacing: 1.5px;
    margin-bottom: 24px;
}

.sidebar-note {
    color: #BBD0C1;
    font-size: 0.75rem;
    border-top: 1px solid #315B44;
    padding-top: 15px;
    margin-top: 25px;
}

[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #B9CCBE;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 12px;
}

[data-testid="stChatMessage"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 12px;
}

.stProgress > div > div > div {
    background: var(--green);
}

hr {
    border-color: var(--border);
}

footer {
    visibility: hidden;
}

@media (max-width: 768px) {
    .block-container {
        padding-top: 1rem;
    }
    .hero {
        padding: 21px;
    }
}
</style>
""", unsafe_allow_html=True)


# -------------------- MODEL --------------------

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)

    with open(CLASS_PATH, "r") as f:
        names = json.load(f)

    if isinstance(names, dict):
        names = list(names.values())

    return model, names


# -------------------- DISEASE INFORMATION --------------------

def get_crop(label):
    if "Tomato" in label:
        return "Tomato"
    if "Potato" in label:
        return "Potato"
    if "Pepper" in label:
        return "Bell Pepper"
    return "Unknown"


def get_details(label):

    if "Bacterial_spot" in label:
        return (
            "Bacterial Spot",
            "Small dark, water-soaked spots may appear on leaves. Severe infections can cause yellowing.",
            "Remove heavily affected plant material, avoid overhead watering, and seek local agricultural guidance."
        )

    if "Early_blight" in label:
        return (
            "Early Blight",
            "Brown spots with circular or target-like rings may develop, often on older leaves.",
            "Remove affected leaves, improve airflow, and avoid wetting foliage during watering."
        )

    if "Late_blight" in label:
        return (
            "Late Blight",
            "Dark, water-soaked patches can develop and spread quickly in humid conditions.",
            "Remove affected plant material where appropriate and consult an agricultural expert promptly."
        )

    if "Leaf_Mold" in label:
        return (
            "Leaf Mold",
            "Yellowish patches may appear on the upper leaf surface, sometimes with mold underneath.",
            "Improve ventilation, reduce leaf wetness, and remove badly affected leaves."
        )

    if "Septoria_leaf_spot" in label:
        return (
            "Septoria Leaf Spot",
            "Small circular spots with darker edges may develop on leaves.",
            "Remove infected leaves, keep foliage dry, and maintain suitable plant spacing."
        )

    if "Spider_mites" in label:
        return (
            "Spider Mites",
            "Tiny pale spots, yellowing, or fine webbing may appear on leaves.",
            "Inspect the undersides of leaves and seek locally appropriate pest-management advice."
        )

    if "Target_Spot" in label:
        return (
            "Target Spot",
            "Brown lesions with concentric rings may appear on leaves.",
            "Remove affected leaves, improve airflow, and avoid prolonged leaf wetness."
        )

    if "YellowLeaf" in label:
        return (
            "Tomato Yellow Leaf Curl Virus",
            "Leaves may curl upward, turn yellow, and show reduced plant growth.",
            "Monitor whiteflies and consult an agricultural expert about appropriate crop management."
        )

    if "mosaic_virus" in label:
        return (
            "Tomato Mosaic Virus",
            "Leaves may show mottled light and dark green patterns or distortion.",
            "Maintain clean tools and hands. Seek expert advice about affected plants."
        )

    if "healthy" in label.lower():
        return (
            "Healthy Plant",
            "The model classified this leaf image as healthy.",
            "Continue regular crop monitoring, balanced watering, and appropriate crop care."
        )

    return (
        label.replace("_", " "),
        "The model identified this disease category. Check the result with an agricultural expert.",
        "Monitor the crop and seek locally appropriate agricultural advice before taking treatment action."
    )


# -------------------- SESSION STATE --------------------

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

if "history" not in st.session_state:
    st.session_state.history = []

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "image_hash" not in st.session_state:
    st.session_state.image_hash = None

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []


# -------------------- SIDEBAR --------------------

with st.sidebar:

    st.markdown(
        '<div class="sidebar-brand">AGRIVISION AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-sub">SMART FARMING INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    nav_items = [
        ("Dashboard", "Dashboard"),
        ("Disease Detection", "Disease Detection"),
        ("Farming Assistant", "Farming Assistant"),
        ("Scan History", "Scan History"),
        ("About Project", "About")
    ]

    for label, page in nav_items:

        if st.button(
            label,
            key="nav_" + page,
            use_container_width=True,
            type="primary" if st.session_state.page == page else "secondary"
        ):
            st.session_state.page = page
            st.rerun()

    st.markdown(
        '<div class="sidebar-note">AI-powered crop health assistance<br>Supporting Tomato, Potato and Bell Pepper</div>',
        unsafe_allow_html=True
    )


# -------------------- MODEL CHECK --------------------

if not MODEL_PATH.exists() or not CLASS_PATH.exists():
    st.error("The trained model or class_names.json is missing from the models folder.")
    st.stop()

try:
    model, class_names = load_model()
except Exception as e:
    st.error("The trained model could not be loaded.")
    st.code(str(e))
    st.stop()


# -------------------- DASHBOARD --------------------

if st.session_state.page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow" style="color:#D1EBDD">SMART AGRICULTURE PLATFORM</div>
        <h1>Grow healthier crops with AI.</h1>
        <p>Identify potential crop diseases from leaf images and get practical information to support better farming decisions.</p>
    </div>
    """, unsafe_allow_html=True)

    a, b, c = st.columns(3)

    with a:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">15</div>
            <div class="metric-label">Detection categories</div>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">3</div>
            <div class="metric-label">Supported crop types</div>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">95.15%</div>
            <div class="metric-label">Validation accuracy on PlantVillage split</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Your farming workspace</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:
        st.markdown("""
        <div class="feature-card">
            <h3>Crop Disease Detection</h3>
            <p>Upload a leaf photo or use your camera to check supported disease categories.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Open Disease Detection", use_container_width=True):
            st.session_state.page = "Disease Detection"
            st.rerun()

    with right:
        st.markdown("""
        <div class="feature-card">
            <h3>AI Farming Assistant</h3>
            <p>Ask agricultural questions in English, Urdu or Roman Urdu.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Open Farming Assistant", use_container_width=True):
            st.session_state.page = "Farming Assistant"
            st.rerun()

    st.markdown(
        '<div class="section-heading">Supported crops</div>',
        unsafe_allow_html=True
    )

    x, y, z = st.columns(3)

    with x:
        st.markdown(
            '<div class="feature-card"><h3>Tomato</h3><p>Multiple disease categories and healthy leaves.</p></div>',
            unsafe_allow_html=True
        )

    with y:
        st.markdown(
            '<div class="feature-card"><h3>Potato</h3><p>Early blight, late blight and healthy leaves.</p></div>',
            unsafe_allow_html=True
        )

    with z:
        st.markdown(
            '<div class="feature-card"><h3>Bell Pepper</h3><p>Bacterial spot and healthy leaves.</p></div>',
            unsafe_allow_html=True
        )

    st.caption("Model validation accuracy is not a guarantee of accuracy on real-world farm images.")


# -------------------- DISEASE DETECTION --------------------

elif st.session_state.page == "Disease Detection":

    st.markdown('<div class="eyebrow">IMAGE ANALYSIS</div>', unsafe_allow_html=True)
    st.title("Crop Disease Detection")
    st.markdown(
        '<p class="small-muted">Choose an image from your device or capture a photo using your camera.</p>',
        unsafe_allow_html=True
    )

    upload_col, camera_col = st.columns(2)

    with upload_col:
        st.markdown('<div class="section-heading">Upload from device</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Choose a leaf image",
            type=["jpg", "jpeg", "png"],
            key="device_upload"
        )

    with camera_col:
        st.markdown('<div class="section-heading">Take a photo</div>', unsafe_allow_html=True)
        camera_image = st.camera_input(
            "Capture crop leaf",
            key="camera_capture"
        )

    selected_image = camera_image if camera_image is not None else uploaded

    if selected_image is not None:

        image = Image.open(selected_image).convert("RGB")
        image_hash = hashlib.md5(selected_image.getvalue()).hexdigest()

        if image_hash != st.session_state.image_hash:
            st.session_state.image_hash = image_hash
            st.session_state.prediction = None

        st.markdown("---")

        preview_col, info_col = st.columns([1, 1])

        with preview_col:
            st.image(image, caption="Selected crop image", use_container_width=True)

        with info_col:

            st.markdown('<div class="section-heading">Image information</div>', unsafe_allow_html=True)

            st.write("Image dimensions:", str(image.width) + " × " + str(image.height))
            st.write("Supported crops: Tomato, Potato, Bell Pepper")
            st.write("Accepted formats: JPG, JPEG, PNG")

            analyze = st.button(
                "Analyze Crop Image",
                type="primary",
                use_container_width=True
            )

            if analyze:

                resized = image.resize((224, 224))
                array = np.asarray(resized).astype("float32")
                array = np.expand_dims(array, axis=0)

                with st.spinner("Analyzing your crop image..."):
                    probabilities = model.predict(array, verbose=0)[0]

                index = int(np.argmax(probabilities))
                label = class_names[index]
                confidence = float(probabilities[index])

                st.session_state.prediction = {
                    "label": label,
                    "confidence": confidence,
                    "hash": image_hash
                }

                name, symptoms, management = get_details(label)

                st.session_state.history.insert(0, {
                    "Crop": get_crop(label),
                    "Prediction": name,
                    "Confidence": round(confidence * 100, 2),
                    "Date": time.strftime("%Y-%m-%d %H:%M")
                })

                st.rerun()

        result = st.session_state.prediction

        if result and result["hash"] == image_hash:

            label = result["label"]
            confidence = result["confidence"]
            name, symptoms, management = get_details(label)

            st.markdown("---")
            st.markdown('<div class="section-heading">Analysis results</div>', unsafe_allow_html=True)

            result_col, confidence_col = st.columns([1.4, 1])

            with result_col:
                st.markdown(f"""
                <div class="result-banner">
                    <div class="eyebrow">MODEL PREDICTION</div>
                    <h2>{name}</h2>
                    <p style="margin-bottom:0">Crop: {get_crop(label)}</p>
                </div>
                """, unsafe_allow_html=True)

            with confidence_col:
                st.metric("Model confidence", f"{confidence * 100:.2f}%")
                st.progress(confidence)

            if confidence < 0.60:
                st.warning("This prediction has low confidence. Try a clearer image and seek expert confirmation.")

            detail_col, management_col = st.columns(2)

            with detail_col:
                st.markdown('<div class="panel"><h3>Symptoms</h3></div>', unsafe_allow_html=True)
                st.write(symptoms)

            with management_col:
                st.markdown('<div class="panel"><h3>Suggested management</h3></div>', unsafe_allow_html=True)
                st.write(management)

            st.info(
                "AI-generated prediction only. This model supports Tomato, Potato and Bell Pepper "
                "categories. It has not been established as a field diagnostic tool. Consult a local "
                "agricultural expert before applying treatments or pesticides."
            )

    else:
        st.markdown("""
        <div class="panel">
            <h3>Tips for a better result</h3>
            <p>Capture one leaf clearly.</p>
            <p>Use good natural lighting.</p>
            <p>Keep the leaf in focus.</p>
            <p>Avoid blurry images and distracting backgrounds.</p>
        </div>
        """, unsafe_allow_html=True)


# -------------------- AI FARMING ASSISTANT --------------------

elif st.session_state.page == "Farming Assistant":

    st.markdown('<div class="eyebrow">GROQ-POWERED AI</div>', unsafe_allow_html=True)
    st.title("AI Farming Assistant")

    st.markdown(
        '<p class="small-muted">Ask questions in English, Urdu or Roman Urdu.</p>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="hero">
        <h1>How can we help your crops?</h1>
        <p>Get practical agricultural guidance powered by generative AI.</p>
    </div>
    """, unsafe_allow_html=True)

    language = st.selectbox(
        "Choose your response language",
        ["English", "Urdu", "Roman Urdu"],
        key="assistant_language"
    )

    language_instructions = {
        "English": "Respond in simple, clear English.",
        "Urdu": "Respond in natural Urdu script using simple and understandable Urdu.",
        "Roman Urdu": "Respond in natural Roman Urdu using English letters to write Urdu."
    }

    st.markdown("---")

    if st.button("Clear Conversation"):
        st.session_state.chat_messages = []
        st.rerun()

    st.caption("Conversation is kept in the current application session.")

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_question = st.chat_input(
        "Ask about crops, diseases or farming..."
    )

    if user_question:

        st.session_state.chat_messages.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            try:
                api_key = st.secrets["GROQ_API_KEY"]
            except Exception:
                api_key = None

        if not api_key:
            st.error(
                "Groq API key not found. Configure GROQ_API_KEY in your environment or Streamlit secrets."
            )

        else:

            try:

                client = Groq(api_key=api_key)

                system_prompt = f"""
You are AgriVision AI, an agricultural assistant designed
especially for farmers in Pakistan.

Your responsibilities:
- Answer agricultural and crop health questions.
- Explain disease symptoms, causes and prevention.
- Provide practical and understandable farming guidance.
- Give special attention to Tomato, Potato and Bell Pepper.
- Understand English, Urdu and Roman Urdu.
- Ask follow-up questions when important details are missing.

RESPONSE LANGUAGE:
{language_instructions[language]}

IMPORTANT SAFETY RULES:
- Do not claim that you have diagnosed an image.
- The separate MobileNetV2 model handles image predictions.
- Never invent pesticide names, chemical dosages or application rates.
- Recommend following locally approved product labels.
- For serious crop problems, recommend a local agricultural officer.
- Clearly explain uncertainty.
- Do not claim to support every crop or plant disease.
- Never replace the image model's prediction with your own diagnosis.
- Keep answers clear and beginner-friendly.
"""

                prediction = st.session_state.prediction

                if prediction:
                    crop_context = (
                        "\nLatest image prediction from MobileNetV2: "
                        + prediction["label"]
                        + ". Model confidence: "
                        + str(round(prediction["confidence"] * 100, 2))
                        + "%. This is only a model prediction, not a confirmed diagnosis."
                    )
                else:
                    crop_context = "\nNo recent image prediction is available."

                messages = [
                    {
                        "role": "system",
                        "content": system_prompt + crop_context
                    }
                ]

                messages.extend(st.session_state.chat_messages[-12:])

                with st.chat_message("assistant"):

                    with st.spinner("AgriVision AI is thinking..."):

                        response = client.chat.completions.create(
                            model="qwen/qwen3.8-27b",
                            messages=messages,
                            temperature=0.5,
                            max_tokens=700
                        )

                        answer = response.choices[0].message.content

                    st.markdown(answer)

                st.session_state.chat_messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:
                st.error("The AI assistant could not generate a response.")
                st.code(str(e))


# -------------------- SCAN HISTORY --------------------

elif st.session_state.page == "Scan History":

    st.markdown('<div class="eyebrow">YOUR ACTIVITY</div>', unsafe_allow_html=True)
    st.title("Scan History")

    st.markdown(
        '<p class="small-muted">Your recent crop analysis records in this session.</p>',
        unsafe_allow_html=True
    )

    if st.session_state.history:

        st.metric("Total scans", len(st.session_state.history))

        st.dataframe(
            st.session_state.history,
            use_container_width=True,
            hide_index=True
        )

        if st.button("Clear Scan History"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info("No scans yet. Your analysis records will appear here.")


# -------------------- ABOUT --------------------

elif st.session_state.page == "About":

    st.markdown('<div class="eyebrow">ABOUT THE PLATFORM</div>', unsafe_allow_html=True)
    st.title("About AgriVision AI")

    st.markdown("""
    <div class="hero">
        <h1>Technology for smarter farming.</h1>
        <p>AgriVision AI is an AI-powered crop disease detection prototype designed to make crop health information more accessible.</p>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns(2)

    with left:
        st.markdown("""
        <div class="panel">
            <h3>How it works</h3>
            <p>1. Upload or capture a crop leaf image.</p>
            <p>2. MobileNetV2 analyzes the image.</p>
            <p>3. The system displays a predicted category and confidence.</p>
            <p>4. General symptoms and management information are provided.</p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="panel">
            <h3>Technology stack</h3>
            <p>Python</p>
            <p>TensorFlow and Keras</p>
            <p>MobileNetV2</p>
            <p>PlantVillage dataset</p>
            <p>Streamlit</p>
            <p>Groq API and Qwen</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-heading">Important limitations</div>', unsafe_allow_html=True)

    st.write(
        "The model was trained and evaluated using a PlantVillage dataset split. "
        "Its performance on real farm photographs may be different. It only supports "
        "the listed Tomato, Potato and Bell Pepper categories. Predictions should not "
        "replace professional agricultural diagnosis."
    )


# -------------------- FOOTER --------------------

st.markdown("---")
st.caption("AGRIVISION AI | Smart Crop Disease Detection & Farming Assistant")
