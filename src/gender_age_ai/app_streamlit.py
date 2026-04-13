from __future__ import annotations

from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

try:
    from .predict import predict_image
except ImportError:  # pragma: no cover - allows running with streamlit run
    from predict import predict_image


st.set_page_config(page_title="Gender & Age Estimator", page_icon="A", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(245, 158, 11, 0.18), transparent 30%),
            radial-gradient(circle at 85% 10%, rgba(56, 189, 248, 0.16), transparent 22%),
            linear-gradient(135deg, #08111f 0%, #0f172a 48%, #111827 100%);
        color: #f8fafc;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero {
        position: relative;
        overflow: hidden;
        padding: 1.5rem 1.6rem;
        border-radius: 1.4rem;
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.18);
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.35);
        margin-bottom: 1rem;
    }
    .hero::before {
        content: "";
        position: absolute;
        inset: 0;
        background: linear-gradient(120deg, rgba(245, 158, 11, 0.1), rgba(56, 189, 248, 0.08), transparent 70%);
        pointer-events: none;
    }
    .hero-eyebrow {
        display: inline-block;
        margin: 0 0 0.75rem 0;
        padding: 0.35rem 0.65rem;
        border-radius: 999px;
        border: 1px solid rgba(245, 158, 11, 0.35);
        color: #fbbf24;
        font-size: 0.72rem;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        background: rgba(15, 23, 42, 0.5);
    }
    .hero-title {
        margin: 0;
        color: #f8fafc;
        font-size: clamp(2rem, 4vw, 3.8rem);
        line-height: 1.02;
        max-width: 14ch;
    }
    .hero-copy {
        margin: 0.9rem 0 0 0;
        max-width: 58ch;
        color: #cbd5e1;
        font-size: 1.02rem;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
        margin-top: 1.25rem;
    }
    .pill {
        border-radius: 999px;
        border: 1px solid rgba(148, 163, 184, 0.18);
        background: rgba(15, 23, 42, 0.66);
        color: #e2e8f0;
        padding: 0.45rem 0.8rem;
        font-size: 0.86rem;
    }
    .section-title {
        margin: 0 0 0.35rem 0;
        color: #f8fafc;
        font-size: 1.05rem;
        letter-spacing: 0.01em;
    }
    .section-copy {
        margin: 0;
        color: #cbd5e1;
        font-size: 0.95rem;
    }
    .panel {
        padding: 1rem;
        border-radius: 1.1rem;
        background: rgba(15, 23, 42, 0.76);
        border: 1px solid rgba(148, 163, 184, 0.14);
        box-shadow: 0 16px 40px rgba(0, 0, 0, 0.24);
        margin-bottom: 1rem;
    }
    .panel-soft {
        padding: 1rem;
        border-radius: 1.1rem;
        background: rgba(2, 6, 23, 0.45);
        border: 1px solid rgba(148, 163, 184, 0.12);
    }
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.9rem;
    }
    .metric-card {
        padding: 1rem;
        border-radius: 1rem;
        background: rgba(15, 23, 42, 0.82);
        border: 1px solid rgba(148, 163, 184, 0.14);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.02);
    }
    .metric-label {
        margin: 0 0 0.45rem 0;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.14em;
        font-size: 0.72rem;
    }
    .metric-value {
        margin: 0;
        color: #f8fafc;
        font-size: 1.5rem;
        font-weight: 700;
    }
    .metric-detail {
        margin: 0.35rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.92rem;
    }
    .upload-note {
        color: #94a3b8;
        font-size: 0.92rem;
    }
    .sidebar-box {
        padding: 1rem;
        border-radius: 1rem;
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.14);
        margin-bottom: 0.85rem;
    }
    .mini-list {
        margin: 0.75rem 0 0 1rem;
        color: #cbd5e1;
        padding-left: 1rem;
    }
    .mini-list li {
        margin-bottom: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="hero-eyebrow">Multitask AI Demo</div>
      <h1 class="hero-title">Gender Prediction & Age Estimation</h1>
      <p class="hero-copy">Upload a portrait-style image and the model will estimate gender and age from visual facial features. The interface is tuned for quick demos, clear results, and safe failure states.</p>
      <div class="pill-row">
        <span class="pill">ResNet18 backbone</span>
        <span class="pill">Face crop fallback</span>
        <span class="pill">Binary gender + age regression</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

checkpoint_default = Path("artifacts/gender_age_model.pt")
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-box">
          <div class="section-title">Model controls</div>
          <p class="section-copy">Point the demo at a trained checkpoint. If you have not trained yet, keep the default and the app will show a clear message instead of crashing.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    checkpoint_path = st.text_input("Checkpoint path", str(checkpoint_default))
    checkpoint_resolved = Path(checkpoint_path).expanduser() if checkpoint_path.strip() else None
    if checkpoint_resolved is None:
        st.warning("Enter a checkpoint path to enable inference.")
    elif checkpoint_resolved.exists():
        st.success(f"Checkpoint ready: {checkpoint_resolved}")
    else:
        st.error("Checkpoint file not found. Train the model or select a valid .pt file.")

    st.markdown(
        """
        <div class="sidebar-box">
          <div class="section-title">What to upload</div>
          <ul class="mini-list">
            <li>JPG, PNG, or WEBP files</li>
            <li>Front-facing or near-front facial photos</li>
            <li>Clear lighting gives the best results</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

main_col, info_col = st.columns([1.15, 0.85], gap="large")

with main_col:
    st.markdown(
        """
        <div class="panel">
          <div class="section-title">Upload image</div>
          <p class="section-copy">The app previews your image before running the model. It crops the largest face when possible, then falls back to the full image.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader("Choose a face image", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")

    image = None
    image_bytes = None
    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        try:
            image = Image.open(BytesIO(image_bytes)).convert("RGB")
        except UnidentifiedImageError:
            st.error("The uploaded file is not a valid image.")
            uploaded_file = None

    if image is not None:
        st.image(image, caption="Preview", width="stretch")
        st.caption("Tip: a centered face with minimal motion blur gives the most stable estimate.")
    else:
        st.markdown(
            """
            <div class="panel-soft">
              <p class="upload-note">No image selected yet. Use the uploader above to start a prediction.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    predict_disabled = image is None or image_bytes is None
    if st.button("Run prediction", type="primary", disabled=predict_disabled):
        checkpoint_ready = checkpoint_path.strip() and checkpoint_resolved is not None and checkpoint_resolved.exists()
        if not checkpoint_ready:
            st.error("Provide a valid checkpoint before running inference.")
        else:
            try:
                result = predict_image(checkpoint_resolved, BytesIO(image_bytes))
            except FileNotFoundError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
            else:
                st.session_state.last_prediction = result

with info_col:
    st.markdown(
        """
        <div class="panel">
          <div class="section-title">How it works</div>
          <p class="section-copy">A shared convolutional encoder extracts facial features, then two heads estimate gender and age. The UI keeps the checkpoint state explicit so the demo fails gracefully if the model is not trained yet.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="panel-soft">
          <div class="section-title">Use cases</div>
          <ul class="mini-list">
            <li>Marketing audience analysis</li>
            <li>Security and access screening</li>
            <li>Personalized content experiences</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="panel-soft">
          <div class="section-title">Model output</div>
          <p class="section-copy">Results appear below after a successful run. The age value is a regression estimate, so treat it as an approximate prediction rather than a strict label.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
st.markdown(
    """
    <div class="panel">
      <div class="section-title">Prediction result</div>
      <p class="section-copy">Current output from the latest successful inference.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

prediction = st.session_state.last_prediction
if prediction is None:
    st.info("Run a prediction to see age and gender estimates here.")
else:
    metric_left, metric_middle, metric_right = st.columns(3)
    with metric_left:
        st.markdown(
            f"""
            <div class="metric-card">
              <p class="metric-label">Gender</p>
              <p class="metric-value">{prediction['gender']}</p>
              <p class="metric-detail">Probability: {prediction['gender_probability']:.2%}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with metric_middle:
        st.markdown(
            f"""
            <div class="metric-card">
              <p class="metric-label">Estimated age</p>
              <p class="metric-value">{prediction['age']:.1f}</p>
              <p class="metric-detail">Years old, approximate regression output</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with metric_right:
        st.markdown(
            """
            <div class="metric-card">
              <p class="metric-label">Pipeline</p>
              <p class="metric-value">Ready</p>
              <p class="metric-detail">Face crop + model checkpoint loaded successfully</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.success(f"Gender probability: {prediction['gender_probability']:.2%}")
