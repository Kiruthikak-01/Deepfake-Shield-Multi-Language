"""Streamlit Web UI for AI Voice Deepfake Shield."""

import sys
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import requests
import io
import soundfile as sf
import numpy as np

from frontend.utils import (
    load_audio_from_bytes,
    create_waveform_plot,
    create_spectrogram_plot,
    get_prediction_color,
    get_prediction_emoji,
    format_duration,
)


# Page Configuration
st.set_page_config(
    page_title="AI Voice Deepfake Shield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #3B82F6 0%, #8B5CF6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #94A3B8;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 18px;
        text-align: center;
    }
    .status-badge-spoof {
        background-color: rgba(239, 68, 68, 0.2);
        color: #F87171;
        border: 1px solid #EF4444;
        border-radius: 8px;
        padding: 10px 16px;
        font-size: 1.2rem;
        font-weight: bold;
        text-align: center;
    }
    .status-badge-genuine {
        background-color: rgba(34, 197, 94, 0.2);
        color: #4ADE80;
        border: 1px solid #22C55E;
        border-radius: 8px;
        padding: 10px 16px;
        font-size: 1.2rem;
        font-weight: bold;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_local_model():
    """Load local inference model as fallback if API is not running."""
    try:
        from models.baseline import MLPBaseline
        from api.inference import InferenceEngine
        model = MLPBaseline(input_size=64000)
        return InferenceEngine(model=model, device="cpu")
    except Exception as e:
        return None


def run_prediction(audio_bytes: bytes, filename: str, api_url: str, threshold: float, use_local: bool):
    """Run prediction via API or fallback local engine."""
    if not use_local and api_url:
        try:
            files = {"audio": (filename, audio_bytes, "audio/wav")}
            params = {"threshold": threshold}
            response = requests.post(f"{api_url}/predict", files=files, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                return data["spoof_probability"], data["label"], data["confidence"], "FastAPI Backend"
        except Exception:
            pass  # Fallback to local engine

    # Local fallback engine
    engine = get_local_model()
    if engine is not None:
        spoof_prob, label, confidence = engine.predict_from_file(audio_bytes, threshold=threshold)
        return spoof_prob, label, confidence, "Embedded Engine (Local)"
    
    raise RuntimeError("Inference engine could not be initialized.")


def main():
    st.markdown('<div class="main-header">🛡️ AI Voice Deepfake Shield</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Real-time Multilingual Detection of AI-Synthesized & Cloned Voice vs Genuine Human Speech</div>', unsafe_allow_html=True)

    # Sidebar Controls
    with st.sidebar:
        st.header("⚙️ System Settings")
        
        backend_mode = st.radio(
            "Inference Mode",
            ["Auto (FastAPI + Local Fallback)", "Local Embedded Model Only"],
            help="Choose whether to route requests to the REST API or run directly in Python.",
        )
        use_local_only = (backend_mode == "Local Embedded Model Only")

        api_url = st.text_input(
            "Backend API URL",
            value="http://localhost:8000",
            disabled=use_local_only,
            help="URL of the FastAPI server.",
        )

        st.markdown("---")
        st.header("🎯 Classification Settings")
        language = st.selectbox(
            "Speech Language Focus",
            ["Tamil 🇮🇳", "English 🇬🇧/🇺🇸", "Multilingual 🌐"],
            help="Select the target language context for model optimization.",
        )
        threshold = st.slider(
            "Spoof Sensitivity Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.50,
            step=0.01,
            help="Lower values increase sensitivity to detect synthetic speech; higher values reduce false alarms.",
        )

        st.markdown("---")
        st.markdown("### 📊 Supported Formats")
        st.markdown("- **WAV** (recommended)\n- **MP3**\n- **FLAC**\n- **M4A / AAC**\n- Duration: 0.5s – 30.0s")

    # Main Layout
    col_left, col_right = st.columns([1.1, 1], gap="large")

    with col_left:
        st.subheader("📥 Input Audio Source")

        tab_upload, tab_mic, tab_example = st.tabs(["📁 File Upload", "🎙️ Live Microphone", "🎵 Synthetic Demo Audio"])

        audio_bytes = None
        audio_filename = "sample.wav"

        with tab_upload:
            uploaded_file = st.file_uploader(
                "Upload a voice recording",
                type=["wav", "mp3", "m4a", "flac"],
                help="Select an audio recording to analyze.",
            )
            if uploaded_file is not None:
                audio_bytes = uploaded_file.read()
                audio_filename = uploaded_file.name

        with tab_mic:
            st.markdown("Record a short voice sample (1–5 seconds) to test in real-time:")
            if hasattr(st, "audio_input"):
                mic_audio = st.audio_input("Record audio sample")
                if mic_audio is not None:
                    audio_bytes = mic_audio.read()
                    audio_filename = "live_mic_sample.wav"
            else:
                st.info("Live microphone input requires Streamlit version >= 1.40.0. Please use file upload.")

        with tab_example:
            sample_type = st.selectbox(
                "Choose a synthetic test pattern",
                ["440 Hz Pure Sine Tone", "Multi-harmonic Synthetic Wave", "Frequency Chirp (Sweep)"],
            )
            if st.button("Generate & Load Demo Audio"):
                sr = 16000
                duration = 3.0
                t = np.linspace(0, duration, int(sr * duration), endpoint=False)
                if sample_type == "440 Hz Pure Sine Tone":
                    sig = 0.5 * np.sin(2 * np.pi * 440 * t)
                elif sample_type == "Multi-harmonic Synthetic Wave":
                    sig = 0.4 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 880 * t)
                else:
                    sig = 0.5 * np.sin(2 * np.pi * (100 + 400 * t / duration) * t)
                
                buf = io.BytesIO()
                sf.write(buf, sig.astype(np.float32), sr, format="WAV")
                audio_bytes = buf.getvalue()
                audio_filename = "demo_synthetic.wav"
                st.session_state["demo_audio"] = audio_bytes

        if audio_bytes is None and "demo_audio" in st.session_state:
            audio_bytes = st.session_state["demo_audio"]

        if audio_bytes is not None:
            st.markdown("#### 🎧 Audio Player")
            st.audio(audio_bytes)

            # Visualizations
            try:
                audio_arr, sr = load_audio_from_bytes(audio_bytes, sr=16000)
                dur_sec = len(audio_arr) / sr

                st.caption(f"Audio Properties: Sample Rate: **{sr} Hz** | Duration: **{dur_sec:.2f}s** ({format_duration(dur_sec)})")

                viz_tab1, viz_tab2 = st.tabs(["📈 Waveform", "🌈 Mel-Spectrogram"])
                with viz_tab1:
                    fig_wave = create_waveform_plot(audio_arr, sr=sr, title=f"Waveform - {audio_filename}")
                    st.pyplot(fig_wave, use_container_width=True)
                with viz_tab2:
                    fig_spec = create_spectrogram_plot(audio_arr, sr=sr, title=f"Mel-Spectrogram - {audio_filename}")
                    st.pyplot(fig_spec, use_container_width=True)

            except Exception as e:
                st.warning(f"Could not render audio spectrogram: {e}")

    with col_right:
        st.subheader("🔍 Deepfake Analysis")

        if audio_bytes is not None:
            if st.button("🚀 Analyze Audio Sample", type="primary", use_container_width=True):
                with st.spinner("Analyzing spectral patterns and acoustic cues..."):
                    try:
                        spoof_prob, label, confidence, engine_name = run_prediction(
                            audio_bytes=audio_bytes,
                            filename=audio_filename,
                            api_url=api_url,
                            threshold=threshold,
                            use_local=use_local_only,
                        )

                        st.markdown("---")
                        st.caption(f"Inference Provider: **{engine_name}**")

                        # Status Banner
                        if label == "spoof":
                            st.markdown('<div class="status-badge-spoof">⚠️ DETECTED AS AI-GENERATED (SPOOF)</div>', unsafe_allow_html=True)
                        else:
                            st.markdown('<div class="status-badge-genuine">✅ VERIFIED AS BONA-FIDE (GENUINE HUMAN)</div>', unsafe_allow_html=True)

                        st.write("")

                        # Metrics Display
                        m_col1, m_col2, m_col3 = st.columns(3)
                        with m_col1:
                            st.metric("Spoof Probability", f"{spoof_prob:.1%}")
                        with m_col2:
                            st.metric("Genuine Probability", f"{(1 - spoof_prob):.1%}")
                        with m_col3:
                            st.metric("Model Confidence", f"{confidence:.1%}")

                        # Probability Bar
                        st.markdown("**Spoof Risk Scale:**")
                        st.progress(float(spoof_prob))

                        # Technical Diagnosis Breakdown
                        st.markdown("#### 📋 Diagnostic Report")
                        risk_level = "High" if spoof_prob >= 0.7 else "Moderate" if spoof_prob >= 0.4 else "Low"
                        st.info(f"""
                        - **Classification**: **`{label.upper()}`** (Threshold: `{threshold:.2f}`)
                        - **Deepfake Risk Level**: **`{risk_level}`**
                        - **Acoustic Artifacts Score**: `{spoof_prob:.4f}`
                        - **Decision Delta**: `{(spoof_prob - threshold):+.4f}`
                        """)

                    except Exception as err:
                        st.error(f"Inference Failed: {err}")
        else:
            st.info("👈 Upload an audio file or select demo audio on the left to begin analysis.")

    # Footer
    st.markdown("---")
    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        st.caption("🛡️ **AI Voice Deepfake Shield** v0.1.0")
    with f_col2:
        st.caption("🌐 Multi-Dataset Support: ASVspoof2019, WaveFake, MLAAD")
    with f_col3:
        st.caption("⚡ Powered by PyTorch & FastAPI")


if __name__ == "__main__":
    main()
