import streamlit as st
import librosa
import torch
from gtts import gTTS

from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration
)

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="EchoAid",
    page_icon="🎤",
    layout="centered"
)

st.title("🎤 EchoAid")
st.subheader(
    "AI-Based Speech Recognition System"
)

# =========================
# DEVICE
# =========================

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

# =========================
# LOAD MODELS
# =========================

# Base Whisper
base_processor = WhisperProcessor.from_pretrained(
    "openai/whisper-small"
)

base_model = WhisperForConditionalGeneration.from_pretrained(
    "openai/whisper-small"
).to(device)

# Fine-tuned Whisper
ft_processor = WhisperProcessor.from_pretrained(
    "./final_model"
)

ft_model = WhisperForConditionalGeneration.from_pretrained(
    "./final_model"
).to(device)

# =========================
# FILE UPLOAD
# =========================

uploaded_file = st.file_uploader(
    "Upload WAV Audio",
    type=["wav"]
)

# =========================
# MAIN PIPELINE
# =========================

if uploaded_file:

    # SAVE FILE

    with open("temp.wav", "wb") as f:
        f.write(uploaded_file.read())

    st.success("Audio Uploaded Successfully!")

    # =========================
    # PLAY ORIGINAL AUDIO
    # =========================

    st.subheader("🔊 Uploaded Audio")

    st.audio(
        "temp.wav",
        format="audio/wav"
    )

    # =========================
    # LOAD AUDIO
    # =========================

    audio, sr = librosa.load(
        "temp.wav",
        sr=16000
    )

    # =========================
    # BASE WHISPER
    # =========================

    base_inputs = base_processor(
        audio,
        sampling_rate=16000,
        return_tensors="pt"
    ).input_features.to(device)

    with torch.no_grad():

        base_ids = base_model.generate(
            base_inputs,
            language="en",
            task="transcribe",
            max_new_tokens=50,
            num_beams=5
        )

    base_text = base_processor.batch_decode(
        base_ids,
        skip_special_tokens=True
    )[0]

    # =========================
    # FINETUNED MODEL
    # =========================

    # Kept internally for hybrid/research pipeline

    ft_inputs = ft_processor(
        audio,
        sampling_rate=16000,
        return_tensors="pt"
    ).input_features.to(device)

    with torch.no_grad():

        ft_ids = ft_model.generate(
            ft_inputs,
            language="en",
            task="transcribe",
            max_new_tokens=50,
            num_beams=5
        )

    ft_text = ft_processor.batch_decode(
        ft_ids,
        skip_special_tokens=True
    )[0]

    # =========================
    # FINAL OUTPUT
    # =========================

    # Using robust conversational output

    final_text = base_text

    # =========================
    # SHOW TRANSCRIPTION
    # =========================

    st.subheader("📝 Transcription")

    st.success(final_text)

    # =========================
    # TEXT TO SPEECH
    # =========================

    if final_text.strip() != "":

        tts = gTTS(
            text=final_text,
            lang="en"
        )

        tts.save("output.mp3")

        st.subheader("🔊 Generated Speech")

        audio_file = open(
            "output.mp3",
            "rb"
        )

        st.audio(
            audio_file.read(),
            format="audio/mp3"
        )

    else:

        st.warning(
            "No transcription generated."
        )