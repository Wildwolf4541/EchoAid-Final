from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration
)

import librosa
import torch

MODEL_PATH = "./final_model"

processor = WhisperProcessor.from_pretrained(
    MODEL_PATH
)

model = WhisperForConditionalGeneration.from_pretrained(
    MODEL_PATH
)

device = "cuda" if torch.cuda.is_available() else "cpu"

model.to(device)

audio_path = "dataset/noisereduced-uaspeech/M11/M11_B1_C12_M7.wav"

audio, sr = librosa.load(
    audio_path,
    sr=16000
)

inputs = processor(
    audio,
    sampling_rate=16000,
    return_tensors="pt"
).input_features.to(device)

with torch.no_grad():

    predicted_ids = model.generate(
        inputs
    )

transcription = processor.batch_decode(
    predicted_ids,
    skip_special_tokens=True
)[0]

print("\nPrediction:")
print(transcription)