from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration
)

import librosa
import torch

audio_path = "dataset/noisereduced-uaspeech/M11/M11_B1_C12_M7.wav"

device = "cuda" if torch.cuda.is_available() else "cpu"


# BASE MODEL

base_processor = WhisperProcessor.from_pretrained(
    "openai/whisper-small"
)

base_model = WhisperForConditionalGeneration.from_pretrained(
    "openai/whisper-small"
).to(device)


# FINETUNED MODEL

ft_processor = WhisperProcessor.from_pretrained(
    "./final_model"
)

ft_model = WhisperForConditionalGeneration.from_pretrained(
    "./final_model"
).to(device)


# LOAD AUDIO

audio, sr = librosa.load(
    audio_path,
    sr=16000
)


# BASE PREDICTION

inputs = base_processor(
    audio,
    sampling_rate=16000,
    return_tensors="pt"
).input_features.to(device)

with torch.no_grad():

    ids = base_model.generate(inputs)

base_text = base_processor.batch_decode(
    ids,
    skip_special_tokens=True
)[0]


# FINETUNED PREDICTION

inputs = ft_processor(
    audio,
    sampling_rate=16000,
    return_tensors="pt"
).input_features.to(device)

with torch.no_grad():

    ids = ft_model.generate(inputs)

ft_text = ft_processor.batch_decode(
    ids,
    skip_special_tokens=True
)[0]


print("\nBASE WHISPER:")
print(base_text)

print("\nFINE-TUNED WHISPER:")
print(ft_text)