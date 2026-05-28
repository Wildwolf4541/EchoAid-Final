import whisper
from tqdm import tqdm
import pandas as pd
import os

# LOAD WHISPER MODEL
# tiny is fast enough for pseudo-label generation

model = whisper.load_model("tiny")

# MAIN DATASET PATH

dataset_path = "dataset/noisereduced-uaspeech"

# STORE RESULTS

rows = []

# TAKE ALL SPEAKERS

speakers = os.listdir(dataset_path)

print(f"\nFound {len(speakers)} speakers\n")

# LOOP THROUGH SPEAKERS

for speaker in speakers:

    speaker_path = os.path.join(
        dataset_path,
        speaker
    )

    # SKIP NON-FOLDERS

    if not os.path.isdir(speaker_path):
        continue

    print(f"\nProcessing Speaker: {speaker}")

    # TAKE ONLY FIRST 300 FILES

    files = sorted(
        os.listdir(speaker_path)
    )[:300]

    # PROCESS AUDIO FILES

    for file in tqdm(files):

        if not file.endswith(".wav"):
            continue

        audio_path = os.path.join(
            speaker_path,
            file
        )

        try:

            # WHISPER TRANSCRIPTION

            result = model.transcribe(
                audio_path
            )

            text = result["text"].strip()

            # SAVE ROW

            rows.append({
                "audio_path": audio_path,
                "text": text,
                "speaker": speaker
            })

            print(f"{file} DONE")

        except Exception as e:

            print(f"ERROR: {file}")
            print(e)

# CREATE DATAFRAME

df = pd.DataFrame(rows)

# SAVE CSV

df.to_csv(
    "metadata.csv",
    index=False
)

print("\nmetadata.csv created successfully!")
print(f"Total samples: {len(df)}")