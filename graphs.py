import re
import matplotlib.pyplot as plt

# =========================
# READ TRAIN LOG
# =========================

with open("train.log", "r") as f:
    logs = f.readlines()

# =========================
# EXTRACT LOSS VALUES
# =========================

loss_epochs = []
loss_values = []

loss_pattern = re.compile(
    r"'loss': ([0-9.]+).*'epoch': ([0-9.]+)"
)

for line in logs:

    match = loss_pattern.search(line)

    if match:

        loss = float(match.group(1))
        epoch = float(match.group(2))

        loss_values.append(loss)
        loss_epochs.append(epoch)

# =========================
# EXTRACT WER VALUES
# =========================

wer_epochs = []
wer_values = []

wer_pattern = re.compile(
    r"'eval_wer': ([0-9.]+).*'epoch': ([0-9.]+)"
)

for line in logs:

    match = wer_pattern.search(line)

    if match:

        wer = float(match.group(1))
        epoch = float(match.group(2))

        wer_values.append(wer)
        wer_epochs.append(epoch)

# =========================
# TRAINING LOSS GRAPH
# =========================

plt.figure(figsize=(8,5))

plt.plot(
    loss_epochs,
    loss_values,
    marker='o'
)

plt.title("Training Loss vs Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.grid(True)

plt.savefig("training_loss.png")

plt.show()

# =========================
# WER GRAPH
# =========================

plt.figure(figsize=(8,5))

plt.plot(
    wer_epochs,
    wer_values,
    marker='o'
)

plt.title("WER vs Epochs")
plt.xlabel("Epoch")
plt.ylabel("WER (%)")

plt.grid(True)

plt.savefig("wer_graph.png")

plt.show()

print("\nGraphs generated successfully!")
print("Saved:")
print(" - training_loss.png")
print(" - wer_graph.png")