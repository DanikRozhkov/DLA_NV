import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_spectrogram_to_numpy(spectrogram):
    spectrogram = spectrogram.detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(8, 3))
    im = ax.imshow(spectrogram, origin="lower", aspect="auto", interpolation="none")
    fig.colorbar(im, ax=ax)
    ax.set_xlabel("Frame")
    ax.set_ylabel("Mel channel")
    fig.tight_layout()

    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    image = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    image = image.reshape(height, width, 4)[:, :, :3]

    plt.close(fig)
    return image
