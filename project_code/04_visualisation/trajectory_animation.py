"""Explanatory video for the 2-D master model.

The display separates model prediction from the protocol label and shows the
relative band-amplitude coordinates that contribute to the stored feature
vector. It is a visual demonstration, not an evaluation result or diagnosis.
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle

CONFIG = {"n_classes": 3, "hyperbolic_dim": 2}
STATE_NAMES = ["FOCUSED", "UNFOCUSED", "DROWSY"]
COLORS = ["#2f80c1", "#3d9b62", "#c94f5d"]
BAND_NAMES = ["Delta", "Theta", "Alpha", "Beta"]
AMPLITUDE_SLICES = [slice(28, 35), slice(63, 70), slice(98, 105), slice(133, 140)]


class PoincareBall:
    def __init__(self, c=1.0, eps=1e-5): self.c, self.eps = c, eps
    def project(self, x):
        norm = x.norm(dim=-1, keepdim=True).clamp_min(1e-15)
        maximum = (1 - self.eps) / np.sqrt(self.c)
        return torch.where(norm > maximum, x * maximum / norm, x)
    def expmap0(self, v):
        root = np.sqrt(self.c)
        norm = v.norm(dim=-1, keepdim=True).clamp_min(1e-15)
        return self.project(torch.tanh(root * norm) * v / (root * norm))
    def mobius_add(self, x, y):
        c = self.c
        x2, y2, xy = (x*x).sum(-1, keepdim=True), (y*y).sum(-1, keepdim=True), (x*y).sum(-1, keepdim=True)
        return self.project(((1 + 2*c*xy + c*y2)*x + (1 - c*x2)*y) / (1 + 2*c*xy + c*c*x2*y2).clamp_min(1e-12))
    def distance(self, x, y):
        root = np.sqrt(self.c)
        norm = self.mobius_add(-x, y).norm(dim=-1).clamp(1e-15, (1-self.eps)/root)
        return 2 * torch.atanh(root * norm) / root


class HyperbolicEEGNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.ball = PoincareBall()
        self.encoder = nn.Sequential(nn.Linear(input_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(.5), nn.Linear(64, 2))
        self.prototypes = nn.Parameter(torch.randn(3, 2) * 1e-3)
        self.scale = nn.Parameter(torch.tensor(10.0))
    def forward(self, x, return_details=False):
        embedding = self.ball.expmap0(self.encoder(x))
        prototypes = self.ball.project(self.prototypes)
        distances = torch.stack([self.ball.distance(embedding, p.expand_as(embedding)) for p in prototypes], dim=1)
        logits = -torch.abs(self.scale) * distances
        return (logits, embedding, distances) if return_details else logits


def create_explanatory_video(output="cognitive_state_explainer.mp4", frames_to_play=800):
    data = np.load("master_features.npz")
    x, protocol_y = data["X"], data["y"]
    frames_to_play = min(frames_to_play, len(x))
    band_amplitude = np.column_stack([x[:frames_to_play, block].mean(axis=1) for block in AMPLITUDE_SLICES])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HyperbolicEEGNet(x.shape[1]).to(device)
    model.load_state_dict(torch.load("hyperbolic_master_model.pth", map_location=device))
    model.eval()
    with torch.no_grad():
        logits, embeddings, distances = model(torch.tensor(x[:frames_to_play], dtype=torch.float32, device=device), True)
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
        embeddings, distances = embeddings.cpu().numpy(), distances.cpu().numpy()
        prototypes = model.ball.project(model.prototypes).cpu().numpy()
    predictions = probabilities.argmax(axis=1)
    entropy = -(probabilities * np.log(probabilities + 1e-12)).sum(axis=1) / np.log(3)

    fig = plt.figure(figsize=(14, 8), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.35])
    ax_ball = fig.add_subplot(grid[:, 0])
    ax_band = fig.add_subplot(grid[0, 1])
    ax_prob = fig.add_subplot(grid[1, 1])
    ax_ball.add_patch(Circle((0, 0), 1, fill=False, color="#263449", linewidth=2.2))
    ax_ball.set(xlim=(-1.15, 1.15), ylim=(-1.15, 1.15), aspect="equal", title="2-D Poincaré embedding trajectory")
    ax_ball.axis("off")
    for k, prototype in enumerate(prototypes):
        ax_ball.scatter(*prototype, marker="*", s=350, color=COLORS[k], edgecolor="black", label=f"{STATE_NAMES[k].title()} prototype")
    ax_ball.legend(loc="lower center", bbox_to_anchor=(.5, -.04), fontsize=8)
    trail, = ax_ball.plot([], [], color="#65758b", alpha=.55, linewidth=2)
    point = ax_ball.scatter([], [], s=120, edgecolors="black", zorder=5)
    status = ax_ball.text(-1.08, 1.07, "", fontsize=10, family="monospace", va="top",
                          bbox=dict(facecolor="white", edgecolor="#263449", boxstyle="round,pad=.5"))

    ax_band.set(title="Relative band-amplitude fluctuation", ylabel="standardised log variance")
    ax_band.axhline(0, color="#9aa7b5", linewidth=1)
    band_lines = [ax_band.plot([], [], label=name, linewidth=1.8)[0] for name in BAND_NAMES]
    ax_band.legend(ncol=4, fontsize=8)
    ax_prob.set(title="Model class probabilities", ylim=(0, 1), ylabel="probability")
    bars = ax_prob.bar(STATE_NAMES, [0, 0, 0], color=COLORS)
    note = ax_prob.text(.01, -.28, "", transform=ax_prob.transAxes, fontsize=9, va="top")

    def update(frame):
        history = 25
        start = max(0, frame - history + 1)
        trail.set_data(embeddings[start:frame+1, 0], embeddings[start:frame+1, 1])
        point.set_offsets(embeddings[frame:frame+1])
        point.set_color(COLORS[predictions[frame]])
        xs = np.arange(start, frame + 1) * 2
        for band, line in enumerate(band_lines):
            line.set_data(xs, band_amplitude[start:frame+1, band])
        ax_band.set_xlim(xs[0], max(xs[-1], xs[0] + 2))
        local = band_amplitude[start:frame+1]
        lo, hi = local.min() - .3, local.max() + .3
        ax_band.set_ylim(lo, hi if hi > lo else lo + 1)
        for k, bar in enumerate(bars): bar.set_height(probabilities[frame, k])
        pred, truth = predictions[frame], int(protocol_y[frame])
        dominant = BAND_NAMES[int(np.argmax(np.abs(band_amplitude[frame])))]
        status.set_text(f"WINDOW: {frame:04d}\nPREDICTED: {STATE_NAMES[pred]}\nPROTOCOL: {STATE_NAMES[truth]}\nCONFIDENCE: {probabilities[frame,pred]:.2f}\nNORMALISED ENTROPY: {entropy[frame]:.2f}")
        note.set_text(f"Nearest prototype: {STATE_NAMES[np.argmin(distances[frame])].title()}  |  Largest relative band deviation: {dominant}\nThe band display describes model inputs; it does not establish a physiological cause or clinical state.")
        return [trail, point, status, note, *band_lines, *bars]

    animation = FuncAnimation(fig, update, frames=frames_to_play, interval=100, blit=False)
    animation.save(output, writer="ffmpeg", fps=10, dpi=130)
    plt.close(fig)
    return output


if __name__ == "__main__":
    create_explanatory_video()
