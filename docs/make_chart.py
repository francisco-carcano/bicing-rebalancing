"""Draws the README chart from docs/demo_data.json. Usage: python docs/make_chart.py"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

DOCS = Path(__file__).resolve().parent
THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e1e0d9", base="#c3c2b7",
                  night="#2a78d6", hours="#eb6834", ramp=["#cde2fb", "#3987e5", "#0d366b"]),
    "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#2c2c2a", base="#4a4945",
                 night="#3987e5", hours="#d95926", ramp=["#184f95", "#6da7ec", "#e6f0fd"]),
}


def draw(name: str, data: dict) -> None:
    t = THEMES[name]
    fig, (city, curve) = plt.subplots(1, 2, figsize=(10.5, 4.5), facecolor=t["surface"],
                                      gridspec_kw={"width_ratios": [1, 1.3], "wspace": 0.28})
    for ax in (city, curve):
        ax.set_facecolor(t["surface"])
        ax.tick_params(colors=t["ink2"], labelsize=9, length=0)
        for side in ax.spines.values():
            side.set_visible(False)

    lat, lon = (np.array([s[k] for s in data["stations"]]) for k in (1, 2))
    night, hours = data["shifts"]["whole_night"], data["shifts"]["two_hours"]
    dots = city.scatter(lon, lat, c=night["unserved"]["no_moves"], s=13, linewidths=0, vmin=0, vmax=25,
                        cmap=LinearSegmentedColormap.from_list("riders", t["ramp"]))
    city.set_aspect(1 / np.cos(np.radians(lat.mean())))
    city.set_xticks([])
    city.set_yticks([])
    city.set_title("Riders left out per morning, no vans", color=t["ink"], fontsize=11, loc="left")
    bar = fig.colorbar(dots, ax=city, fraction=0.04, pad=0.02, ticks=[0, 10, 20], extend="max")
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=t["ink2"], labelsize=8, length=0)

    for shift, color, label, dy in ((night, t["night"], "Vans work 0:00-7:00", 20), (hours, t["hours"], "Vans work 5:00-7:00", 20)):
        base = shift["km"]["no_moves"]
        x = [0] + [r["vans"] for r in shift["curve"]]
        y = [0] + [100 * (r["km_per_morning"] / base - 1) for r in shift["curve"]]
        curve.plot(x, y, color=color, linewidth=2, marker="o", markersize=5)
        curve.annotate(label, (x[-2], y[-2]), xytext=(6, dy), textcoords="offset points", ha="center", color=t["ink"], fontsize=10)
    bicing = 100 * (night["km"]["real"] / night["km"]["no_moves"] - 1)
    curve.axhline(bicing, color=t["ink2"], linewidth=1, linestyle="--")
    curve.text(15, bicing - 0.15, f"What Bicing did, same nights: {bicing:.1f}%".replace("-", "−"), color=t["ink2"],
               fontsize=9, ha="right", va="top")
    curve.axhline(0, color=t["base"], linewidth=1)
    curve.set_ylim(-12.5, 1)
    curve.grid(axis="y", color=t["grid"], linewidth=0.8)
    curve.set_axisbelow(True)
    curve.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%".replace("-", "−"))
    curve.set_xlabel("Vans", color=t["ink2"], fontsize=9)
    curve.set_title("Change in morning cost against no vans", color=t["ink"], fontsize=11, loc="left")
    fig.suptitle("Van hours decide how much can be fixed before the morning peak", color=t["ink"], fontsize=13, x=0.06, ha="left", y=1.0)
    (DOCS / "figures").mkdir(exist_ok=True)
    fig.savefig(DOCS / "figures" / f"vans_{name}.png", dpi=160, facecolor=t["surface"], bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    demo = json.loads((DOCS / "demo_data.json").read_text(encoding="utf-8"))
    for theme in THEMES:
        draw(theme, demo)
