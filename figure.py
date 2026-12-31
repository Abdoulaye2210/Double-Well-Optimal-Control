"""Draws figure.png (value function and optimal control) and surface.png (the value function as a surface)."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageChops

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "legend.frameon": False, "savefig.dpi": 300, "savefig.facecolor": "white"})
GRAY, NAVY, BRICK = "#9b9b9b", "#1f3a5f", "#a63d2f"
from matplotlib.colors import LightSource, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import double_well_control as dw


def draw():
    x, t, V = dw.solve_hjb(801)
    phi, Z = dw.path_from_value(x, t, V)
    _, p0, s = dw.pontryagin()[0]
    ramp = LinearSegmentedColormap.from_list("ramp", ["#fbfaf6", "#d3dbe4", "#8fa5bf", "#4a6a93", NAVY])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained", width_ratios=[1.25, 1])
    k = slice(None, None, 8)
    m = np.abs(x) <= 1.6
    im = a.pcolormesh(t[k], x[m], V[k][:, m].T, cmap=ramp, shading="gouraud", vmin=0, rasterized=True)
    a.contour(t[k], x[m], V[k][:, m].T, levels=np.arange(0.25, 6.5, 0.5), colors="white", linewidths=0.5, alpha=0.8)
    free = dw.solve_ivp(lambda z, y: dw.drift(y), (0, 1), [-1.4, -0.6, 0.6, 1.4], dense_output=True).sol(t)
    for i, y in enumerate(free):
        a.plot(t, y, color="#6f6f6f", lw=0.9, ls=(0, (4, 3)), label="paths without control" if i == 0 else None)
    a.plot(t, phi, color=BRICK, lw=2.2, label="optimal path from $-1$")
    a.set(xlabel="time $t$", ylabel=r"position $\Phi$", xlim=(0, 1), ylim=(-1.6, 1.6))
    a.set_title("Value function $V(t,\\Phi)$", loc="left")
    fig.colorbar(im, ax=a, pad=0.02, ticks=[0, 1, 2, 3, 4, 5, 6]).outline.set_linewidth(0.6)
    b.plot(t[::12], Z[::12], color=NAVY, lw=0, marker="o", ms=3.2, mfc="white", mew=0.9, markevery=16, label="dynamic programming")
    b.plot(t, -s.sol(t)[1], color=BRICK, lw=1.5, label="Pontryagin's principle")
    b.set(xlabel="time $t$", ylabel="control $Z(t)$", xlim=(0, 1), ylim=(0, None))
    b.set_title("Optimal control", loc="left")
    b.margins(y=0.08)
    for ax in (a, b):
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, handlelength=1.6, columnspacing=1.0)
    return fig



def draw_surface():
    """The value function as a surface, with the optimal path on it."""
    x, t, V = dw.solve_hjb(801)
    phi, _ = dw.path_from_value(x, t, V)
    height = np.array([np.interp(phi[k], x, V[k]) for k in range(0, len(t), 10)])
    k, m = np.linspace(0, len(t) - 1, 121).astype(int), np.where(np.abs(x) <= 1.6)[0][::4]
    S, X, Z = *np.meshgrid(t[k], x[m], indexing="ij"), V[np.ix_(k, m)]
    ramp = LinearSegmentedColormap.from_list("ramp", ["#eef3f8", "#b4c7dc", "#6d8fb8", NAVY])
    rgb = LightSource(azdeg=300, altdeg=50).shade(Z, cmap=ramp, vert_exag=0.05, dx=S[1, 0] - S[0, 0], dy=X[0, 1] - X[0, 0], blend_mode="soft", vmin=0)
    fig = plt.figure(figsize=(5.4, 4.2))
    ax = fig.add_axes([0.02, 0.08, 0.95, 0.95], projection="3d", computed_zorder=False)
    ax.plot_surface(S, X, Z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=1)
    ax.plot(t[::10], phi[::10], height + 0.05, color=BRICK, lw=2.6, zorder=5)
    ax.plot(t[[0, -1]], phi[[0, -1]], [height[0] + 0.05, np.interp(phi[-1], x, V[-1]) + 0.05], "o", color=BRICK, ms=5, zorder=6)
    ax.view_init(27, 52)
    ax.set_box_aspect((1, 1.15, 0.8), zoom=0.95)
    ax.set(xlabel="time $t$", ylabel=r"position $\Phi$", zlabel="cost $V$", xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[-1.5, -1, -0.5, 0, 0.5, 1, 1.5], zticks=[0, 2, 4, 6])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"].update(color="#dedede", linewidth=0.5)
    fig.legend(handles=[Patch(fc="#6d8fb8", label="value function"), Line2D([], [], color=BRICK, lw=2.6, label="optimal path from $-1$")],
               loc="lower center", ncols=2, bbox_to_anchor=(0.5, 0.0))
    return fig


def save_without_margins(fig, name, margin=36):
    """Save the figure and cut the white border that a picture in space leaves around it."""
    fig.savefig(name)
    picture = Image.open(name).convert("RGB")
    x0, y0, x1, y1 = ImageChops.invert(picture).getbbox()
    picture.crop((max(x0 - margin, 0), max(y0 - margin, 0), min(x1 + margin, picture.width), min(y1 + margin, picture.height))).save(name)


if __name__ == "__main__":
    draw().savefig("figure.png", bbox_inches="tight")
    save_without_margins(draw_surface(), "surface.png")
