"""Draws figure.png (level curves of the value function, and the control by two methods) and
surface.png (the value function as a surface)."""

from PIL import Image, ImageChops
from plotstyle import *
import double_well_control as dw


def data(n=801):
    x, t, V = dw.solve_hjb(n)
    phi, Z = dw.path_from_value(x, t, V)
    return x, t, V, phi, Z, dw.pontryagin()[0][2].sol


def level_curves(ax, x, t, V, phi, sol, labels=True):
    """Level curves of V, two paths without control, and the optimal path."""
    k, m = slice(None, None, 10), np.abs(x) <= 1.7
    c = ax.contour(t[k], x[m], V[k][:, m].T, levels=[0.05, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6], colors="#9C9C9C", linewidths=1.0)
    free = dw.solve_ivp(lambda s, y: dw.drift(y), (0, 1), [-1.5, -0.45, 0.45, 1.5], dense_output=True).sol(t)
    for y in free:
        ax.plot(t, y, color=BLUE, lw=1.5, ls=DASH)
    ax.plot(t, phi, color=BRICK, lw=3.0)
    ax.set(ylabel=r"position $\Phi$", xlim=(0, 1), ylim=(-1.6, 1.6), yticks=[-1.5, -1, -0.5, 0, 0.5, 1, 1.5])
    if labels:
        low = np.abs(x + 0.35) <= 1.25                                     # V decreases with the position there
        at = {0.05: 0.20, 0.25: 0.10, 0.5: 0.10, 1: 0.60, 1.5: 0.25, 2: 0.45, 3: 0.62, 4: 0.83, 5: 0.93}
        spots = [(s, np.interp(-v, -V[int(s * (len(t) - 1))][low], x[low])) for v, s in at.items()]
        ax.clabel(c, fmt="%g", fontsize=11, colors="#444444", inline_spacing=4, manual=spots)
    return free


def draw():
    x, t, V, phi, Z, sol = data()
    fig = plt.figure(figsize=(7.0, 9.3))
    a = axes(fig, 0.85, 5.35, 5.95, 3.6)
    b = axes(fig, 0.85, 3.0, 5.95, 1.95)
    c = axes(fig, 0.85, 1.75, 5.95, 0.85)
    free = level_curves(a, x, t, V, phi, sol)
    a.set_title(r"(a) level curves of $V(t,\Phi)$ and the optimal path", loc="left")
    cross = dw.brentq(lambda s: sol(s)[0], 0.3, 0.9)
    callout(a, "optimal path", (0.30, 0.07), (t, phi), (0.40, -0.42), BRICK, 1.5)
    callout(a, "without control the\nparticle goes to $\\pm 1$", (0.33, 0.92), (t, free[2]), (0.50, 0.64), BLUE)
    callout(a, f"passes the barrier\nat $t={cross:.3f}$", (0.86, -0.47), ([cross], [0.0]), (cross, 0.0), "black", 2.0)

    b.plot(t, Z, color="#A6CDE8", lw=7.0, solid_capstyle="butt")
    b.plot(t, -sol(t)[1], color="black", lw=1.5)
    b.set(ylabel="control $Z(t)$", xlim=(0, 1), ylim=(1.0, 2.0), yticks=[1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
    b.set_title("(b) the control, computed by two methods", loc="left")
    top = np.argmax(-sol(t)[1])
    callout(b, f"largest force {-sol(t)[1][top]:.3f}\nat $t={t[top]:.2f}$", (0.33, 1.42), ([t[top]], [-sol(t)[1][top]]), (t[top], 1.86), "black", 3.5)
    c.axhline(0, color=GRAY, lw=0.9)
    c.plot(t, 1000 * (Z + sol(t)[1]), color=BRICK, lw=1.6)
    c.set(xlabel="time $t$", ylabel="$10^3\\,\\Delta Z$", xlim=(0, 1), ylim=(-6, 4), yticks=[-5, 0])
    c.set_title("(c) difference between the two methods", loc="left")
    for ax in (a, b):
        ax.tick_params(labelbottom=False)
    for ax in (a, b, c):
        ax.yaxis.set_label_coords(-0.105, 0.5)
    key(fig, [line("#9C9C9C", "level curves of $V$", 1.0), line(BLUE, "path without control", 1.5, DASH), line(BRICK, "optimal path", 3.0),
              line("black", "$Z$, Pontryagin's principle", 1.5), line("#A6CDE8", "$Z$, dynamic programming", 7.0), line(BRICK, "difference", 1.6)],
        2, 3.8, 1.12)
    return fig


def draw_surface():
    x, t, V, phi, _, _ = data()
    k, m = np.linspace(0, len(t) - 1, 41).astype(int), np.where(np.abs(x) <= 1.6)[0][::16]
    T, X, S = *np.meshgrid(t[k], x[m], indexing="ij"), V[np.ix_(k, m)]
    fig = plt.figure(figsize=(7.0, 5.6))
    ax = fig.add_axes([-0.03, 0.05, 0.93, 1.0], projection="3d", computed_zorder=False)
    ax.plot_surface(T, X, S, cmap=PARULA, vmin=0, vmax=6.6, rstride=1, cstride=1, edgecolor="black", linewidth=0.35, antialiased=True, zorder=1)
    h = np.array([np.interp(phi[j], x, V[j]) for j in range(len(t))])
    ax.plot(t, phi, h + 0.04, color=BRICK, lw=3.4, zorder=5)
    space(ax, (1, 1.15, 0.8), 0.95, (27, 52), ([0, 0.25, 0.5, 0.75, 1], [-1.5, -1, -0.5, 0, 0.5, 1, 1.5], [0, 2, 4, 6]),
          ("time $t$", r"position $\Phi$", "cost $V$"), (8, 12, 4))
    color_bar(fig, (6.2, 1.5, 0.19, 2.9), PARULA, 0, 6.6, "$V$")
    key(fig, [line(BRICK, "optimal path from $\\Phi=-1$", 3.4), line("black", "surface $V(t,\\Phi)$", 0.35, marker="s", ms=9, mfc=PARULA(0.35), mec="black", mew=0.35)], 2, 3.1, 0.5)
    return fig


def save_without_margins(fig, name, margin=36):
    """Save the figure and cut the white border that a picture in space leaves around it."""
    fig.savefig(name)
    picture = Image.open(name).convert("RGB")
    x0, y0, x1, y1 = ImageChops.invert(picture).getbbox()
    picture.crop((max(x0 - margin, 0), max(y0 - margin, 0), min(x1 + margin, picture.width), min(y1 + margin, picture.height))).save(name)


if __name__ == "__main__":
    draw().savefig("figure.png")
    save_without_margins(draw_surface(), "surface.png")
