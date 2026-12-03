#!/usr/bin/env python3
"""Plot the six one-parameter profiles of the roman_real w0waCDM example.

For each parameter p in (w, w0pwa, As_1e9, ns, omegam, H0) the profile
script EXAMPLE_EMUL_PROFILE2.py saves chains/EXAMPLE_EMUL_PROFILE2.<p>.txt:
column 0 holds the fixed values of p, and column 1 the chi2 =
-2 ln(posterior) (priors included) minimized over the other parameters.
Each panel shows Delta chi2 = chi2 - min(chi2) and a fitted parabola.
Where the parabola crosses Delta chi2 = 1, 4 and 9 it marks the 1, 2 and 3
sigma intervals (the Gaussian rule for one parameter), drawn as dashed
lines and printed in the panel.

Reads and writes in projects/roman_real/chains/ (ROOTDIR must be set); the
figure name has no extension, so savefig uses the rcParams format and
writes example_plot_profile2.pdf.
"""

import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import math
# Figure style: matplotlib's global settings (rcParams) for fonts, ticks,
# grid and the saved-figure format (PDF, tight bounding box).
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'
matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
matplotlib.rcParams['xtick.bottom'] = True
matplotlib.rcParams['xtick.top'] = False
matplotlib.rcParams['ytick.right'] = False
matplotlib.rcParams['axes.edgecolor'] = 'black'
matplotlib.rcParams['axes.linewidth'] = '1.0'
matplotlib.rcParams['axes.labelsize'] = 'medium'
matplotlib.rcParams['axes.grid'] = True
matplotlib.rcParams['grid.linewidth'] = '0.0'
matplotlib.rcParams['grid.alpha'] = '0.18'
matplotlib.rcParams['grid.color'] = 'lightgray'
matplotlib.rcParams['legend.labelspacing'] = 0.77
matplotlib.rcParams['savefig.bbox'] = 'tight'
matplotlib.rcParams['savefig.format'] = 'pdf'
# ------------------------------------------------------------------------------
fig = plt.figure(figsize=(15.1, 12.1))
# ------------------------------------------------------------------------------
# Six panels: a master grid of two rows, each split into three columns; ax
# is the list of the six axes, top row first.
master = gridspec.GridSpec(
    2,
    1,
    height_ratios=[1,1.1],
    hspace=0.225,
) # Master grid
top = gridspec.GridSpecFromSubplotSpec(
    1,
    3,
    subplot_spec=master[0],
    wspace=0.275,
)
ax = [fig.add_subplot(top[0,i]) for i in range(3)]
bottom = gridspec.GridSpecFromSubplotSpec(
    1,
    3,
    subplot_spec=master[1],
    wspace=0.35,
)
ax += [fig.add_subplot(bottom[0,i]) for i in range(3)]
# ------------------------------------------------------------------------------
root = os.environ['ROOTDIR'] + "/projects/roman_real/chains/EXAMPLE_EMUL_PROFILE2."
params = [
    'w',
    'w0pwa',
    'As_1e9',
    'ns',
    'omegam',
    'H0',
]
latex  = [
    "w",
    "$w_0+w_a$",
    "$10^{9} A_\\mathrm{s}$",
    "$n_\\mathrm{s}$",
    "$\\Omega_\\mathrm{c}$",
    "$H_0$",
]
# ------------------------------------------------------------------------------
for i in range(6):
    data = np.loadtxt(root + params[i] + '.txt', comments="#",)
    x  = data[:, 0]
    y  = data[:, 1]-np.min(data[:,1])

    ax[i].plot(
        x,
        y,
        marker='D',
        c='black',
        linestyle='None',
        markersize=4,
        alpha=1.0,
        lw=1.0,
        label=params[i],
    )
    
    # Fit Delta chi2(x) with a parabola a x^2 + b x + c (np.polyfit with
    # deg=2 returns [a, b, c]) and draw it on 300 points.
    coeffs = np.polyfit(
        x,
        y,
        deg=2,
    )
    xfit = np.linspace(
        np.min(x),
        np.max(x),
        300,
    )
    yfit = np.polyval(coeffs, xfit)
    ax[i].plot(
        xfit,
        yfit,
        color='blue',
        lw=1.5,
        alpha=0.7,
        label='Parabola fit',
    )
# ------------------------------------------------------------------------------
    ax[i].grid(True)
    ax[i].grid(
        True,
        which='minor',
        color='black',
        linestyle='--',
        linewidth=0.25,
        alpha=0.1,
    )
    ax[i].minorticks_on()
    ax[i].tick_params(
        axis='both',
        which='major',
        labelsize=15,
    )
    ax[i].tick_params(
        axis='both',
        which='minor',
        labelsize=15,
    )
    ax[i].set_xlabel(latex[i],fontsize = 19)
    if 0 == i or 4 == i:
        ax[i].set_ylabel('$\\Delta \\chi^2$',fontsize = 19)
    ax[i].set_ylim(np.min(y),np.max(y))
    ax[i].set_xlim(data[0,0]-0.075*(data[-1,0]-data[0,0]),
                   x[-1]+0.075*(x[-1]-x[0]))
# ------------------------------------------------------------------------------    
    # The parabola crosses Delta chi2 = y0 (1, 4, 9 for 1, 2, 3 sigma) at the
    # roots of a x^2 + b x + (c - y0). The comprehension keeps the real parts
    # of the real roots; a pair of crossings is stored in sigma_lines and
    # drawn as dashed vertical lines.
    sigma_lines = {}
    for y0 in [
        1,
        4,
        9,
    ]:
        (
            a,
            b,
            c,
        ) = coeffs
        roots = np.roots([
            a,
            b,
            c - y0,
        ])
        real_roots = [np.real(r) for r in roots if np.isreal(r)]
        if 2 == len(real_roots):
            sigma_lines[y0] = sorted(real_roots)
            for r in real_roots:
                ax[i].axvline(
                    x=r,
                    linestyle='--',
                    color='grey',
                    alpha=0.5,
                    lw=1.0,
                )
    # Annotation: one line per interval with prec decimals, one digit past
    # the leading digit of the profiled range; f"{lo:.{prec}f}" prints lo
    # with prec decimals.
    lmap = {
        1: "1σ",
        4: "2σ",
        9: "3σ",
    }
    tlines = []
    prec = max(0, int(-math.floor(math.log10(x[-1] - x[0]))) + 1)
    for y0 in [
        1,
        4,
        9,
    ]:
        if y0 in sigma_lines:
            lo, hi = sigma_lines[y0]
            tlines.append(f"{lmap[y0]}: [{lo:.{prec}f}, {hi:.{prec}f}]")    
    ax[i].text(
        0.5,
        0.90,
        "\n".join(tlines),
        transform=ax[i].transAxes,
        fontsize=11,
        va='top',
        ha='center',
        bbox=dict(
            boxstyle="round",
            facecolor='white',
            alpha=0.8,
            edgecolor='black',
        ),
    )
# ------------------------------------------------------------------------------
plt.subplots_adjust(bottom=0.25, left = 0.2)
plt.savefig(os.environ['ROOTDIR'] + "/projects/roman_real/chains/example_plot_profile2")