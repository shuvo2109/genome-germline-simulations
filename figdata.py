"""Write the numbers behind every plotted line, error bar and marker of a Matplotlib figure to one tidy CSV.

Usage (just before fig.savefig):
    from figdata import dump_figure_data
    dump_figure_data(fig, "figx")

Output:
    data/figx.csv (with columns  panel, series, x, y, yerr)
    yerr is empty where there are no error bars).
"""

import csv
import os
import numpy as np

def dump_figure_data(fig, stem, outdir="data"):
    os.makedirs(outdir, exist_ok=True)
    rows = []
    
    for a_idx, ax in enumerate(fig.axes, start=1):
        panel = (ax.get_title(loc="left") or ax.get_title() or f"axes{a_idx}").strip()
        skip, yerr_of, name_of = set(), {}, {}
        
        for cont in ax.containers:  # error-bar containers: data line, cap lines, bar segments
            line, caps, bars = cont.lines
            skip.update(id(c) for c in caps)
            name_of[id(line)] = cont.get_label()
            
            if bars and bars[0] is not None and hasattr(bars[0], "get_segments"):
                segs = bars[0].get_segments()
                
                if len(segs) == len(line.get_xdata()) and len(segs) > 0 and len(segs[0]) == 2 and segs[0][0][0] == segs[0][1][0]:
                    yerr_of[id(line)] = [(s[1][1] - s[0][1]) / 2 for s in segs]
                    
        for i, ln in enumerate(ax.lines):
            if id(ln) in skip:
                continue
            x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
            lab = name_of.get(id(ln), ln.get_label())
            name = lab if lab and not lab.startswith("_") else f"series{i + 1} ({ln.get_color()}, {ln.get_linestyle()})"
            err = yerr_of.get(id(ln))
            
            for j in range(len(x)):
                rows.append([panel, name, repr(float(x[j])), repr(float(y[j])), "" if err is None else repr(float(err[j]))])
    
    with open(os.path.join(outdir, stem + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["panel", "series", "x", "y", "yerr"])
        w.writerows(rows)
