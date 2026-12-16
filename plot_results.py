"""Replot profiles, time curves and Table I from portable sources using NumPy and Matplotlib."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import save_json,save_csv

STATE_LABEL=r"$\|w(t,\cdot)\|_{L^2}$"
MAIN_ORDER=["fixed_gains","ref10_numerical","ne_numerical","no_best"]
MAIN_STYLE={"fixed_gains":dict(color=".5",ls=":"),
            "ref10_numerical":dict(color="#169c36",ls="-."),
            "ne_numerical":dict(color="#147ec2",ls="-"),
            "no_best":dict(color="#e32938",ls="--")}


def save_figure(fig,out,name,formats,extra_artists=None):
    fig.tight_layout()
    for ext in formats:
        fig.savefig(out/f"{name}.{ext}",dpi=220,bbox_inches="tight",bbox_extra_artists=extra_artists)
    plt.close(fig)


def export_curves(root,name,cases,curves):
    target=root/"plot_data"; target.mkdir(exist_ok=True)
    # Replotting styles must not overwrite a user's edited exported CSV.
    csv=target/f"{name}_curves.csv"
    if not csv.exists():
        rows=(dict(method=c["id"],label=c["label"],time_s=float(t),
                   state_L2_norm=float(w),control=float(u))
              for c in cases for t,w,u in zip(curves[c["id"]]["time"],
                 curves[c["id"]]["state_norm"],curves[c["id"]]["control"]))
        save_csv(csv,rows)
    save_json(target/f"{name}_sources.json",dict(
        state_definition="sqrt(integral_0^1 (u^2+v^2) dx), nodal trapezoidal quadrature",
        curves={c["id"]:dict(label=c["label"],source=f"../{c['path']}/curve.npz") for c in cases},
        note="CSV is an editable export; standard replot reads source curve.npz. No synthetic curves."))


def table1(root,manifest,formats):
    by_id={c["id"]:c for c in manifest["cases"]}
    rows=[]
    for name in ["ref10_numerical","ne_numerical","no_best"]:
        if name not in manifest["table_methods"]:
            continue
        c=by_id[name]
        result=json.loads((root/c["path"]/"result.json").read_text())
        s=result["summary"]
        rows.append(dict(method=c["label"],internal_method=name,
            Events=s["events_excluding_initialization"],IET_min_s=s["iet_min_s"],
            IET_mean_s=s["iet_mean_s"],ACT_ms=s["kernel_ACT_ms"],status=s["status"],
            events_including_initialization=s["events_including_initialization"],
            IET_count=s["iet_count"],ACT_calls=s["kernel_ACT_calls"]))
    if any(r["internal_method"]=="fixed_gains" for r in rows):
        raise AssertionError("Fixed gains must not appear in Table I")
    save_csv(root/"Table1.csv",rows)
    note=("Events exclude t=0 initialization. IETs include 0 to first request; "
          "terminal horizon remainder excluded. ACT: online usable-kernel computation only, "
          "excluding initialization, Gain setup and PDE/monitor work. NO uses the selected device.")
    save_json(root/"Table1.json",dict(rows=rows,units=dict(IET="s",ACT="ms"),convention=note))
    def fmt(v):
        return "--" if v is None else f"{v:.4g}"
    cells=[[r["method"],str(r["Events"]),fmt(r["IET_min_s"]),fmt(r["IET_mean_s"]),fmt(r["ACT_ms"])] for r in rows]
    latex=[r"\begin{tabular}{lrrrr}",r"\hline",
           r"Method & Events & Min. IET (s) & Mean IET (s) & ACT (ms)\\",r"\hline"]
    latex += [" & ".join(c)+r"\\" for c in cells]
    latex += [r"\hline",r"\end{tabular}","% "+note]
    (root/"Table1.tex").write_text("\n".join(latex)+"\n")
    fig,ax=plt.subplots(figsize=(10,2.6))
    ax.axis("off")
    table=ax.table(cellText=cells,colLabels=["Method","Events","Min. IET (s)","Mean IET (s)","ACT (ms)"],
                   colWidths=[.40,.12,.16,.16,.16],loc="center",cellLoc="center")
    table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,1.7)
    ax.set_title("Table I: event-triggered gain schedulers",fontsize=11)
    fig.text(.04,.025,"Events exclude initialization; IETs start at t = 0. ACT excludes Gain setup and initialization.",
             fontsize=8)
    save_figure(fig,root,"Table1",formats)


def plot_best_profiles(root, source, formats):
    with np.load(root/source) as f:
        p = {key: f[key] for key in f.files}
    x, t = p["x"], p["time"]
    # Two faces at each gain update preserve the discontinuities in the held coefficients.
    held_time = np.r_[np.repeat(p["applied_time"], 2)[1:], t[-1]]

    def surface(ax, time, values, label, bounds=None, time_faces=241):
        tt, xx = np.meshgrid(time, x, indexing="ij")
        style = {} if bounds is None else dict(vmin=bounds[0], vmax=bounds[1])
        ax.plot_surface(tt, xx, values, cmap="viridis", linewidth=0, antialiased=False,
                        rcount=min(len(time), time_faces), ccount=min(len(x), 61), **style)
        if bounds is not None:
            ax.set_zlim(*bounds)
        ax.set(xlabel="$t$ (s)", ylabel="$x$", zlabel=label)
        ax.view_init(elev=25, azim=-125)
        ax.set_box_aspect((1.3, 1, .9))

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.8), subplot_kw=dict(projection="3d"))
    for col, (sign, name) in enumerate([("+", "plus"), ("-", "minus")]):
        actual = p[f"sigma_{name}"]
        held = np.repeat(p[f"sampled_{name}"], 2, axis=0)
        bounds = (min(actual.min(), held.min()), max(actual.max(), held.max()))
        if bounds[0] == bounds[1]:
            bounds = (bounds[0]-.1, bounds[1]+.1)
        surface(axes[0, col], t, actual, rf"$\sigma^{{{sign}}}(t,x)$", bounds)
        surface(axes[1, col], held_time, held, rf"$\sigma^{{{sign}}}(t_j,x)$", bounds,
                time_faces=len(held_time))
    save_figure(fig,root,"profiles_couplings_best",formats,[ax.zaxis.label for ax in axes.flat])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), subplot_kw=dict(projection="3d"))
    for ax, name in zip(axes, ("u", "v")):
        surface(ax, t, p[name], rf"${name}(t,x)$")
    save_figure(fig,root,"profiles_states_best",formats,[ax.zaxis.label for ax in axes])


def plot_one(root,args):
    manifest=json.loads((root/"plot_manifest.json").read_text())
    cases=manifest["cases"]
    curves={}
    for c in cases:
        with np.load(root/c["path"]/"curve.npz") as f:
            curves[c["id"]]={k:f[k].copy() for k in ["time","state_norm","control"]}
    kind=manifest["kind"]
    fig,axes=plt.subplots(1,2,figsize=(10.4,3.7))
    if kind=="main":
        by_id={c["id"]:c for c in cases}
        cases=[by_id[k] for k in MAIN_ORDER if k in by_id]
        name="Fig3_state_norm_control"
        for c in cases:
            d=curves[c["id"]]
            for ax,field in zip(axes,["state_norm","control"]):
                ax.plot(d["time"],d[field],label=c["label"],lw=1.3,**MAIN_STYLE[c["id"]])
        table1(root,manifest,args.formats)
        if "best_profiles" in manifest:
            plot_best_profiles(root,manifest["best_profiles"],args.formats)
    elif kind=="delay":
        name="Fig4_computation_delay"
        colors=["#7e238f","#16828e","#91c900","#bb6e10"]
        solver_index=0
        for c in cases:
            d=curves[c["id"]]
            is_no=c["role"]=="no_delay"
            label=(rf"NO kernels, $T_c^{{\mathrm{{NO}}}}={c['delay_seconds']*1000:.4g}$ ms" if is_no
                   else rf"exact kernels, $T_c={c['delay_seconds']:.4g}$ s")
            style=dict(color="#e32938" if is_no else colors[solver_index%len(colors)],
                       ls="--" if is_no else "-",lw=1.3)
            if not is_no:
                solver_index+=1
            if c["role"] in {"solver_ACT","no_delay"}:
                axes[0].plot(d["time"],d["state_norm"],label=label,**style)
            axes[1].plot(d["time"],d["state_norm"],label=label,**style)
        axes[1].set_yscale("log")
    elif kind=="accuracy":
        name="Fig5_approximation_accuracy"
        colors=["#1717b7","#8d22c5","#d43c67","#f49417"]
        ordered=sorted(cases,key=lambda c:(c.get("role")=="reference",c.get("epoch",0)))
        i=0
        for c in ordered:
            d=curves[c["id"]]
            if c.get("role")=="reference":
                style=dict(color="black",ls="--",lw=1.3)
            else:
                style=dict(color=colors[i%len(colors)],ls="-",lw=1.2);i+=1
            for ax,field in zip(axes,["state_norm","control"]):
                ax.plot(d["time"],d[field],label=c["label"],**style)
        axes[0].set_yscale("log")
        if args.control_scale!="linear":
            axes[1].set_yscale("symlog",linthresh=2)
    else:
        raise ValueError("Unknown plot kind: "+kind)
    for i,ax in enumerate(axes):
        ax.set_xlabel(r"$t$ (s)")
        ax.set_ylabel(STATE_LABEL if kind=="delay" or i==0 else r"$U(t)$")
        ax.grid(True,which="major",alpha=.3)
        ax.legend(fontsize=8)
    incomplete=[]
    for c in cases:
        result=json.loads((root/c["path"]/"result.json").read_text())
        if result["summary"]["status"]!="complete":
            incomplete.append(c["label"]+f" stopped at {result['summary']['observed_final_time']:.4g} s")
    if incomplete:
        fig.suptitle("; ".join(incomplete),fontsize=8,color="darkred")
    export_curves(root,name,cases,curves)
    save_figure(fig,root,name,args.formats)
    print("Replotted",root/name,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--formats",nargs="+",choices=["png","pdf","eps","svg"],default=["png","pdf","eps"])
    p.add_argument("--control-scale",choices=["linear","symlog"],default="symlog",
                   help="Fig.5 control axis; Fig.3 remains linear")
    args=p.parse_args()
    roots=[args.results] if (args.results/"plot_manifest.json").exists() else sorted(
        m.parent for m in args.results.glob("*/plot_manifest.json"))
    if not roots:
        p.error("No plot_manifest.json found")
    for root in roots:
        plot_one(root,args)


if __name__=="__main__":
    main()
