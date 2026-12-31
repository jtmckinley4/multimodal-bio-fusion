"""MGELU diagnostics for fitted models. See README.md for full examples.

    python visualize_mgelu.py --demo --out demo
    python visualize_mgelu.py --input heldout.pt --out results

With a fitted PyTorch model:
    model.eval()
    study = GateStudy({0: "5' UTR", 1: "CDS", 2: "3' UTR"})
    with torch.no_grad():
        for b in loader:
            with study.capture(model.fusion.gates, "Stability",
                               b["region_id"], b["valid"]):
                model.fusion(b["streams"], b["valid"])
    study.save("results")

Capture accepts the supplied FeatureGate, MGELU and ContextMGELU modules.
For other implementations, use study.add(...) with the ACTUAL preactivation
scores, mixture probabilities and effective parameters from each forward pass.
No fitting or checkpoint mutation is performed.
"""
import argparse
import csv
import math
import re
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def curves(x, pi, mu, sigma, *, bounded=False, pdf=False, centered=False):
    """Evaluate F', g, and g' for a common x grid, freezing context per token.

    x is [points], the remaining inputs [tokens,K]. Each return is [tokens,points].
    F = sum pi_k Phi(t_k), t_k = (x-mu_k)/sigma_k, g = F (bounded), F' (pdf), or x F (default).
    For centered=True, g = 2F-1. g' is a partial derivative. It excludes changes to the contextual router.
    """
    x = np.asarray(x, dtype=np.float64)[None, :, None]
    pi, mu, sigma = [np.asarray(a, dtype=np.float64)[:, None, :]
                     for a in (pi, mu, sigma)]
    t = (x - mu) / sigma
    if sum((bounded, pdf, centered)) > 1:
        raise ValueError("Choose one gate transformation")
    components = pi * np.exp(-0.5*t*t) / (math.sqrt(2*math.pi)*sigma)
    density = components.sum(-1)
    if pdf:
        derivative = (-components * t / sigma).sum(-1)
        return density, density, derivative
    F = (pi * ndtr(t)).sum(-1)
    if centered:
        return density, 2 * F - 1, 2 * density
    if bounded:
        return density, F, density
    return density, x[..., 0]*F, F + x[..., 0]*density


def _array(t):
    return t.detach().to(device="cpu", dtype=torch.float64).numpy()


def _grid_parameter(t, scores):
    # Support global K-vectors and token-dependent [B,L,K] parameters.
    t = torch.as_tensor(t, device=scores.device).detach()
    if t.ndim not in (1, 3):
        raise ValueError("Expected [K] or [B,L,K] mixture parameters")
    return t.expand(*scores.shape[:2], -1)


def _mask(t, scores):
    if t is None:
        return torch.ones(scores.shape[:2], device=scores.device, dtype=torch.bool)
    t = torch.as_tensor(t, device=scores.device)
    if t.shape != scores.shape[:2] or t.dtype != torch.bool:
        raise ValueError("Valid mask must be bool [B,L], True for observed positions")
    return t


class GateStudy:
    """Bounded per-group sample. Each valid token has equal sampling probability.

    Store up to max_tokens token contexts per dataset/modality/region. Within
    each retained token use up to max_features scores. Pass channel=j to isolate
    a particular feature instead of combining across features. Summary counts
    cover all valid tokens. Curves and quantiles use retained samples.
    """
    def __init__(self, regions=None, *, max_tokens=1500, max_features=64,
                 channel=None, seed=2026):
        self.regions = dict(regions or {0: "All"})
        if len(set(self.regions.values())) != len(self.regions):
            raise ValueError("Region names must be unique")
        if min(max_tokens, max_features) < 1 or (channel is not None and channel < 0):
            raise ValueError("Positive sample sizes and a nonnegative channel are required")
        self.limit, self.width, self.channel = max_tokens, max_features, channel
        self.rng = np.random.default_rng(seed)
        self.groups = {}

    @torch.no_grad()
    def add(self, dataset, modality, scores, pi, mu, sigma, region_id=None, valid=None, *, bounded=False, pdf=False, centered=False):
        """Record a single gate. Scores [B,L,D], probabilities and effective
        means/positive standard deviations [K] or [B,L,K], region_id [B,L].
        Inputs must already be aligned. Use the valid mask for this modality.
        """
        if sum((bounded, pdf, centered)) > 1:
            raise ValueError("Choose one gate transformation")
        if self.groups:
            prev = next(iter(self.groups.values()))
            if (prev["bounded"], prev["pdf"], prev["centered"]) != (bounded, pdf, centered):
                raise ValueError("Use a separate GateStudy for each gate transformation")
        s = torch.as_tensor(scores).detach()
        if s.ndim != 3 or not s.is_floating_point() or s.size(-1) < 1:
            raise ValueError("scores must be floating point [B,L,D]")
        b, length, d = s.shape
        ok = _mask(valid, s)
        if region_id is None:
            if len(self.regions) != 1:
                raise ValueError("Set region_id or use GateStudy() for one overall group")
            ids = torch.full_like(ok, next(iter(self.regions)), dtype=torch.long)
        else:
            ids = torch.as_tensor(region_id, device=s.device)
            if ids.shape != ok.shape or ids.is_floating_point() or ids.dtype == torch.bool:
                raise ValueError("region_id must contain integers of shape [B,L]")
        if self.channel is not None and self.channel >= d:
            raise ValueError(f"Channel {self.channel} exceeds width {d}")
        pars = [_grid_parameter(v, s) for v in (pi, mu, sigma)]
        if len({a.shape for a in pars}) != 1 or pars[0].size(-1) < 1:
            raise ValueError("pi, mu and sigma must have the same nonzero K")
        unknown = sorted(set(ids[ok].unique().tolist()) - set(self.regions))
        if unknown:
            raise ValueError(f"Unknown region IDs at valid positions: {unknown}")
        for code, region in self.regions.items():
            row, col = torch.where(ok & (ids == code))
            n = len(row)
            if not n:
                continue
            key = (str(dataset), str(modality), str(region))
            old = self.groups.get(key)
            if old and (old["d"] != d or old["pi"].shape[1] != pars[0].shape[-1]):
                raise ValueError(f"Inconsistent width or component count in {key}")
            # Random priorities give a uniform reservoir, even for uneven batches.
            priorities = self.rng.random(n)
            chosen = np.argsort(priorities)[:self.limit]
            ix = torch.as_tensor(chosen, device=s.device)
            row, col = row[ix], col[ix]
            if self.channel is not None:
                sample = s[row, col, self.channel][:, None]
            elif self.width >= d:
                sample = s[row, col]
            else:
                # Draw channel indices independently for each token, with replacement.
                j = torch.as_tensor(self.rng.integers(0, d, (len(row), self.width)),
                                    device=s.device)
                sample = s[row[:, None], col[:, None], j]
            p, m, sd = [_array(a[row, col]) for a in pars]
            sample = _array(sample)
            if not all(np.isfinite(a).all() for a in (sample,p,m,sd)):
                raise ValueError(f"Non-finite sample in {key}. Check padding and model outputs.")
            if (sd <= 0).any() or (p < 0).any() or not np.allclose(p.sum(1),1,atol=.005):
                raise ValueError("Use positive standard deviations and normalized probabilities")
            data = dict(priority=priorities[chosen], scores=sample,
                        pi=p/p.sum(1, keepdims=True), mu=m, sigma=sd)
            if old:
                data = {k: np.concatenate((old[k], a)) for k,a in data.items()}
            keep = np.argsort(data["priority"])[:self.limit]
            data = {k: a[keep] for k,a in data.items()}
            data.update(total=n+(old["total"] if old else 0), d=d, bounded=bounded, pdf=pdf, centered=centered)
            self.groups[key] = data

    @contextmanager
    def capture(self, gates, dataset, region_id=None, valid=None):
        """Wrap ONE model call. Pass {modality: FeatureGate or activation}.
        Valid can be a common mask or a dict of per-modality masks.
        Hooking the router captures the exact logits used in the forward pass.
        """
        handles, pending, calls, outer_masks = [], {}, {}, {}
        try:
            if not gates:
                raise ValueError("Specify the gate modules to observe")
            seen = set()
            for name, gate in gates.items():
                act = getattr(gate, "activation", gate)
                if act.training:
                    raise ValueError("Call model.eval() before capture")
                if id(act) in seen:
                    raise ValueError("Shared activations require explicit study.add calls")
                seen.add(id(act))
                if not (hasattr(act, "mu") and hasattr(act, "log_sigma")):
                    raise TypeError("Expected MGELU or ContextMGELU. Use add() for custom gates.")
                calls[name] = 0
                # The original FeatureGate applies padding itself for global
                # MGELU, so the child activation alone may never see this mask.
                if gate is not act:
                    def remember_valid(module, args, kwargs, name=name):
                        outer_masks[name] = kwargs.get("mask")
                    handles.append(gate.register_forward_pre_hook(remember_valid, with_kwargs=True))
                if hasattr(act, "router"):
                    def remember(module, args, out, name=name):
                        pending[name] = out.detach().transpose(1, 2)
                    handles.append(act.router.register_forward_hook(remember))

                def collect(module, args, kwargs, out, name=name):
                    s = args[0] if args else kwargs["x"]
                    dtype = torch.float64 if s.dtype == torch.float64 else torch.float32
                    mu, ls = module.mu.to(dtype), module.log_sigma.to(dtype)
                    if hasattr(module, "router"):
                        params = pending.pop(name).to(dtype)
                        if module.mode == "full":
                            logits, dm, ds = params.chunk(3, dim=-1)
                            mu, ls = mu + dm, ls + ds
                        elif module.mode == "weights":
                            logits = params
                        else:
                            raise ValueError("Unsupported router mode")
                    else:
                        logits = module.logits.to(dtype)
                    mask = valid[name] if isinstance(valid, dict) else valid
                    ok = _mask(mask, s) & _mask(kwargs.get("mask"), s)
                    ok = ok & _mask(outer_masks.get(name), s)
                    self.add(dataset, name, s, logits.softmax(-1), mu,
                             ls.clamp(-7,7).exp(), region_id, ok,
                             bounded=getattr(module,"bounded",False), pdf=getattr(module,"pdf",False),
                             centered=getattr(module,"centered",False))
                    calls[name] += 1
                handles.append(act.register_forward_hook(collect, with_kwargs=True))
            with torch.no_grad():
                yield
            if any(v != 1 for v in calls.values()):
                raise RuntimeError(f"Expected one call per gate, received {calls}. "
                                   "Use a fresh study and separate calls with add().")
        finally:
            for h in handles:
                h.remove()

    def save(self, directory, *, by="region", xlim=None, synthetic=False, points=401):
        """One figure per dataset and region (rows = modalities), or per
        dataset and modality (by='modality', rows = regions). All share x limits.
        The grid defaults to at least [-3,3] and covers the central 99.6%
        of sampled scores of every group. See summary.csv for omitted tails.
        """
        if not self.groups:
            raise ValueError("No valid scores were recorded")
        if by not in ("modality","region") or points < 51:
            raise ValueError("Choose region or modality, and at least 51 grid points")
        out = Path(directory)
        out.mkdir(exist_ok=True, parents=True)
        if xlim is None:
            q = np.array([np.quantile(g["scores"], [.002, .998]) for g in self.groups.values()])
            xlim = min(-3., math.floor(q[:,0].min())), max(3., math.ceil(q[:,1].max()))
        if not np.isfinite(xlim).all() or xlim[0] >= xlim[1]:
            raise ValueError("xlim must be an increasing finite pair")
        x = np.linspace(*xlim, points)
        summary, params, grid, panels = [], [], [], {}
        for (dataset, mod, reg), a in self.groups.items():
            s, p, m, sd = (a[k] for k in ("scores","pi","mu","sigma"))
            bounded, pdf, centered = a["bounded"], a["pdf"], a["centered"]
            base = dict(dataset=dataset, modality=mod, region=reg, bounded=bounded, pdf=pdf, centered=centered)
            pct = np.percentile(s, [5,50,95])
            summary.append(dict(**base, tokens=a["total"], sampled_tokens=len(s),
                                width=a["d"], channel="pooled" if self.channel is None else self.channel,
                                sampled_scores=s.size, mean=s.mean(), std=s.std(),
                                p05=pct[0], median=pct[1], p95=pct[2],
                                outside_plot_fraction=((s<x[0]) | (s>x[-1])).mean()))
            for k in range(p.shape[1]):
                params.append(dict(**base, component=k+1, pi_mean=p[:,k].mean(),
                                   pi_sd=p[:,k].std(), mu_mean=m[:,k].mean(),
                                   mu_sd=m[:,k].std(), sigma_mean=sd[:,k].mean(),
                                   sigma_sd=sd[:,k].std()))
            # Evaluate each token's full curve BEFORE averaging (important in full mode).
            chunks = [curves(x,p[i:i+64],m[i:i+64],sd[i:i+64],bounded=bounded,pdf=pdf,centered=centered) for i in range(0,len(p),64)]
            bands = []
            for y in zip(*chunks):
                y = np.concatenate(y)
                lo, hi = np.percentile(y,[10,90],axis=0)
                bands.append((y.mean(0),lo,hi))
            for i, score in enumerate(x):
                row = dict(**base, x=score)
                for label, band in zip(("F_prime","g","g_prime"),bands):
                    for stat, values in zip(("mean","p10","p90"),band):
                        row[label+"_"+stat] = values[i]
                grid.append(row)
            panel, name = (reg,mod) if by=="region" else (mod,reg)
            # Avoid duplicating F' for CDF and PDF gates.
            obs = None
            if bounded or pdf or centered:
                z = (s[:,:,None]-m[:,None,:])/sd[:,None,:]
                response = np.exp(-0.5*z*z)/(math.sqrt(2*math.pi)*sd[:,None,:]) if pdf else ndtr(z)
                obs = (p[:,None,:]*response).sum(-1)
                if centered:
                    obs = 2 * obs - 1
            panels.setdefault((dataset,panel),[]).append((name,s,bands,obs))
        for file, rows in (("summary.csv",summary), ("components.csv",params),
                           ("curves.csv",grid)):
            with (out/file).open("w",newline="",encoding="utf-8") as f:
                writer = csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        for i, ((dataset, panel), rows) in enumerate(panels.items(),1):
            slug = re.sub(r"[^a-zA-Z0-9_-]+","_",dataset+"_"+panel).strip("_")
            _plot(out/f"{i:02d}_{slug[:80]}.png",dataset,panel,rows,x,synthetic,self.channel,pdf=pdf,centered=centered)
        return out


def _plot(path, dataset, panel, rows, x, synthetic, channel, *, pdf=False, centered=False):
    ink, muted, gray = "#152D45", "#486079", "#798697"
    palette = ["#007C77","#804AB5","#C25527","#3057AF"]
    height = 2.14*len(rows)+2.68
    fig = Figure(figsize=(15.7,height),facecolor="white")
    ax = fig.subplots(len(rows),4,sharex="col",sharey="col",squeeze=False)
    fig.subplots_adjust(left=.105,right=.98, bottom=1.05/height,top=1-1.68/height,
                        wspace=.24,hspace=.35)
    observed = rows[0][-1] is not None
    bounded = observed and not pdf and not centered
    limits = (0, max(1e-8, 1.05 * max(r[-1].max() for r in rows))) if pdf else (0, 1)
    if centered:
        limits = (-1, 1)
    ref = [v[0] for v in curves(x, [[1]], [[0]], [[1]], bounded=bounded, pdf=pdf, centered=centered)]
    label = "SYNTHETIC EXAMPLE    /    FIXED PARAMETERS" if synthetic else "MODEL DIAGNOSTICS    /    MGELU"
    if pdf:
        label = label.split("/")[0].strip() + "    /    GAUSSIAN MIXTURE PDF"
    elif centered:
        label = label.split("/")[0].strip() + "    /    CENTERED GAUSSIAN MIXTURE CDF"
    elif bounded:
        label = label.split("/")[0].strip() + "    /    BOUNDED GAUSSIAN MIXTURE"
    fig.text(.03,1-.28/height,label,fontsize=10,color="#007C77",weight="bold")
    title = f"{dataset}   /   {panel}"
    fig.text(.03,1-.72/height,title,fontsize=19 if len(title)<45 else 14,weight="bold",color=ink)
    desc = "Sampled feature scores" if channel is None else f"Feature channel {channel}"
    subtitle = "One mixture per modality, shared across positions." if pdf or centered else "Each curve holds token context fixed while the score varies."
    fig.text(.03,1-1.04/height,desc+"   ·   "+subtitle,
             fontsize=11,color=muted)
    legend = [Line2D([0],[0],color=ink,lw=2.3,label="Mixture PDF" if pdf else "Centered mixture" if centered else "Context mean"),
              Patch(facecolor="#DCE6ED",label="10th–90th percentile"),
              Line2D([0],[0],color=gray,lw=1.6,ls="--",label="Centered normal CDF" if centered else "Normal PDF" if pdf else "Normal CDF" if bounded else "Standard GELU")]
    if pdf or centered:
        legend.pop(1)  # The global PDF curve is shared across tokens.
    fig.legend(handles=legend,loc="upper right",bbox_to_anchor=(.985,1-.29/height),
               ncol=3,frameon=False,fontsize=10,labelcolor=muted,columnspacing=1.3)
    titles=["Preactivation density","CDF slope   F′(s)","Activation   g(s)","Activation slope   g′(s)"]
    if observed:
        titles[1] = "Observed gate density"
    for j,t in enumerate(titles):
        ax[0,j].set_title(t,loc="left",pad=13,color=ink,fontsize=12,weight="bold")
    for i,(name, scores,bands,obs) in enumerate(rows):
        color=palette[i%len(palette)]
        ax[i,0].text(-.17,.54,name,ha="right",va="center",color=color,
                     weight="bold",fontsize=12,transform=ax[i,0].transAxes)
        ax[i,0].text(-.17,.36,f"{len(scores):,} tokens",ha="right",color=muted,
                     fontsize=8.5,transform=ax[i,0].transAxes)
        edges=np.linspace(x[0],x[-1],72)
        counts,_=np.histogram(scores,bins=edges)
        density=counts/(scores.size*(edges[1]-edges[0]))
        ax[i,0].stairs(density,edges,fill=True,color=color,alpha=.68)
        for j,(avg,low,high) in enumerate(bands,1):
            a=ax[i,j]
            if observed and j==1:
                a.hist(obs.ravel(),bins=36,range=limits,density=True,color=color,alpha=.68)
                continue
            a.fill_between(x,low,high,color=color,alpha=.18,lw=0)
            a.plot(x,ref[j-1],ls="--",color=gray,lw=1.6)
            a.plot(x,avg,color=color,lw=2.3)
        for j,a in enumerate(ax[i]):
            a.set_xlim(limits if observed and j==1 else (x[0],x[-1]))
            a.spines[["top","right","left"]].set_visible(False)
            a.spines["bottom"].set_color("#BCCCD9")
            a.tick_params(labelsize=9,colors=muted,length=0,pad=5)
            a.set_axisbelow(True)
            a.grid(axis="y",color="#E4EBF1",lw=.8)
            a.axvline(0,color="#B3C3CF",lw=.85,zorder=0)
            if j>=2:
                a.axhline(0,color="#BBC9D2",lw=.8,zorder=0)
            if i==len(rows)-1:
                a.set_xlabel("Gate g" if observed and j==1 else "Score s",color=muted,fontsize=10,labelpad=5)
    ax[0,0].set_ylim(bottom=0)
    fig.text(.03,.18/height,"Centered gate g(s) = 2 F(s) − 1.   Its slope is 2 F′(s)." if centered else "PDF gate g(s) = F′(s).   Its slope is F″(s).   Density values can exceed 1." if pdf else "Bounded gate g(s) = F(s).   Its slope is F′(s).   Shading shows variation across sampled tokens." if bounded else "F′ describes where the CDF changes.   g(s) = s F(s).   g′(s) = F(s) + s F′(s).   Shading shows variation across sampled tokens.",
             fontsize=10,color=muted)
    fig.savefig(path,dpi=145,bbox_inches="tight",pad_inches=.24)
    fig.clear()


@torch.no_grad()
def save_spline(fusion, directory, *, dataset=""):
    """Export exact per-modality knot heights, slopes and effective multipliers."""
    if fusion.variant != "spline":
        raise ValueError("save_spline requires variant='spline'")
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(13, 4.3), facecolor="white")
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=.06, right=.98, bottom=.17, top=.73, wspace=.25)
    colors = ["#007C77", "#804AB5", "#C25527", "#3057AF"]
    rows = []
    for i, (name, gate) in enumerate(fusion.gates.items()):
        a = gate.activation
        x, y = _array(a.knots), _array(a.raw_heights.tanh())
        scale = fusion.scales[name].item()
        mult = 1 + scale*y
        slopes = np.diff(y) / np.diff(x)
        for j, (xx, yy) in enumerate(zip(x, y)):
            rows.append(dict(dataset=dataset, modality=name, knot=j, score=xx,
                             gate=yy, right_slope=slopes[j] if j < len(slopes) else 0.,
                             scale=scale, multiplier=mult[j]))
        color = colors[i % len(colors)]
        # Curves may coincide at initialization. Offset marker sizes only.
        for ax, values in [(axes[0], y), (axes[2], mult)]:
            ax.plot(x, values, color=color, marker='o', mfc='white',
                    ms=max(3, 8-2*i), lw=1.8, label=name)
        axes[1].step(x, np.r_[slopes, 0.], where="post", color=color, lw=1.8)
    for ax, label in zip(axes, ("Gate g(s)", "Slope between knots", "Multiplier 1 + λ g(s)")):
        ax.set_title(label, loc='left', weight='bold', color="#152D45")
        ax.set_xlabel("Score s")
        ax.grid(color="#E4EBF1")
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylim(-1.05, 1.05)
    fig.text(.06, .89, "Learnable spline    /    " + (dataset or "Fusion"),
             weight='bold', color="#152D45", fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.99,.96), ncol=3, frameon=False)
    fig.text(.06, .025, "The curves stay constant outside the end knots. Identical curves overlap.",
             color="#486079", fontsize=9)
    fig.savefig(out/"spline.png", dpi=150)
    with (out/"knots.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return out


def demo():
    """Two synthetic datasets. All peak locations and gate parameters are invented."""
    torch.manual_seed(12)
    study = GateStudy({0:"5′ UTR",1:"CDS",2:"3′ UTR"})
    b, length, d = 20,100,48
    pos = torch.arange(length).expand(b,-1)
    region = (pos>=15).long() + (pos>=80).long()
    valid = pos < torch.randint(90,101,(b,1))
    for ds, shift in [("Synthetic A",0.),("Synthetic B",.5)]:
        for n,mod in enumerate(["DNA","RNA","Protein"]):
            # On purpose, protein has no UTR features in this example.
            ok = valid & (region==1) if mod=="Protein" else valid
            u = torch.randn(b,length,1)
            s = .51*torch.randn(b,length,d) + .19*u + shift + (region[...,None]-1)*.3
            if mod=="DNA":
                s += .86*torch.sign(u)
            if mod=="Protein":
                s += .6
            bias = torch.tensor([[.9,.0,-.1],[-.8,1.5,-.3],[.1,-.2,1.1]])[n]
            logits = torch.cat((u, .3*torch.randn_like(u),-u),-1) + bias
            p = (logits + (region[...,None]-1)*torch.tensor([.9,0.,-.9])).softmax(-1)
            m = torch.tensor([-1.25, .05, 1.32]) + (n-1)*.12
            sd = torch.tensor([.37,.52,.42])
            study.add(ds,mod,s,p,m,sd,region,ok)
    return study


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo",action="store_true")
    source.add_argument("--input",nargs="+",help="One or more compatible .pt files")
    parser.add_argument("--by",choices=["region","modality"],default="region")
    parser.add_argument("--out",default="mg_diagnostics")
    parser.add_argument("--xlim",type=float,nargs=2)
    parser.add_argument("--points",type=int,default=401)
    parser.add_argument("--channel",type=int,help="Select one feature in all input batches")
    args = parser.parse_args()
    if args.demo:
        if args.channel is not None:
            parser.error("--channel requires --input")
        study = demo()
    else:
        study = None
        for filename in args.input:
            data = torch.load(filename,map_location="cpu",weights_only=True)
            if study is None:
                study = GateStudy(data["regions"],channel=args.channel)
            if study.regions != data["regions"]:
                raise ValueError("Use one region ID mapping across input files")
            for record in data["records"]:
                study.add(**record)
    print(study.save(args.out,by=args.by,xlim=args.xlim,synthetic=args.demo,points=args.points))
