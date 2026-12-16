"""Static, bounded function families; no training-time trajectory parameter."""
from __future__ import annotations
from collections import Counter
import json
from pathlib import Path
import numpy as np

SPEED_REPLACEMENTS = {"general": (), "lambda_only": ("lambda",), "mu_only": ("mu",),
                      "both_new": ("lambda", "mu")}
SPEED_MODES = tuple(SPEED_REPLACEMENTS)
SPEED_FAMILIES = ("polynomial", "exponential", "multisine", "bump", "random_field")

FAMILIES = ("exponential","sinusoidal","bump","polynomial","original")
WEIGHTS = np.array([.15,.15,.15,.15,.40])


def load_sampling_config(path=None):
    path = Path(path) if path else Path(__file__).parent/"configs/sampling.json"
    config = json.loads(path.read_text())
    if config["q"]!=1.2 or config["rho"]!=.3:
        raise ValueError("This experiment fixes q=1.2, rho=.3")
    if tuple(config["family_order"])!=FAMILIES or not np.allclose(config["family_weights_each_component"],WEIGHTS):
        raise ValueError("Use the agreed five family weights 15/15/15/15/40")
    if config.get("sigma_minus") is None:
        raise ValueError("sigma_minus shape ranges need confirmation before generating training data")
    for side in ["sigma_plus","sigma_minus"]:
        c = config[side]
        for name in ["offset","span","envelope","sine_angular_frequency","exponential_rate","bump_beta","bump_center"]:
            bounds = c[name]
            if len(bounds)!=2 or not np.isfinite(bounds).all() or bounds[0]>bounds[1]:
                raise ValueError(f"Invalid {side}.{name}")
        if c["span"][0]<=0 or c["bump_beta"][0]<=0 or c["exponential_rate"][0]<=0:
            raise ValueError("Require positive spans, bump inverse widths and exponential rates")
    mix = config["mixture"]
    if mix["order"] != ["general", "target", "hard"]:
        raise ValueError("Use general/target/hard stratum order")
    for weights, count in [(mix["weights"],3),(mix["hard_pair_weights"],len(mix["hard_pairs"])),
                           (mix["bump_center_weights"],len(mix["bump_center_bins"]))]:
        if len(weights)!=count or min(weights)<0 or not np.isclose(sum(weights),1):
            raise ValueError("Stratum weights must be nonnegative and sum to one")
    for key in ["target_exact_speed_fraction","target_original_pair_fraction",
                "target_low_minus_fraction","hard_low_minus_fraction"]:
        if not 0<=mix[key]<=1:
            raise ValueError("Mixture fractions must lie in [0,1]")
    for key, bounds in [("low_minus_offset",config["sigma_minus"]["offset"]),
                        ("target_plus_offset",config["sigma_plus"]["offset"])]:
        v=mix[key]
        if not bounds[0]<=v[0]<=v[1]<=bounds[1]:
            raise ValueError("Target coupling ranges must stay inside the original ranges")
    for side in ["lambda","mu"]:
        for key, bounds in [("amplitude",config["speed_amplitude"]),("frequency_pi",config["speed_frequency_pi"])]:
            v=mix["near_speed"][side][key]
            if not bounds[0]<=v[0]<=v[1]<=bounds[1] or not bounds[0]<=mix["target_speed"][side][key]<=bounds[1]:
                raise ValueError("Target speeds must stay inside the original ranges")
    if any(a not in FAMILIES or b not in FAMILIES for a,b in mix["hard_pairs"]):
        raise ValueError("Unknown hard-pair family")
    if any(not 0<=a<b<=1 for a,b in mix["bump_center_bins"]):
        raise ValueError("Invalid bump-center interval")
    if not 0 < config["speed_amplitude"][0] <= config["speed_amplitude"][1] <= .5:
        raise ValueError("Speed amplitude must stay within the 0.5 envelope")
    if (shapes := config.get("speed_shapes")) is not None:
        weights = shapes["mode_weights"]
        if (len(weights) != len(SPEED_MODES) or min(weights) < 0
                or not np.isclose(sum(weights), 1) or not 0 <= shapes["mixed_fraction"] <= 1):
            raise ValueError("Invalid speed-shape mix")
        for key in ("bump_width", "random_field_length"):
            low, high = shapes[key]
            if not 0 < low <= high < float("inf"):
                raise ValueError(f"Invalid speed_shapes.{key}")
    return config


def draw(rng,bounds):
    return float(rng.uniform(*bounds))


def evaluate_sigma(record,x):
    x = np.asarray(x,dtype=float)
    family = record["family"]
    a,b = record["offset"],record["span"]
    if family=="exponential":
        k = record["rate"]
        shape = np.expm1(k*x)/np.expm1(k)
    elif family=="sinusoidal":
        # Zero phase; span is peak-to-peak height, offset a lower-envelope level.
        shape = .5*(1+np.sin(record["angular_frequency"]*x))
    elif family=="bump" or (family=="original" and record["component"]=="minus"):
        from physics import sech2
        shape = sech2(record["beta"]*(x-record["center"]))
    elif family=="polynomial":
        c2,c3 = record["higher_coefficients"]
        return a+b*x+c2*x*x+c3*x*x*x
    elif family=="original" and record["component"]=="plus":
        shape = x
    else:
        raise ValueError(f"Unknown sigma family {family}")
    return a+b*shape


def polynomial_extrema(record):
    """Exact endpoint/critical-point check; no clipping or grid-only bounds."""
    c2,c3 = record["higher_coefficients"]
    coefficients = [3*c3,2*c2,record["span"]]
    roots = np.roots(np.trim_zeros(coefficients,"f"))
    x = [0.,1.]+[float(r.real) for r in roots if abs(r.imag)<1e-12 and 0<r.real<1]
    values = evaluate_sigma(record,np.asarray(x))
    return float(values.min()),float(values.max())


def sigma_record(family,component,rng,config):
    c = config["sigma_"+component]
    for _ in range(10000):
        r = dict(family=family,component=component,offset=draw(rng,c["offset"]),span=draw(rng,c["span"]))
        if family=="exponential":
            r["rate"] = draw(rng,c["exponential_rate"])
        elif family=="sinusoidal":
            r.update(angular_frequency=draw(rng,c["sine_angular_frequency"]),phase=0.)
        elif family=="bump" or (family=="original" and component=="minus"):
            r.update(beta=draw(rng,c["bump_beta"]),
                     center=0. if family=="original" else draw(rng,c["bump_center"]))
        elif family=="polynomial":
            # The new terms use the original spatial-change scale, not 20% of zero.
            limit = c["higher_order_fraction"]*c["original_spatial_change_max"]
            r["higher_coefficients"] = rng.uniform(-limit,limit,size=2).tolist()
            lo,hi = polynomial_extrema(r)
            if lo<c["envelope"][0]-1e-12 or hi>c["envelope"][1]+1e-12:
                continue
        elif family!="original" or component!="plus":
            raise ValueError("Unknown family")
        return r
    raise RuntimeError("Polynomial rejection budget exhausted; check amplitude envelope")


def balanced_labels(count,rng):
    desired = count*WEIGHTS
    counts = np.floor(desired).astype(int)
    remainder = count-int(counts.sum())
    order = np.argsort(-(desired-counts),kind="stable")
    counts[order[:remainder]] += 1
    labels = np.repeat(np.asarray(FAMILIES),counts)
    rng.shuffle(labels)
    return labels


def allocated_counts(count, weights):
    desired = np.asarray(weights)*count
    result = np.floor(desired).astype(int)
    order = np.argsort(-(desired-result),kind="stable")
    result[order[:count-int(result.sum())]] += 1
    return result


def stratified_flags(count, fraction, rng):
    flags = np.arange(count)<int(round(count*fraction))
    rng.shuffle(flags)
    return flags


def speed_record(amplitude, rng, settings):
    count = 1 + int(rng.random() < settings["mixed_fraction"])
    components = []
    for family in rng.choice(SPEED_FAMILIES, size=count, replace=False):
        if family == "polynomial":
            coefficients = [0.0, *rng.normal(size=rng.integers(1, 4)).tolist()]
            params = dict(coefficients=coefficients)
        elif family == "exponential":
            params = dict(rate=float(rng.choice([-1, 1]) * rng.uniform(.8, 3.)),
                          sign=int(rng.choice([-1, 1])))
        elif family == "bump":
            params = dict(center=float(rng.random()), width=draw(rng, settings["bump_width"]),
                          sign=int(rng.choice([-1, 1])))
        else:
            if family == "multisine":
                frequencies = np.pi * rng.uniform(1., 4., rng.integers(2, 4))
            else:
                length = draw(rng, settings["random_field_length"])
                frequencies = np.clip(rng.normal(0., 1. / length, 16), -4. * np.pi, 4. * np.pi)
            params = dict(frequencies=frequencies.tolist(),
                          phases=rng.uniform(0., 2. * np.pi, len(frequencies)).tolist(),
                          coefficients=rng.normal(size=len(frequencies)).tolist())
        components.append(dict(family=str(family), **params))
    weights = rng.uniform(.2, 1., count)
    return dict(amplitude=amplitude, components=components, weights=(weights / weights.sum()).tolist())


def evaluate_speed(record, x, side):
    base = 1. if side == "lambda" else 2.
    if "components" not in record:
        wave = np.sin if side == "lambda" else np.cos
        return base + record["amplitude"] * wave(np.pi * record["frequency_pi"] * x)
    shape = np.zeros_like(x)
    for weight, component in zip(record["weights"], record["components"]):
        family = component["family"]
        if family == "polynomial":
            coefficients = np.asarray(component["coefficients"])
            values = np.polynomial.legendre.legval(2*x-1, coefficients) / np.abs(coefficients).sum()
        elif family == "exponential":
            rate = component["rate"]
            values = component["sign"] * (2*np.expm1(rate*x)/np.expm1(rate)-1)
        elif family == "bump":
            values = component["sign"] * np.exp(-((x-component["center"])/component["width"])**2)
        else:
            coefficients = np.asarray(component["coefficients"])
            phases = np.outer(x, component["frequencies"]) + component["phases"]
            values = (np.sin(phases)*coefficients).sum(axis=1) / np.abs(coefficients).sum()
        shape += weight * values
    return base + record["amplitude"] * shape


def sample_records(samples,seed,config=None):
    """Independent split-specific draws; no time trajectories or reused test IDs.

    General preserves the old marginal family weights. Target increases density
    at/near the application speeds. Hard explicitly allocates difficult pairs and
    spatial bump-center regions. No errors of held-out samples guide selection.
    """
    import copy
    config = config if config is not None else load_sampling_config()
    if samples<40:
        raise ValueError("Use at least 40 records")
    mix = config["mixture"]
    split_counts = [int(.8*samples),int(.1*samples)]
    split_counts.append(samples-sum(split_counts))
    records = []
    split_seeds = np.random.SeedSequence(seed).spawn(7)
    for split,count,split_seed,speed_seed in zip(["train","val","test"],split_counts,split_seeds[:3],split_seeds[4:]):
        rng = np.random.default_rng(split_seed)
        speed_rng = np.random.default_rng(speed_seed)
        shape_settings = config.get("speed_shapes")
        for stratum,n in zip(mix["order"],allocated_counts(count,mix["weights"])):
            n=int(n)
            plus,minus = balanced_labels(n,rng),balanced_labels(n,rng)
            exact = stratified_flags(n,mix["target_exact_speed_fraction"],rng)
            original = stratified_flags(n,mix["target_original_pair_fraction"],rng)
            low = stratified_flags(n,mix["target_low_minus_fraction"] if stratum=="target"
                                   else mix["hard_low_minus_fraction"],rng)
            pair_ids=np.repeat(np.arange(len(mix["hard_pairs"])),
                               allocated_counts(n,mix["hard_pair_weights"]))
            rng.shuffle(pair_ids)
            center_ids = np.repeat(np.arange(len(mix["bump_center_bins"])),
                                   allocated_counts(n,mix["bump_center_weights"]))
            rng.shuffle(center_ids)
            other_center_ids=center_ids.copy()
            rng.shuffle(other_center_ids)
            modes = ["general"] * n
            if stratum=="general" and shape_settings:
                modes = np.repeat(SPEED_MODES, allocated_counts(n, shape_settings["mode_weights"]))
                speed_rng.shuffle(modes)
            for j in range(n):
                local = copy.deepcopy(config)
                fp,fm = str(plus[j]),str(minus[j])
                speeds = {s:dict(amplitude=draw(rng,config["speed_amplitude"]),
                                frequency_pi=draw(rng,config["speed_frequency_pi"]))
                          for s in ["lambda","mu"]}
                speed_mode="general"
                if stratum=="target":
                    speed_mode="exact" if exact[j] else "near"
                    speeds = copy.deepcopy(mix["target_speed"]) if exact[j] else {
                        s:{k:draw(rng,v) for k,v in mix["near_speed"][s].items()}
                        for s in ["lambda","mu"]}
                    local["sigma_plus"]["offset"]=mix["target_plus_offset"]
                    if original[j]:
                        fp=fm="original"
                if stratum=="hard":
                    fp,fm=mix["hard_pairs"][int(pair_ids[j])]
                if stratum in {"target","hard"} and low[j]:
                    local["sigma_minus"]["offset"]=mix["low_minus_offset"]
                rp=sigma_record(fp,"plus",rng,local)
                rm=sigma_record(fm,"minus",rng,local)
                if stratum=="hard":
                    for r,bin_id in zip([rp,rm],[center_ids[j],other_center_ids[j]]):
                        if r["family"]=="bump":
                            r["center"]=draw(rng,mix["bump_center_bins"][int(bin_id)])
                if stratum=="general":
                    speed_mode = str(modes[j])
                    for side in SPEED_REPLACEMENTS[speed_mode]:
                        speeds[side] = speed_record(speeds[side]["amplitude"], speed_rng, shape_settings)
                records.append(dict(kind="static_family",split=split,stratum=stratum,
                    speed_mode=speed_mode,**speeds,sigma_plus=rp,sigma_minus=rm,
                    q=config["q"],rho=config["rho"]))
    np.random.default_rng(split_seeds[3]).shuffle(records)
    splits = {s:np.array([i for i,r in enumerate(records) if r["split"]==s],dtype=np.int64)
              for s in ["train","val","test"]}
    return records,splits
