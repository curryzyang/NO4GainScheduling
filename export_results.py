"""Create/verify a relocatable return archive, including ALL plotting data."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile
from common import SCHEMA,sha256


def verify_archive(path):
    with zipfile.ZipFile(path) as z:
        bad=z.testzip()
        if bad:
            raise ValueError("Corrupt archive member: "+bad)
        manifest=json.loads(z.read("return_manifest.json"))
        for name,expected in manifest["sha256"].items():
            with z.open(name) as f:
                h=hashlib.sha256()
                for chunk in iter(lambda:f.read(1024*1024),b""):
                    h.update(chunk)
            if h.hexdigest()!=expected:
                raise ValueError("Checksum mismatch: "+name)
    return len(manifest["sha256"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--out",type=Path)
    p.add_argument("--include-trajectories",action="store_true",help="Also include full trajectory archives and diagnostics")
    p.add_argument("--verify",type=Path)
    args=p.parse_args()
    if args.verify:
        print("Verified",verify_archive(args.verify),"files in",args.verify)
        return
    root=args.root.resolve()
    output=(args.out or root/"exports"/("ne_1211_results_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")+".zip")).resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        p.error("Refusing to overwrite an existing return archive")
    members=[]
    for path in sorted(root.rglob("*")):
        rel=path.relative_to(root)
        if not path.is_file() or path.resolve()==output or any(x in {"__pycache__","exports",".git","transfer_backups"} for x in rel.parts):
            continue
        if path.name==".DS_Store" or path.suffix==".tmp" or path.name=="return_manifest.json":
            continue
        if path.suffix == ".npy":
            continue
        if not args.include_trajectories and path.name in {"trajectory.npz", "trajectory.csv"}:
            continue
        members.append((path,rel.as_posix()))
    names = {name for _, name in members}
    required = [f"results/{stage}/plot_manifest.json" for stage in ("main","delay","accuracy")]
    required.append("results/main/no_best/best_profiles.npz")
    missing = [name for name in required if name not in names]
    manifest=dict(schema=SCHEMA,created_utc=datetime.now(timezone.utc).isoformat(),
        include_full_trajectories=args.include_trajectories,
        plotting_data="curve.npz, best_profiles.npz, events.csv, plot manifests, source scripts and plot_data exports",
        missing_formal_plot_sources=missing,
        sha256={name:sha256(path) for path,name in members})
    with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for path,name in members:
            z.write(path,name)
        z.writestr("return_manifest.json",json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    count=verify_archive(output)
    print(f"Verified return archive: {output} ({count} files; {output.stat().st_size} bytes)")
    if missing:
        print("Not a completed formal run; missing:",", ".join(missing))


if __name__=="__main__":
    main()
