"""
Force every labelsTr/<case>.nii.gz to share geometry (origin & direction)
with the corresponding imagesTr/<case>_0001.nii.gz (PET).

FDAT v2 ships some labels with axis flips (e.g. Y direction +1 vs image -1)
while encoding the same physical volume. SimpleITK reads voxel arrays directly,
so a flipped label silently teaches the model the wrong location. We:
  1) compare label direction with PET direction on diagonal axes
  2) flip the label numpy array along axes whose direction sign differs
  3) CopyInformation(PET) and overwrite

Off-diagonal directions (oblique) are not supported and are reported.

Usage:
  python scripts/fix_labels_geometry.py --dataset D:/autopet/dataset/Dataset998_AutoPETV
"""
import os
import sys
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import SimpleITK as sitk

# tolerance for "equal" floats in direction/origin
TOL_DIR = 1e-5
TOL_ORI = 1e-3


def is_axis_aligned(d: tuple[float, ...]) -> bool:
    # direction is row-major 3x3; off-diagonal entries should be ~0
    off = [d[1], d[2], d[3], d[5], d[6], d[7]]
    return all(abs(x) < TOL_DIR for x in off)


def diag_signs(d: tuple[float, ...]) -> tuple[int, int, int]:
    return (
        1 if d[0] >= 0 else -1,
        1 if d[4] >= 0 else -1,
        1 if d[8] >= 0 else -1,
    )


def _fix_one(args):
    case, imagesTr, labelsTr = args
    pet_path = os.path.join(imagesTr, f"{case}_0001.nii.gz")
    lbl_path = os.path.join(labelsTr, f"{case}.nii.gz")
    if not (os.path.exists(pet_path) and os.path.exists(lbl_path)):
        return case, "skip_missing", None
    pet = sitk.ReadImage(pet_path)
    lbl = sitk.ReadImage(lbl_path)

    pet_d = pet.GetDirection()
    lbl_d = lbl.GetDirection()
    pet_o = pet.GetOrigin()
    lbl_o = lbl.GetOrigin()
    pet_s = pet.GetSize()
    lbl_s = lbl.GetSize()

    # cheap path: already aligned
    if (all(abs(a - b) < TOL_DIR for a, b in zip(pet_d, lbl_d))
            and all(abs(a - b) < TOL_ORI for a, b in zip(pet_o, lbl_o))
            and pet_s == lbl_s):
        return case, "ok_already", None

    if not (is_axis_aligned(pet_d) and is_axis_aligned(lbl_d)):
        return case, "skip_oblique", f"pet_d={pet_d} lbl_d={lbl_d}"

    if pet_s != lbl_s:
        return case, "skip_size", f"pet_size={pet_s} lbl_size={lbl_s}"

    ps = diag_signs(pet_d)
    ls = diag_signs(lbl_d)
    # numpy array order for sitk is (z, y, x); sitk axis x=0, y=1, z=2 → np axis 2,1,0
    arr = sitk.GetArrayFromImage(lbl)
    flips: list[str] = []
    if ps[0] != ls[0]:
        arr = arr[:, :, ::-1]
        flips.append("X")
    if ps[1] != ls[1]:
        arr = arr[:, ::-1, :]
        flips.append("Y")
    if ps[2] != ls[2]:
        arr = arr[::-1, :, :]
        flips.append("Z")

    new = sitk.GetImageFromArray(arr)
    new.CopyInformation(pet)
    sitk.WriteImage(new, lbl_path, useCompression=True)
    return case, "fixed", ",".join(flips) if flips else "geom_only"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    ds = args.dataset
    imagesTr = os.path.join(ds, "imagesTr")
    labelsTr = os.path.join(ds, "labelsTr")
    if not (os.path.isdir(imagesTr) and os.path.isdir(labelsTr)):
        sys.exit(f"imagesTr/labelsTr not found under {ds}")
    cases = sorted(f[:-7] for f in os.listdir(labelsTr) if f.endswith(".nii.gz"))
    print(f"cases: {len(cases)}")

    counters = {"ok_already": 0, "fixed": 0, "skip_oblique": 0,
                "skip_size": 0, "skip_missing": 0}
    notes: list[str] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed(ex.submit(_fix_one, (c, imagesTr, labelsTr))
                                for c in cases):
            case, status, info = fut.result()
            counters[status] = counters.get(status, 0) + 1
            if status not in ("ok_already", "fixed"):
                notes.append(f"{case}\t{status}\t{info}")
            if status == "fixed" and info and info != "geom_only":
                notes.append(f"{case}\tfixed\tflip={info}")

    for k, v in counters.items():
        print(f"  {k}: {v}")
    if notes:
        out = os.path.join(ds, "labels_geometry_fix_report.tsv")
        with open(out, "w", encoding="utf-8") as f:
            f.write("case\tstatus\tinfo\n")
            f.write("\n".join(notes) + "\n")
        print(f"report: {out}")


if __name__ == "__main__":
    main()
