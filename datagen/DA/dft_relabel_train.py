#!/usr/bin/env python

import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from ase.io import read

from qmlearn.drivers.mol import QMMol
from qmlearn.preprocessing import build_properties
from qmlearn.io import write_db, read_db


# =============================================================================
# User settings
# =============================================================================

DATA_ROOT = "/home/aniruddhaseal/midway_links/gagliardi/ml_dm1/da_data/da_data_traj_collect"

BASIS = "6-31g*"
XC = "B3LYP, B3LYP"
METHOD = "rks"

# Faster relabeling: no forces
PROPERTIES = ["vext", "gamma", "energy"]

STRIDE = 1

DB_TRAIN = os.path.join(DATA_ROOT, "da_b3lyp_train.hdf5")
DB_TEST = os.path.join(DATA_ROOT, "da_b3lyp_test.hdf5")


# =============================================================================
# Helpers
# =============================================================================

def load_traj_file(filename, stride=1):
    path = os.path.join(DATA_ROOT, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")

    images = read(path, index=":")
    return images[::stride]


def collect_images():
    train_images = []
    test_images = []

    print("\nLoading trajectories...")
    print("=" * 80)

    # Train: set 1 to 3, both for and back
    for i in range(1, 4):
        for direction in ["for", "back"]:
            fname = f"md_{direction}_{i}.traj"
            imgs = load_traj_file(fname, stride=STRIDE)
            train_images.extend(imgs)
            print(f"TRAIN {fname:15s}: {len(imgs)} frames")

    # Test: set 4 and 5, both for and back
    for i in range(4, 6):
        for direction in ["for", "back"]:
            fname = f"md_{direction}_{i}.traj"
            imgs = load_traj_file(fname, stride=STRIDE)
            test_images.extend(imgs)
            print(f"TEST  {fname:15s}: {len(imgs)} frames")

    print("=" * 80)
    print(f"Total train frames: {len(train_images)}")
    print(f"Total test frames : {len(test_images)}")

    if len(train_images) == 0:
        raise RuntimeError("No training images loaded.")

    if len(test_images) == 0:
        raise RuntimeError("No test images loaded.")

    return train_images, test_images


def make_refqmmol(ref_atoms):
    print("\nBuilding reference QMMol...")
    print("=" * 80)

    refqmmol = QMMol(
        atoms=ref_atoms,
        method=METHOD,
        basis=BASIS,
        xc=XC,
    )

    print(f"Method : {METHOD}")
    print(f"XC     : {XC}")
    print(f"Basis  : {BASIS}")
    print(f"Formula: {ref_atoms.get_chemical_formula()}")
    print(f"nao    : {refqmmol.engine.nao}")
    print("=" * 80)

    return refqmmol


def relabel_and_write(images, refqmmol, db_path, label):
    if os.path.exists(db_path):
        print(f"\n{label} DB already exists. Skipping:")
        print(db_path)
        return

    print(f"\nRunning {label} relabeling...")
    print("=" * 80)
    print(f"Number of frames : {len(images)}")
    print(f"Level            : {XC}/{BASIS}")
    print(f"Properties       : {PROPERTIES}")
    print(f"Output DB        : {db_path}")
    print("=" * 80)

    t0 = time.time()

    props = build_properties(
        images,
        refqmmol=refqmmol,
        properties=PROPERTIES,
    )

    write_db(db_path, refqmmol, images, props)

    elapsed = time.time() - t0

    print("=" * 80)
    print(f"Finished {label}")
    print(f"Saved → {db_path}")
    print(f"Wall time: {elapsed / 60:.2f} min")
    print("=" * 80)


def sanity_check():
    print("\nSanity check...")
    print("=" * 80)

    train_db = read_db(DB_TRAIN, names=METHOD)

    train_props = train_db["properties"]

    print(f"Train samples: {len(train_props['energy'])}")

    print("\nTrain energy range:")
    print(np.min(train_props["energy"]), np.max(train_props["energy"]))

    print("=" * 80)


# =============================================================================
# Main
# =============================================================================

def main():
    print("\nDFT relabeling script")
    print("=" * 80)
    print(f"DATA_ROOT          : {DATA_ROOT}")
    print("=" * 80)

    train_images, test_images = collect_images()

    ref_atoms = train_images[0].copy()
    refqmmol = make_refqmmol(ref_atoms)

    relabel_and_write(
        images=train_images,
        refqmmol=refqmmol,
        db_path=DB_TRAIN,
        label="TRAIN",
    )

    sanity_check()

    print("\nDone.")


if __name__ == "__main__":
    main()