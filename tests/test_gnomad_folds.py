import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest


@pytest.mark.parametrize("backend", ["slurm", "gcp"])
def test_merged_fold_selection_and_resume(tmp_path, monkeypatch, backend):
    gnomad = pytest.importorskip("westminster.scripts.westminster_gnomad_folds")
    monkeypatch.setenv("HG38", str(tmp_path))
    (tmp_path / "all31k.vcf").touch()
    scored = []
    jobs = []

    def score(args):
        selected = [int(fi) for fi in args.fold_subset_list.split(",")]
        scored.append(selected)
        for fi in selected:
            sub = f"f{fi}c0"
            d = (
                tmp_path / sub / args.out_dir
                if args.embed
                else Path(args.gcp_fetch_output) / sub
            )
            d.mkdir(parents=True, exist_ok=True)
            with h5py.File(d / "scores.h5", "w") as h:
                h["snp"] = np.array([b"common:a", b"rare:b", b"novel:c"])
                for k in ("chr", "ref_allele", "alt_allele"):
                    h[k] = np.array([b"A"] * 3)
                h["pos"] = np.arange(3)
                h["cov/logSUM"] = np.full((3, 1), fi, dtype="float16")
        ensemble = (
            tmp_path / "ensemble" / args.out_dir
            if args.embed
            else Path(args.gcp_fetch_output) / "ensemble"
        )
        ensemble.mkdir(parents=True, exist_ok=True)

    def run(*options):
        jobs.clear()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "gnomad",
                "--gnomad",
                str(tmp_path),
                "--folds",
                "2",
                "--backend",
                backend,
                *options,
                "params",
                str(tmp_path),
            ],
        )
        gnomad.main()
        return {Path(job.out_file).parents[1].name for job in jobs}

    monkeypatch.setattr(gnomad, "snp_folds", score)
    monkeypatch.setattr(
        gnomad.slurmrunner, "multi_run", lambda batch, **kw: jobs.extend(batch)
    )

    # Existing classifier results from separately scored rare/common inputs.
    for sub in ("f1c0", "ensemble"):
        stats = tmp_path / sub / "gnomad/class31k-cov-logSUM/stats.txt"
        stats.parent.mkdir(parents=True)
        stats.touch()
        os.utime(stats, (1, 1))
    run("--f_list", "1", "--scores_only")
    assert scored == [[1]]
    assert not (tmp_path / "f0c0").exists()
    assert run("--f_list", "1", "--metrics_only") == {"f1c0", "ensemble"}

    # A finished refit is current until its inputs change.
    for job in jobs:
        stats = Path(job.out_file).with_suffix("") / "stats.txt"
        stats.touch()
    assert run("--f_list", "1") == set()
    assert scored == [[1]]

    # Adding a fold changes the ensemble. Shrinking it reuses fold scores.
    assert run() == {"f0c0", "ensemble"}
    assert scored == [[1], [0]]
    ensemble = tmp_path / "ensemble/gnomad/rare31k/scores.h5"
    with h5py.File(ensemble) as h:
        assert h["cov/logSUM"][0, 0] == 0.5
    with pytest.raises(SystemExit):
        run("--metrics_only", "--f_list", "1")
    run("--scores_only", "--f_list", "1")
    with h5py.File(ensemble) as h:
        assert h["cov/logSUM"][0, 0] == 1
    assert scored == [[1], [0]]

    (tmp_path / "f1c0/gnomad/novel31k/scores.h5").unlink()
    run("--scores_only", "--f_list", "1")
    assert scored == [[1], [0], [1]]


def test_metrics_only_reads_legacy_scores(tmp_path, monkeypatch):
    gnomad = pytest.importorskip("westminster.scripts.westminster_gnomad_folds")
    monkeypatch.setenv("HG38", str(tmp_path))
    jobs = []
    monkeypatch.setattr(
        gnomad.slurmrunner, "multi_run", lambda batch, **kw: jobs.extend(batch)
    )
    for sub in ("f1c0", "ensemble"):
        d = tmp_path / sub / "gnomad"
        for s in ("rare", "common"):
            directory = d / f"{s}31k"
            directory.mkdir(parents=True)
            with h5py.File(directory / "scores.h5", "w") as h:
                h["cov/logSUM"] = [[1]]
        stats = d / "class31k-cov-logSUM/stats.txt"
        stats.parent.mkdir()
        stats.touch()
    # Only the single-fold common input changed after classification.
    os.utime(tmp_path / "f1c0/gnomad/class31k-cov-logSUM/stats.txt", (2, 2))
    os.utime(tmp_path / "f1c0/gnomad/rare31k/scores.h5", (1, 1))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gnomad",
            "--folds",
            "2",
            "--f_list",
            "1",
            "--metrics_only",
            "params",
            str(tmp_path),
        ],
    )
    gnomad.main()
    assert len(jobs) == 1
    assert Path(jobs[0].out_file).parents[1].name == "f1c0"
