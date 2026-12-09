# Copyright 2023 Calico LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================

import errno
import h5py
import json
import os
from pathlib import Path
import shutil
import numpy as np


def gcp_mirror_dir(models_dir: str, out_dir: str) -> str:
    """Stage GCP scores inside each models directory for isolated, local moves."""
    return os.path.join(models_dir, ".gcp_fetch", out_dir.lstrip(os.sep))


def relocate_gcp_scores(out_dir: str, models_dir: str, fold_crosses: list):
    """Move mirrored scores to ``{models_dir}/{sub}/{out_dir}``, then prune empties.

    ``out_dir`` is embed-relative (e.g. ``eqtl/merge``); ``fold_crosses`` lists
    fold identifiers (e.g. ``f0c0``). The ensemble is always included.
    """
    mirror = gcp_mirror_dir(models_dir, out_dir)
    cleanup_dirs = []
    for sub in list(fold_crosses) + ["ensemble"]:
        src = os.path.join(mirror, sub)
        if not os.path.isdir(src):
            raise FileNotFoundError(f"expected GCP-fetched scores at {src}")
        dst = os.path.join(models_dir, sub, out_dir.lstrip(os.sep))
        os.makedirs(dst, exist_ok=True)
        for name in os.listdir(src):
            shutil.move(os.path.join(src, name), os.path.join(dst, name))
        cleanup_dirs.append(Path(src))

    # Only prune this stage and its ancestors, never sibling stages.
    fetch_root = Path(models_dir) / ".gcp_fetch"
    for root in (Path(mirror), *Path(mirror).parents):
        cleanup_dirs.append(root)
        if root == fetch_root:
            break
    for root in cleanup_dirs:
        try:
            os.rmdir(root)
        except OSError as exc:
            if exc.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
                raise


def link_merge_scores(
    models_dir: str, out_dir: str, merge_dir: str, fold_crosses: list
):
    """Link covering fold scores and rebuild the requested folds' ensemble.

    Tissue splitting checks variant coverage. Source paths and fold selection
    must stay fixed on reruns; use a new output directory to change them.
    """
    from baskerville.scripts.hound_snp_folds import ensemble_scores

    if not fold_crosses:
        raise ValueError("At least one fold is required")

    sources = []
    links = []
    for sub in fold_crosses:
        src = os.path.join(models_dir, sub, merge_dir, "merge")
        if not os.path.isfile(os.path.join(src, "scores.h5")):
            raise FileNotFoundError(f"expected merge scores at {src}/scores.h5")
        sources.append(os.path.realpath(src))
        dst_dir = os.path.join(models_dir, sub, out_dir)
        dst = os.path.join(dst_dir, "merge")
        if os.path.islink(dst):
            if os.path.realpath(dst) != os.path.realpath(src):
                raise FileExistsError(
                    f"{dst} points to a different source; use a new output directory"
                )
        elif os.path.exists(dst):
            raise FileExistsError(f"{dst} exists and is not a link")
        else:
            links.append((src, dst_dir, dst))

    ensemble_dir = Path(models_dir) / "ensemble" / out_dir / "merge"
    sources_file = ensemble_dir / "sources.json"
    if ensemble_dir.is_symlink() or (
        ensemble_dir.exists()
        and (
            not sources_file.is_file()
            or json.loads(sources_file.read_text()) != sources
        )
    ):
        raise FileExistsError(
            f"{ensemble_dir} has different or unknown sources; use a new output directory"
        )

    for src, dst_dir, dst in links:
        os.makedirs(dst_dir, exist_ok=True)
        rel = os.path.relpath(src, dst_dir)
        os.symlink(rel, dst)
        print(f"{dst} -> {rel}")

    ensemble_dir.mkdir(parents=True, exist_ok=True)
    sources_file.write_text(json.dumps(sources) + "\n")
    ensemble_scores(str(ensemble_dir), sources)


def collect_scores(out_dir: str, num_jobs: int, h5f_name: str = "scores.h5"):
    """Collect parallel SAD jobs' output into one HDF5.

    Args:
      out_dir (str): Output directory.
      num_jobs (int): Number of jobs to combine results from.
    """
    # count variants
    num_variants = 0
    for pi in range(num_jobs):
        # open job
        job_h5_file = "%s/job%d/%s" % (out_dir, pi, h5f_name)
        job_h5_open = h5py.File(job_h5_file, "r")
        num_variants += len(job_h5_open["snp"])
        job_h5_open.close()

    # initialize final h5
    final_h5_file = "%s/%s" % (out_dir, h5f_name)
    final_h5_open = h5py.File(final_h5_file, "w")

    # keep dict for string values
    final_strings = {}

    job0_h5_file = "%s/job0/%s" % (out_dir, h5f_name)
    job0_h5_open = h5py.File(job0_h5_file, "r")
    for key in job0_h5_open.keys():
        if key in ["percentiles", "target_ids", "target_labels"]:
            # copy
            final_h5_open.create_dataset(key, data=job0_h5_open[key])

        elif key[-4:] == "_pct":
            values = np.zeros(job0_h5_open[key].shape)
            final_h5_open.create_dataset(key, data=values)

        elif job0_h5_open[key].dtype.char == "S":
            final_strings[key] = []

        elif job0_h5_open[key].ndim == 1:
            final_h5_open.create_dataset(
                key, shape=(num_variants,), dtype=job0_h5_open[key].dtype
            )

        else:
            num_targets = job0_h5_open[key].shape[1]
            final_h5_open.create_dataset(
                key, shape=(num_variants, num_targets), dtype=job0_h5_open[key].dtype
            )

    job0_h5_open.close()

    # set values
    vi = 0
    for pi in range(num_jobs):
        # open job
        job_h5_file = "%s/job%d/%s" % (out_dir, pi, h5f_name)
        job_h5_open = h5py.File(job_h5_file, "r")

        # append to final
        for key in job_h5_open.keys():
            if key in ["percentiles", "target_ids", "target_labels"]:
                # once is enough
                pass

            elif key[-4:] == "_pct":
                # average
                u_k1 = np.array(final_h5_open[key])
                x_k = np.array(job_h5_open[key])
                final_h5_open[key][:] = u_k1 + (x_k - u_k1) / (pi + 1)

            else:
                if job_h5_open[key].dtype.char == "S":
                    final_strings[key] += list(job_h5_open[key])
                else:
                    job_variants = job_h5_open[key].shape[0]
                    try:
                        final_h5_open[key][vi : vi + job_variants] = job_h5_open[key]
                    except TypeError as e:
                        print(e)
                        print(
                            f"{job_h5_file} {key} has the wrong shape. Remove this file and rerun"
                        )
                        exit()

        vi += job_variants
        job_h5_open.close()

    # create final string datasets
    for key in final_strings:
        final_h5_open.create_dataset(key, data=np.array(final_strings[key], dtype="S"))

    final_h5_open.close()


def nonzero_h5(h5_file: str, stat_keys):
    """Verify the HDF5 exists, and there are nonzero values
      for each stat key given.

    Args:
      h5_file (str): HDF5 file name.
      stat_keys ([str]): List of SNP stat keys.
    """
    if os.path.isfile(h5_file):
        try:
            with h5py.File(h5_file, "r") as h5_open:
                for sk in stat_keys:
                    sad = h5_open[sk][:]
                    if (sad != 0).sum() == 0:
                        return False
                return True
        except:
            return False
    else:
        return False


def split_scores(
    in_dir: str, out_dirs: dict, copy_quantiles: bool = False, chunk=65536
):
    """Split a merged scores.h5 into one file per set.

    SNP IDs must be ``<set>:<rest>`` (gnomad merge_sets.py); outputs keep ``<rest>``.
    ``out_dirs`` maps set -> output dir. SNP-indexed rows and SNP-gene pairs are
    subset and ``snp_idx`` renumbered. Quantiles are recomputed per set, or copied
    when ``copy_quantiles`` (they came from a normalization file).
    """
    from baskerville.snps import write_quantiles

    with h5py.File(f"{in_dir}/scores.h5", "r") as src:
        ids = src["snp"][:]
        kind, _, rest = np.char.partition(ids, b":").T
        valid = np.isin(kind, [s.encode() for s in out_dirs]) & (rest != b"")
        if not valid.all():
            raise ValueError(
                f"Invalid merged SNP ID {ids[np.argmax(~valid)]!r} in {src.filename}; "
                f"expected <set>:<id> with set in {', '.join(out_dirs)}"
            )
        keys = []
        src.visititems(
            lambda k, o: keys.append(k) if isinstance(o, h5py.Dataset) else None
        )
        stats = [k for k in keys if "/" in k and not k.endswith("_quantiles")]
        quants = [k for k in keys if k.endswith("_quantiles")]
        snp_keys = [k for k in stats if k.startswith("cov/")]
        pair_keys = [k for k in stats if not k.startswith("cov/")]
        snp_idx = src["snp_idx"][:] if "snp_idx" in src else None
        for name, out_dir in out_dirs.items():
            rows = kind == name.encode()
            os.makedirs(out_dir, exist_ok=True)
            for t in Path(in_dir).glob("targets_*.txt"):
                shutil.copy(t, out_dir)
            out_file = Path(out_dir) / "scores.h5"
            partial = out_file.with_suffix(".h5.partial")
            with h5py.File(partial, "w") as dst:
                dst["snp"] = rest[rows]
                for k in ["chr", "pos", "ref_allele", "alt_allele"]:
                    dst[k] = src[k][:][rows]
                for k in ["quantiles", "gene_ids"]:
                    if k in src:
                        dst[k] = src[k][:]
                for k in snp_keys:
                    _copy_rows(src[k], dst, k, rows, chunk)
                if snp_idx is not None:
                    pairs = rows[snp_idx]
                    dst["snp_idx"] = (np.cumsum(rows) - 1)[snp_idx[pairs]].astype(
                        np.int32
                    )
                    dst["gene_idx"] = src["gene_idx"][:][pairs]
                    for k in pair_keys:
                        _copy_rows(src[k], dst, k, pairs, chunk)
                if copy_quantiles:
                    for k in quants:
                        dst[k] = src[k][:]
                else:
                    write_quantiles(dst, snp_keys + pair_keys)
                dst.attrs["split_set"] = name
            os.replace(partial, out_file)


def _copy_rows(ds, dst, key, mask, chunk):
    """Write ``ds[mask]`` to ``dst[key]``, reading ``chunk`` rows at a time."""
    out = dst.create_dataset(
        key, shape=(int(mask.sum()),) + ds.shape[1:], dtype=ds.dtype
    )
    o = 0
    for s in range(0, ds.shape[0], chunk):
        m = mask[s : s + chunk]
        if m.any():
            block = ds[s : s + chunk][m]
            out[o : o + len(block)] = block
            o += len(block)
