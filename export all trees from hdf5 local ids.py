#!/usr/bin/env python3
import argparse
import csv
import os

import h5py
import numpy as np


def ensure_int64(a):
    a = np.asarray(a)
    if a.dtype.kind not in "iu":
        a = a.astype(np.int64)
    else:
        a = a.astype(np.int64, copy=False)
    return a


def ensure_float64(a):
    a = np.asarray(a)
    if a.dtype != np.float64:
        a = a.astype(np.float64)
    return a


def levels_from_desc_chain(uid, desc_uid):
    """
    Build internal levels from descendant links.

    root (desc_uid == -1) gets level = 1
    progenitors get increasing level away from the root
    """
    uid = np.asarray(uid, dtype=np.int64)
    desc_uid = np.asarray(desc_uid, dtype=np.int64)
    uid_to_idx = {int(u): i for i, u in enumerate(uid)}
    n = uid.size
    level = np.full(n, 0, dtype=np.int32)

    roots = np.where(desc_uid == -1)[0]
    for r in roots:
        level[r] = 1

    for i in range(n):
        if level[i] != 0:
            continue

        path = []
        cur = i
        while True:
            if level[cur] != 0:
                base = int(level[cur])
                break

            path.append(cur)
            d = int(desc_uid[cur])

            if d == -1 or d not in uid_to_idx:
                base = 1
                break

            cur = uid_to_idx[d]

        for node in reversed(path):
            base += 1
            level[node] = base

    return level


def write_scales_txt(out_path, scale_factor):
    a_unique = np.unique(np.asarray(scale_factor, dtype=np.float64))
    a_unique = np.sort(a_unique)
    z_unique = 1.0 / a_unique - 1.0

    with open(out_path, "w") as fp:
        for i, (a, z) in enumerate(zip(a_unique, z_unique)):
            fp.write(f"{i:6d}  {a:.8e}  {z:.8e}\n")

    return len(a_unique), float(z_unique.min()), float(z_unique.max())


def final_halo_info(uid, desc_uid, mass):
    finals = np.where(desc_uid == -1)[0]
    if finals.size == 0:
        return -1, np.nan
    j = finals[np.argmax(mass[finals])]
    return int(uid[j]), float(mass[j])


def build_local_rank_map(values):
    """
    Given an array of global IDs that are unique within the subtree,
    return a map from global ID -> local zero-based rank after sorting.
    """
    values = np.asarray(values, dtype=np.int64)
    uniq = np.unique(values)

    if uniq.size != values.size:
        raise ValueError("Expected unique IDs within subtree when building local rank map.")

    uniq_sorted = np.sort(uniq)
    return {int(v): int(i) for i, v in enumerate(uniq_sorted)}


def remap_with_rank_map(values, rank_map, allow_minus1=False, name="id"):
    """
    Remap an array of global IDs to local zero-based ranks.
    """
    out = np.empty(len(values), dtype=np.int32)

    for i, v in enumerate(np.asarray(values, dtype=np.int64)):
        iv = int(v)
        if allow_minus1 and iv == -1:
            out[i] = -1
        else:
            if iv not in rank_map:
                raise ValueError(f"{name} value {iv} not found in local rank map.")
            out[i] = np.int32(rank_map[iv])

    return out


def localize_tree_ids(bf_global, df_global, lp_global, ld_global):
    """
    Convert global BF/DF/LP/LD IDs into subtree-local zero-based IDs.

    Assumptions:
    - bf_global values are unique within the subtree
    - df_global values are unique within the subtree
    - lp_global and ld_global refer to DF-style IDs and should map through df_rank
    - -1 is preserved where present
    """
    bf_global = ensure_int64(bf_global)
    df_global = ensure_int64(df_global)
    lp_global = ensure_int64(lp_global)
    ld_global = ensure_int64(ld_global)

    bf_rank = build_local_rank_map(bf_global)
    df_rank = build_local_rank_map(df_global)

    bf_local = remap_with_rank_map(bf_global, bf_rank, allow_minus1=False, name="bf_id")
    df_local = remap_with_rank_map(df_global, df_rank, allow_minus1=False, name="df_id")
    lp_local = remap_with_rank_map(lp_global, df_rank, allow_minus1=True, name="lp_id")
    ld_local = remap_with_rank_map(ld_global, df_rank, allow_minus1=True, name="ld_id")

    return bf_local, df_local, lp_local, ld_local


def write_full_stream_bin_fulltree(
    out_bin,
    jraw,
    uid,
    desc_uid,
    bf_id,
    df_id,
    lp_id,
    sub_id,
    ld_id,
    mass,
    x,
    v,
    r_hm,
    r_vir,
):
    """
    Write the A-SLOTH binary tree format.

    id field is 1-based record ID in file order.
    bf_id, df_id, ld_id, lp_id are expected to be subtree-local zero-based IDs.
    desc_id is rebuilt locally from desc_uid -> local record ID (1-based).
    """
    n = int(len(mass))
    rec_dtype = np.dtype([("I9", "<i4", 9), ("R9", "<f8", 9)])
    rec = np.empty(n, dtype=rec_dtype)

    rec_id = np.arange(1, n + 1, dtype=np.int32)

    uid_i64 = ensure_int64(uid)
    desc_i64 = ensure_int64(desc_uid)

    uid_to_id = {int(u): int(i) for u, i in zip(uid_i64, rec_id)}

    desc_id = np.full(n, -1, dtype=np.int32)
    for i in range(n):
        du = int(desc_i64[i])
        if du != -1 and du in uid_to_id:
            desc_id[i] = np.int32(uid_to_id[du])

    I = np.zeros((n, 9), dtype=np.int32)
    I[:, 0] = rec_id
    I[:, 1] = np.asarray(bf_id, dtype=np.int32)
    I[:, 2] = np.asarray(df_id, dtype=np.int32)
    I[:, 3] = desc_id
    I[:, 4] = 0
    I[:, 5] = np.asarray(jraw, dtype=np.int32)
    I[:, 6] = np.asarray(ld_id, dtype=np.int32)
    I[:, 7] = np.asarray(lp_id, dtype=np.int32)
    I[:, 8] = np.asarray(sub_id, dtype=np.int32)

    R = np.zeros((n, 9), dtype=np.float64)
    R[:, 0] = np.asarray(mass, dtype=np.float64)
    R[:, 1:4] = np.asarray(x, dtype=np.float64)
    R[:, 4:7] = np.asarray(v, dtype=np.float64)
    R[:, 7] = np.asarray(r_hm, dtype=np.float64)
    R[:, 8] = np.asarray(r_vir, dtype=np.float64)

    rec["I9"] = I
    rec["R9"] = R

    with open(out_bin, "wb") as f:
        np.array([n], dtype="<i4").tofile(f)
        rec.tofile(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_h5", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--mass_field", default="mass")
    ap.add_argument("--tree_start", type=int, default=0)
    ap.add_argument("--tree_stop", type=int, default=None,
                    help="stop before this index; default = all trees")
    args = ap.parse_args()

    os.makedirs(args.out_root, exist_ok=True)

    with h5py.File(args.in_h5, "r") as f:
        data = f["data"]
        idxg = f["index"]

        tstart = ensure_int64(idxg["tree_start_index"][()])
        tsize = ensure_int64(idxg["tree_size"][()])

        uid = ensure_int64(data["uid"][()])
        desc_uid = ensure_int64(data["desc_uid"][()])
        mass_all = ensure_float64(data[args.mass_field][()])

        bf_all = ensure_int64(data["Breadth_first_ID"][()])
        df_all = ensure_int64(data["Depth_first_ID"][()])
        lp_all = ensure_int64(data["Last_progenitor_depthfirst_ID"][()])
        ld_all = ensure_int64(data["Last_mainleaf_depthfirst_ID"][()])
        upid_all = ensure_int64(data["upid"][()])

        px = ensure_float64(data["position_x"][()])
        py = ensure_float64(data["position_y"][()])
        pz = ensure_float64(data["position_z"][()])
        vx = ensure_float64(data["velocity_x"][()])
        vy = ensure_float64(data["velocity_y"][()])
        vz = ensure_float64(data["velocity_z"][()])
        rvir = ensure_float64(data["virial_radius"][()])
        rhm = ensure_float64(data["scale_radius"][()])
        a_all = ensure_float64(data["scale_factor"][()])

        ntrees = len(tstart)
        stop = args.tree_stop if args.tree_stop is not None else ntrees

        manifest_path = os.path.join(args.out_root, "manifest.csv")
        with open(manifest_path, "w", newline="") as mf:
            writer = csv.writer(mf)
            writer.writerow([
                "tree_index", "start", "size", "final_uid", "final_mass",
                "nlev", "zmin", "zmax", "out_dir"
            ])

            for ti in range(args.tree_start, stop):
                s = int(tstart[ti])
                m = int(tsize[ti])
                sl = slice(s, s + m)

                uid_s = uid[sl]
                desc_s = desc_uid[sl]
                mass_s = mass_all[sl]

                bf_s_global = bf_all[sl]
                df_s_global = df_all[sl]
                lp_s_global = lp_all[sl]
                ld_s_global = ld_all[sl]

                upid_s = upid_all[sl]
                sub_s = np.where(upid_s == -1, -1, 0).astype(np.int32)

                x_s = np.column_stack([px[sl], py[sl], pz[sl]])
                v_s = np.column_stack([vx[sl], vy[sl], vz[sl]])
                rvir_s = rvir[sl]
                rhm_s = rhm[sl]
                a_s = a_all[sl]

                # Levels are local to the subtree
                lvl_internal = levels_from_desc_chain(uid_s, desc_s)
                nlev = int(lvl_internal.max())
                jraw = (nlev - lvl_internal).astype(np.int32)

                # Rebuild BF/DF/LP/LD locally inside this subtree
                bf_s_local, df_s_local, lp_s_local, ld_s_local = localize_tree_ids(
                    bf_s_global, df_s_global, lp_s_global, ld_s_global
                )

                # Keep file order in local BF order
                order = np.argsort(bf_s_local)

                uid_o = uid_s[order]
                desc_o = desc_s[order]
                mass_o = mass_s[order]

                bf_o = bf_s_local[order]
                df_o = df_s_local[order]
                lp_o = lp_s_local[order]
                ld_o = ld_s_local[order]

                sub_o = sub_s[order]
                x_o = x_s[order]
                v_o = v_s[order]
                rhm_o = rhm_s[order]
                rvir_o = rvir_s[order]
                jraw_o = jraw[order]

                out_dir = os.path.join(args.out_root, f"tree_{ti:04d}")
                os.makedirs(out_dir, exist_ok=True)

                out_bin = os.path.join(out_dir, "tree_reindexed_2type.bin")
                write_full_stream_bin_fulltree(
                    out_bin,
                    jraw_o,
                    uid_o,
                    desc_o,
                    bf_o,
                    df_o,
                    lp_o,
                    sub_o,
                    ld_o,
                    mass_o,
                    x_o,
                    v_o,
                    rhm_o,
                    rvir_o,
                )

                nlev_scales, zmin_tree, zmax_tree = write_scales_txt(
                    os.path.join(out_dir, "scales.txt"), a_s
                )

                if nlev_scales != nlev:
                    print(f"[WARN] tree {ti}: nlev from levels={nlev}, scales lines={nlev_scales}")

                final_uid, final_mass = final_halo_info(uid_s, desc_s, mass_s)

                with open(os.path.join(out_dir, "tree_info.txt"), "w") as fp:
                    fp.write(f"tree_index {ti}\n")
                    fp.write(f"start {s}\n")
                    fp.write(f"size {m}\n")
                    fp.write(f"final_uid {final_uid}\n")
                    fp.write(f"final_mass {final_mass:.8e}\n")
                    fp.write(f"nlev {nlev_scales}\n")
                    fp.write(f"zmin {zmin_tree:.8e}\n")
                    fp.write(f"zmax {zmax_tree:.8e}\n")

                writer.writerow([
                    ti, s, m, final_uid, f"{final_mass:.8e}",
                    nlev_scales, f"{zmin_tree:.8e}", f"{zmax_tree:.8e}", out_dir
                ])

                print(f"[OK] tree {ti:04d}: size={m}, final_mass={final_mass:.4e}, nlev={nlev_scales}")

    print(f"\n[OK] wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
