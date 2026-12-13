"""pool_rejects — always-on exclusions for the TexVerse training / eval pools.

Rejects live here rather than in a per-run flag for the same reason
`tools/eval/eval_ledger.EXCLUDED_UIDS` does: an exclusion that has to be passed
on the command line can be re-admitted by forgetting a flag, which makes the
pool a property of whoever launched the job instead of a property of the pool.
Every entry carries the measurement that justified it, so a later reader can
re-check the verdict instead of trusting the list.

Nothing is ever deleted from a registry or an index CSV — a row stays, and this
predicate is what drops it, so indices never renumber.

    from data_toolkit import pool_rejects
    kept, dropped = pool_rejects.filter_uids(uids)
"""
from __future__ import annotations

#: uid -> why it is excluded. Keys are full 32-character TexVerse uids.
POOL_REJECTS: dict[str, str] = {
    # WS1 Phase 4k, 2026-08-20. The one asset of 379 that the strip-animations
    # re-dump never brought into agreement with its GLB's default node pose:
    # sorted-extent delta 9.65e-02 (down from 6.51e-01 under force-REST, but the
    # gate is 1e-3 and the other 378 clear it). 61 of 10041 vertices (0.6%) land
    # somewhere else under Blender's bone reconstruction, concentrated in
    # `FrontForeLeg.L_016` / `FrontForeLeg.R_020`; drop those 61 and the extents
    # match exactly. So the dump's pose is wrong for a small, real part of the
    # mesh, which is exactly the defect the pose gate exists to catch -- and a
    # partly-mis-posed asset would train the texture stage on a normal map baked
    # in the wrong frame for those faces.
    "0068c71aec6e4d0c8a549633742ff3c3":
        "pose residual: sorted-extent delta 9.65e-02 vs the GLB (gate 1e-3); "
        "61/10041 verts mis-posed by Blender's bone reconstruction, dominated by "
        "FrontForeLeg.L_016 / FrontForeLeg.R_020",
    # WS1 Phase 4k TODO 1c, 2026-08-20. The COLOR_0 class.
    # `tools/experiments/normal_debug/screen_vertex_color.py` over all 5792
    # TexVerse-1K GLBs (logs/ws1_phase4/vertex_color_screen.csv) returns 56
    # `reject` and 9 `pass_white`, and those 65 uids are EXACTLY the 65 with no
    # entry in `pbr_dumps/` -- every other one of the 5727 dumped cleanly. Each
    # of these carries a `COLOR_0` vertex-colour attribute that Blender's glTF
    # importer wires into base colour as `Image Texture -> Mix(MULTIPLY) <-
    # Color Attribute`, and `dump_pbr.try_extract_factor` supports a `Mix` with
    # exactly one input linked, so the dump aborts with "Material is not
    # supported". It cannot do better: the dump stores per-material images and
    # scalar factors with no per-vertex channel, so a modulating COLOR_0 has no
    # representation, and silently dropping it would corrupt the base colour
    # rather than merely lose detail -- four of these multiply base colour by
    # BLACK on at least one primitive. `pass_white` assets are NOT here:
    # `data_toolkit/blender_script/vertex_color.py` bypasses a mix whose vertex
    # colours are white to within one 1/255 step, which recovers `a596ccd5`.
    # `max_dev` is the largest deviation from white, `frac_nonwhite` the
    # fraction of vertices off white, `min_mean` the darkest primitive's mean.
    "021725a6304b43e99c208b8026abc284":
        "COLOR_0 vertex colours modulate base colour: 5/41 prims, max_dev "
        "1.000, frac_nonwhite 1.000, min_mean 0.000",
    "0ac7fea275b04fae9dd1e7aca420b233":
        "COLOR_0 vertex colours modulate base colour: 2/5 prims, max_dev "
        "0.910, frac_nonwhite 0.905, min_mean 0.259",
    "12d805e8c3174de881c442437127f04b":
        "COLOR_0 vertex colours modulate base colour: 3/3 prims, max_dev "
        "1.000, frac_nonwhite 0.174, min_mean 0.333",
    "143bf8087cac498bb8e99c21b961e972":
        "COLOR_0 vertex colours modulate base colour: 1/37 prims, max_dev "
        "1.000, frac_nonwhite 1.000, min_mean 0.000",
    "17b7759fde3b486fbd26ce3d11adb326":
        "COLOR_0 vertex colours modulate base colour: 2/2 prims, max_dev "
        "1.000, frac_nonwhite 1.000, min_mean 0.000",
    "186cc54fa6dd43338d898453d9119faf":
        "COLOR_0 vertex colours modulate base colour: 1/31 prims, max_dev "
        "1.000, frac_nonwhite 1.000, min_mean 0.143",
    "1cb525a5b4484adf917765d11a39a367":
        "COLOR_0 vertex colours modulate base colour: 1/1 prims, max_dev "
        "1.000, frac_nonwhite 0.161, min_mean 0.906",
    "1ce255405bf44f58b5874cacaf280d35":
        "COLOR_0 vertex colours modulate base colour: 2/2 prims, max_dev "
        "1.000, frac_nonwhite 0.024, min_mean 0.545",
    "2b933717fd6d46eda98451785591dd1f":
        "COLOR_0 vertex colours modulate base colour: 3/201 prims, max_dev "
        "0.035, frac_nonwhite 1.000, min_mean 0.988",
    "2ca61acac2444d2190e01fe24b33b7a7":
        "COLOR_0 vertex colours modulate base colour: 1/2 prims, max_dev "
        "1.000, frac_nonwhite 1.000, min_mean 0.001",
    "35f59a4843bc4c478e5087a2cd40cda7":
        "COLOR_0 vertex colours modulate base colour: 3/3 prims, max_dev "
        "1.000, frac_nonwhite 0.962, min_mean 0.000",
    "3c788919019a4bb7a8454c1f666fcfeb":
        "COLOR_0 vertex colours modulate base colour: 12/16 prims, max_dev "
        "1.000, frac_nonwhite 1.000, min_mean 0.270",
    "3e9d331d13ce4839a02dad163e95b575":
        "COLOR_0 vertex colours modulate base colour: 3/3 prims, max_dev "
        "0.541, frac_nonwhite 0.181, min_mean 0.709",
    "48c473f6b6cf42cf8d7c16c9d18ff765":
        "COLOR_0 vertex colours modulate base colour: 10/10 prims, max_dev "
        "1.000, frac_nonwhite 0.010, min_mean 0.000",
    "49e219dfcea549eea0244e793e53d08a":
        "COLOR_0 vertex colours modulate base colour: 2/5 prims, max_dev "
        "1.000, frac_nonwhite 1.000, min_mean 0.594",
    "4f6ef69c6180410da634c2bf668502d2":
        "COLOR_0 vertex colours modulate base colour: 1/7 prims, max_dev "
        "0.624, frac_nonwhite 1.000, min_mean 0.523",
    "58e552a0755f4a53b6d2f76deb5a3a69":
        "COLOR_0 vertex colours modulate base colour: 2/2 prims, max_dev "
        "0.800, frac_nonwhite 1.000, min_mean 0.229",
    "5ebfd8ca36244c48939e8ef765b4c45e":
        "COLOR_0 vertex colours modulate base colour: 1/4 prims, max_dev "
        "0.969, frac_nonwhite 0.051, min_mean 0.967",
    "5ee59cb6d2124c859dadb573099dbb0e":
        "COLOR_0 vertex colours modulate base colour: 1/1 prims, max_dev "
        "0.008, frac_nonwhite 0.097, min_mean 0.996",
    "654c44ea9b3d4dd38604157b9b34aa12":
        "COLOR_0 vertex colours modulate base colour: 13/29 prims, max_dev "
        "0.012, frac_nonwhite 0.000, min_mean 1.000",
    "69316a2869c94c9ab5a3735c990478ac":
        "COLOR_0 vertex colours modulate base colour: 2/31 prims, max_dev "
        "1.000, frac_nonwhite 0.024, min_mean 0.922",
    "74d02f44a5224aafafda965ae5af0879":
        "COLOR_0 vertex colours modulate base colour: 2/118 prims, max_dev "
        "1.000, frac_nonwhite 1.000, min_mean 0.333",
    "75706f2cfde74e41a2c89c0f5a152021":
        "COLOR_0 vertex colours modulate base colour: 3/201 prims, max_dev "
        "0.035, frac_nonwhite 1.000, min_mean 0.988",
    "7b5a3f6427764e93a48bec38d97a3419":
        "COLOR_0 vertex colours modulate base colour: 1/1 prims, max_dev "
        "0.898, frac_nonwhite 1.000, min_mean 0.590",
    "7f8d3d52f89a43c2b956a73fc07ddba3":
        "COLOR_0 vertex colours modulate base colour: 3/3 prims, max_dev "
        "0.541, frac_nonwhite 0.181, min_mean 0.709",
    "823978bc268840689f55a8cc35e19bea":
        "COLOR_0 vertex colours modulate base colour: 1/3 prims, max_dev "
        "0.008, frac_nonwhite 0.001, min_mean 1.000",
    "843246e38f7641cb91985e8a35281677":
        "COLOR_0 vertex colours modulate base colour: 4/17 prims, max_dev "
        "1.000, frac_nonwhite 0.192, min_mean 0.552",
    "898b693163f84116ac73c17144f8c0d1":
        "COLOR_0 vertex colours modulate base colour: 29/37 prims, max_dev "
        "0.498, frac_nonwhite 0.988, min_mean 0.557",
    "8ab31e00df854e55aea66c9c87ea2b14":
        "COLOR_0 vertex colours modulate base colour: 9/14 prims, max_dev "
        "0.486, frac_nonwhite 0.191, min_mean 0.514",
    "8d10b6c0caeb4006abd510085657ef67":
        "COLOR_0 vertex colours modulate base colour: 17/21 prims, max_dev "
        "1.000, frac_nonwhite 0.844, min_mean 0.151",
    "9845d271e2a645a18d77f595407165db":
        "COLOR_0 vertex colours modulate base colour: 3/3 prims, max_dev "
        "0.333, frac_nonwhite 0.999, min_mean 0.667",
    "9853a92090694eff9951f4c9e9ac54a9":
        "COLOR_0 vertex colours modulate base colour: 1/1 prims, max_dev "
        "0.286, frac_nonwhite 1.000, min_mean 0.756",
    "986e2bbfb76d47cc9dbc1d57346ccecd":
        "COLOR_0 vertex colours modulate base colour: 2/27 prims, max_dev "
        "1.000, frac_nonwhite 1.000, min_mean 0.000",
    "989eec2c11b44f739d4ebfc1b821d794":
        "COLOR_0 vertex colours modulate base colour: 2/2 prims, max_dev "
        "0.800, frac_nonwhite 1.000, min_mean 0.229",
    "a1baf46364134dccaa7f557618cf0b52":
        "COLOR_0 vertex colours modulate base colour: 3/3 prims, max_dev "
        "1.000, frac_nonwhite 0.045, min_mean 0.972",
    "a2e59c7f90834f87a5597a84710c2313":
        "COLOR_0 vertex colours modulate base colour: 2/2 prims, max_dev "
        "1.000, frac_nonwhite 0.003, min_mean 0.996",
    "a38603c82522445e935d12885608cfd4":
        "COLOR_0 vertex colours modulate base colour: 3/3 prims, max_dev "
        "1.000, frac_nonwhite 0.080, min_mean 0.551",
    "a55d5eb3c9d94840a14c53d9c85b95a2":
        "COLOR_0 vertex colours modulate base colour: 2/2 prims, max_dev "
        "1.000, frac_nonwhite 1.000, min_mean 0.000",
    "a8b7a2b14c7544ddb338a081be74d49a":
        "COLOR_0 vertex colours modulate base colour: 14/25 prims, max_dev "
        "0.812, frac_nonwhite 0.003, min_mean 0.191",
    "b0862c14e5ff4c669fae697e90ad1dc9":
        "COLOR_0 vertex colours modulate base colour: 1/1 prims, max_dev "
        "0.024, frac_nonwhite 0.002, min_mean 1.000",
    "b124919b7bc3470c82daeef72823f941":
        "COLOR_0 vertex colours modulate base colour: 2/2 prims, max_dev "
        "0.800, frac_nonwhite 1.000, min_mean 0.229",
    "bb89dfa7ec13478e85645497dfeafdcd":
        "COLOR_0 vertex colours modulate base colour: 1/1 prims, max_dev "
        "0.498, frac_nonwhite 1.000, min_mean 0.502",
    "bc20a6049b5a4544b60183a01b351b63":
        "COLOR_0 vertex colours modulate base colour: 5/5 prims, max_dev "
        "1.000, frac_nonwhite 0.009, min_mean 0.988",
    "bfeabeb5adff45b79d3b3b543bb673d0":
        "COLOR_0 vertex colours modulate base colour: 4/4 prims, max_dev "
        "1.000, frac_nonwhite 1.000, min_mean 0.402",
    "c02574159df849a8b8bd46050e7df549":
        "COLOR_0 vertex colours modulate base colour: 2/2 prims, max_dev "
        "1.000, frac_nonwhite 0.082, min_mean 0.974",
    "c8a755d2614c48699adc5f89ada13110":
        "COLOR_0 vertex colours modulate base colour: 9/17 prims, max_dev "
        "0.953, frac_nonwhite 0.916, min_mean 0.175",
    "d037558f2c4647a7a4fff1875f677579":
        "COLOR_0 vertex colours modulate base colour: 2/3 prims, max_dev "
        "0.686, frac_nonwhite 1.000, min_mean 0.461",
    "d3e83265d68e4d10a8f4c96c0694df48":
        "COLOR_0 vertex colours modulate base colour: 1/1 prims, max_dev "
        "0.482, frac_nonwhite 0.215, min_mean 0.955",
    "d64117eae4b24df2a9556a081966d016":
        "COLOR_0 vertex colours modulate base colour: 155/155 prims, max_dev "
        "1.000, frac_nonwhite 0.006, min_mean 0.831",
    "d815825d9b8e401480cc867f938861b3":
        "COLOR_0 vertex colours modulate base colour: 2/118 prims, max_dev "
        "1.000, frac_nonwhite 1.000, min_mean 0.333",
    "dc4a53a679414dc2942d643d35658213":
        "COLOR_0 vertex colours modulate base colour: 2/9 prims, max_dev "
        "0.875, frac_nonwhite 1.000, min_mean 0.575",
    "e93566386d8b4fc6aea438663da9cad2":
        "COLOR_0 vertex colours modulate base colour: 3/3 prims, max_dev "
        "1.000, frac_nonwhite 0.962, min_mean 0.000",
    "ea0dedc314b74347b41c78f6d3c2efa3":
        "COLOR_0 vertex colours modulate base colour: 17/17 prims, max_dev "
        "0.525, frac_nonwhite 0.004, min_mean 0.986",
    "ee4d894fa6654c9498e0358a3d991d75":
        "COLOR_0 vertex colours modulate base colour: 3/3 prims, max_dev "
        "1.000, frac_nonwhite 0.132, min_mean 0.358",
    "f1a475ae40d04666b08a4bc02fff0cae":
        "COLOR_0 vertex colours modulate base colour: 1/8 prims, max_dev "
        "0.996, frac_nonwhite 1.000, min_mean 0.064",
    "f2ee52353d5f4425a5858ef1626d946e":
        "COLOR_0 vertex colours modulate base colour: 4/4 prims, max_dev "
        "1.000, frac_nonwhite 0.000, min_mean 1.000",
    # WS36 (joint WS3+WS6 re-dump), 2026-08-22. The extreme tail of the third UV
    # bug -- off-tile destination UVs. `scan_offtile_uv.py` puts this asset at a
    # worst overshoot of 1450.77 tiles with 139656 of 139656 faces of its one
    # remapped material outside the unit tile, i.e. the whole material is
    # addressed through glTF's REPEAT wrap rather than the [0,1] atlas the remap
    # writes into. `_wrap_faces` therefore has to shift and resample across
    # ~1450 tiles' worth of destination space, and `dump_pbr.py` hit
    # `TimeoutExpired` at exactly 1800.1 s on two independent rounds (3 and 6).
    # Because that limit was a hardcoded constant, "needs longer" and "cannot be
    # dumped" produced identical status records, so the timeout was made a CLI
    # flag and a 10800 s retry was launched as job 44224877. That retry was
    # CANCELLED at 17 minutes when the asset was excluded by decision (user,
    # 2026-08-22) -- no 10800 s failure was ever observed, and this entry does
    # not claim one. Re-admitting the asset means re-running that retry, not
    # re-reading this note.
    "f5de4cae3c304e78b3b5b2dea0a2e195":
        "WS36 off-tile remap does not complete: worst overshoot 1450.77 tiles, "
        "139656/139656 faces off-tile in 1 remapped material; dump_pbr.py "
        "TimeoutExpired at 1800.1 s on rounds 3 and 6, 10800 s retry cancelled "
        "on exclusion rather than observed to fail",
    # Degenerate source UVs, 2026-08-22 (user decision). `scan_degenerate_uv.py`
    # measures per-material UV triangle area in tile units and calls a triangle
    # collapsed below 1e-12, i.e. too small to address one texel of a 4k atlas.
    # These assets carry UV islands collapsed to a point in the SOURCE GLB: the
    # same scan over the shipped `TexVerse_filtered/pbr_dumps`, untouched by any
    # WS36 work, reproduces every number below to four decimals. So this is not
    # WS36 damage and not a repair -- it is a property of the asset that has been
    # training all along, which is why excluding it is a pool decision rather
    # than part of the WS36 fix.
    #
    # The cut is `degenerate_face_frac >= 0.20`, which selects the first six.
    # `8c1f7e48` is included on a separate criterion -- 8 of its 15 materials are
    # fully collapsed -- even though face-weighting puts it at 6.9%, because mat
    # 11 alone carries 946392 of its 1113986 faces and is clean. The highest
    # degeneracy left in the pool is `f3cb18c6` at 0.1163; `test_pool_rejects.py`
    # names it so the threshold cannot drift silently.
    #
    # Note the several entries with 0 FULLY collapsed materials but a large
    # degenerate face share: their materials are partly collapsed, below the
    # 0.999 per-material threshold, so a material-count view of this defect
    # would have missed them entirely.
    "f2cb8e314f7940f793c2de82d072f715":
        "degenerate UV islands in the source GLB: degenerate_face_frac 0.8943 "
        "of 324799 faces, 4/8 materials fully collapsed, worst mat 2; identical "
        "to four decimals in the shipped TexVerse_filtered dumps",
    "9af2124aaa5a410dbf10efb916427dda":
        "degenerate UV islands in the source GLB: degenerate_face_frac 0.7675 "
        "of 196330 faces, 0/5 materials fully collapsed (partial collapse), "
        "worst mat 2; identical to four decimals in the shipped "
        "TexVerse_filtered dumps",
    "0477bcb588b44a51b424ea8642da515b":
        "degenerate UV islands in the source GLB: degenerate_face_frac 0.7349 "
        "of 1664766 faces, 3/24 materials fully collapsed, worst mat 2; "
        "identical to four decimals in the shipped TexVerse_filtered dumps",
    "afa6c6b06f4d4432a4b38ca976079ec9":
        "degenerate UV islands in the source GLB: degenerate_face_frac 0.4724 "
        "of 413585 faces, 4/16 materials fully collapsed, worst mat 0; "
        "identical to four decimals in the shipped TexVerse_filtered dumps",
    "1dcd7eb05beb4453ade0a682f35b5e61":
        "degenerate UV islands in the source GLB: degenerate_face_frac 0.3318 "
        "of 494756 faces, 2/21 materials fully collapsed, worst mat 0; "
        "identical to four decimals in the shipped TexVerse_filtered dumps",
    "ecb49a0931dd4951ac816587f47f218f":
        "degenerate UV islands in the source GLB: degenerate_face_frac 0.2299 "
        "of 696 faces, 0/3 materials fully collapsed (partial collapse), worst "
        "mat 0; identical to four decimals in the shipped TexVerse_filtered dumps",
    "8c1f7e482d4b4a6d9a5ae53e7d342648":
        "degenerate UV islands in the source GLB: 8/15 materials fully "
        "collapsed, worst mat 0; degenerate_face_frac only 0.0707 of 1113986 "
        "faces because mat 11 alone carries 946392 clean faces; identical to "
        "four decimals in the shipped TexVerse_filtered dumps",
    # WS4 mirror-transform, 2026-08-25 (user decision). `scan_mirrored_transforms.py`
    # flags 88 of 5792 TexVerse assets as carrying at least one node whose
    # transform has a negative determinant. Only the six with EVERY mesh node
    # mirrored (`frac_mirrored == 1.0`) separate from the controls:
    # `mirror_orientation_table.md` puts them at a 165.5 deg median flip angle
    # against a 9.1 deg control median, while the ten partial mirrors sit at
    # 12.2 deg -- inside the control range. Partial mirrors are therefore NOT
    # rejected here; the class is not a defect, the full mirror is.
    #
    # Three of the six were already dropped by the 2026-08-23 pool gate
    # (`566f1db3`, `29808080` as `normal_inverted`; `7992f49c` as `high_tilt`).
    # The three below were ADMITTED, because the gate measures `ws_vs_geo` on the
    # frame-fixed re-bake and reads them clean there (8.0 / 10.1 / 14.4 deg).
    # That disagreement is not resolved: the frame fix may genuinely repair a
    # mirrored asset's baked normal, or `ws_vs_geo` -- which compares the baked
    # normal against the geometric normal of the same texel -- may simply be
    # blind to a defect where BOTH are flipped together. Excluding three assets
    # costs 0.06% of the pool and does not require resolving it; re-admitting
    # them does, and the visual evidence for that call is the four-pane
    # (GT / bake_stock / bake_fixed / bake_mirrorfix) viewer at
    # `mesh_webviewer/ws4_mirror_88/`, worst-first, these three on page 1.
    "327709ad4fb84207bfc38d388a946163":
        "WS4 mirror transform: 1/1 mesh nodes mirrored (100%), 100% of faces "
        "flipped at 172.3 deg median in the stock-kernel voxel field; admitted "
        "by the 2026-08-23 gate at ws_vs_geo median 10.1 deg -- excluded on the "
        "unreconciled disagreement, not on a gate failure",
    "a95059a2f2f0418580bd6f1a27a5fe14":
        "WS4 mirror transform: 1/1 mesh nodes mirrored (100%), 97.8% of faces "
        "flipped at 172.5 deg median in the stock-kernel voxel field; admitted "
        "by the 2026-08-23 gate at ws_vs_geo median 8.0 deg -- excluded on the "
        "unreconciled disagreement, not on a gate failure",
    "4269b97a679f40da91da28a69a7c9f45":
        "WS4 mirror transform: 2/2 mesh nodes mirrored (100%), 99.9% of faces "
        "flipped at 164.7 deg median in the stock-kernel voxel field; admitted "
        "by the 2026-08-23 gate at ws_vs_geo median 14.4 deg -- excluded on the "
        "unreconciled disagreement, not on a gate failure",
}


def is_rejected(uid: str) -> bool:
    return uid in POOL_REJECTS


def filter_uids(uids):
    """Split `uids` into (kept, [(uid, reason), ...]), preserving input order."""
    kept, dropped = [], []
    for uid in uids:
        if uid in POOL_REJECTS:
            dropped.append((uid, POOL_REJECTS[uid]))
        else:
            kept.append(uid)
    return kept, dropped


def filter_metadata(metadata):
    """Drop rejected uids from a metadata DataFrame.

    Returns `(kept, n_dropped)`. The training datasets filter a DataFrame, not a
    uid list, so this is the entry point that makes an exclusion apply to
    training rather than only to the viewers and eval selection.

    Accepts the frame either indexed by uid or still carrying `sha256` as a
    column: `StandardDatasetBase.__init__` loads one root style each way.
    """
    if "sha256" in metadata.columns:
        keys = metadata["sha256"]
    else:
        keys = metadata.index.to_series()
    mask = ~keys.isin(POOL_REJECTS).to_numpy()
    return metadata[mask], int((~mask).sum())
