"""Separate common-rule and anchor-aware admission with continued diagnostics."""

import copy
from data_toolkit.synthetic.inherited_uv_contract import load_policy as thresholds
from tools.validation.inherited_uv_census_audit import audit_all_mesh
from data_toolkit.synthetic.xatlas_uv_orientation import check_anchors
from data_toolkit.synthetic.xatlas_uv_unwrap import load_policy


def geometry_audit(mesh):
    # Missing old UVs affect no geometry measurement in the continued audit.
    r = audit_all_mesh(mesh, thresholds())
    checks = {k: v for k, v in r["checks"].items() if k.startswith("GEO-")}
    failures = [k for k, v in checks.items() if v["status"] == "fail"]
    return dict(
        checks=checks,
        failures=failures,
        final_status="pass"
        if len(checks) == 6 and all(v["status"] == "pass" for v in checks.values())
        else "fail",
        num_geom_components=r.get("num_geom_components"),
        num_geom_components_all_edges=r.get("num_geom_components_all_edges"),
        num_faces=r.get("num_faces"),
    )


def audit_mesh(mesh, charts, arm, solver=None, cfg=None):
    cfg = cfg or load_policy()
    common = audit_all_mesh(mesh, thresholds())
    common["uv_policy"] = "xatlas_regenerated"
    common["filter_rule_version"] = cfg["version"]
    common["arm"] = arm
    result = dict(common=common, anchor_aware=None)
    if arm == "X3":
        aware = copy.deepcopy(common)
        anchors = (solver or {}).get("anchors")
        check = (
            check_anchors(mesh, charts, anchors, cfg)
            if anchors
            else dict(status="unknown", reason="missing_anchor_evidence")
        )
        aware["checks"].pop("ORI-3:disconnected_components", None)
        aware["failures"] = [
            x for x in aware["failures"] if x != "ORI-3:disconnected_components"
        ]
        aware["checks"]["ORI-3:anchor"] = dict(
            coverage="complete" if check["status"] != "unknown" else "unavailable",
            **check,
        )
        if check["status"] == "fail":
            aware["failures"].append("ORI-3:anchor")
        converged = bool(solver and solver.get("converged"))
        aware["checks"]["SOLVER:convergence"] = dict(
            status="pass" if converged else "fail", coverage="complete"
        )
        if not converged:
            aware["failures"].append("SOLVER:convergence")
        aware["final_status"] = (
            "pass"
            if not aware["failures"]
            and all(v["status"] == "pass" for v in aware["checks"].values())
            else "fail"
            if aware["failures"]
            else "pending"
        )
        result["anchor_aware"] = aware
    if arm == "X2" and not (solver or {}).get("converged"):
        common["checks"]["SOLVER:convergence"] = dict(
            status="fail", coverage="complete"
        )
        common["failures"].append("SOLVER:convergence")
        common["final_status"] = "fail"
    return result
