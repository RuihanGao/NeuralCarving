"""Fail-closed routing shared by strict exporters and downstream consumers."""

STRICT_POLICIES = ("inherited", "xatlas_regenerated", "xatlas_triplanar_baked")


def policy_for_glb(blob):
    from data_toolkit.synthetic.inherited_uv_glb import unpack, active_primitives
    from data_toolkit.synthetic.inherited_uv_contract import load_policy

    j, _ = unpack(blob)
    extras = [m.get("extras", {}) for m, _ in active_primitives(j)]
    policies = {e.get("uv_policy") for e in extras}
    if policies == {"inherited"}:
        return load_policy()
    if policies == {"xatlas_regenerated"}:
        from data_toolkit.synthetic.xatlas_uv_unwrap import load_policy as xpolicy

        cfg = xpolicy()
        if any(e.get("xatlas_context", {}).get("policy") != cfg for e in extras):
            raise ValueError("unknown/stale regenerated policy")
        return cfg
    if policies == {"xatlas_triplanar_baked"}:
        from data_toolkit.synthetic.triplanar_bake import load_policy as bpolicy
        cfg = bpolicy()
        if any(e.get("triplanar_context", {}).get("policy") != cfg for e in extras):
            raise ValueError("unknown/stale baked policy")
        return cfg
    raise ValueError("mixed, missing or unsupported strict policy")
