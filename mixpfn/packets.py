"""Load standardized support/query packets and reconstruct ordered raw spectra."""
import numpy as np


def arrays(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def with_raw(data, mean, scale):
    return dict(data, raw=(data["X"].astype("float64") * scale + mean).astype("float32"))


def load_packets(support, query, scalers):
    r = arrays(support)
    q = arrays(query)
    return validate_packets(r, q, arrays(scalers))


def load_episode(path):
    """Read the combined input format used by the paper archive."""
    z = arrays(path)
    r = dict(X=z["support_x"], Y=z["support_y"], groups=z["support_groups"],
             row_ids=np.arange(1, len(z["support_x"]) + 1), target_names=z["target_names"])
    q = dict(X=z["query_x"], groups=z["query_groups"],
             row_ids=-np.arange(1, len(z["query_x"]) + 1), target_names=z["target_names"])
    scalers = dict(outer_mean=z["mean"], outer_scale=z["scale"], wavelength_nm=z["wavelength_nm"])
    return validate_packets(r, q, scalers)


def validate_packets(r, q, s):
    mean = np.asarray(s["outer_mean"], dtype="float64")
    scale = np.asarray(s["outer_scale"], dtype="float64")
    if mean.ndim != 1 or scale.shape != mean.shape or np.any(scale <= 0):
        raise ValueError("Expected one valid affine scaler per wavelength")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("Non-finite scaler")
    if "Y" in q:
        raise ValueError("Query packet must contain features only")
    for packet in (r, q):
        x = packet["X"]
        if x.ndim != 2 or x.shape[1] != mean.size or not len(x) or not np.isfinite(x).all():
            raise ValueError("Invalid input spectra")
        for key in ("row_ids", "groups"):
            if packet[key].shape != (len(x),):
                raise ValueError(f"One {key} value is required per spectrum")
        if len(np.unique(packet["row_ids"])) != len(x):
            raise ValueError("Repeated input row IDs")
    if len(r["X"]) < 2 or set(r["groups"]) & set(q["groups"]) or set(r["row_ids"]) & set(q["row_ids"]):
        raise ValueError("Support and query must contain disjoint samples and source groups")
    if r["Y"].shape != (len(r["X"]), len(r["target_names"])) or not np.isfinite(r["Y"]).all():
        raise ValueError("Misaligned or invalid support labels")
    if not np.array_equal(r["target_names"], q["target_names"]):
        raise ValueError("Support and query target names must match")
    return with_raw(r, mean, scale), with_raw(q, mean, scale), mean, scale, s.get("wavelength_nm")
