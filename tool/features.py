"""Masked Reader-v3 inputs. Sampling and inference are deliberately separate."""
import numpy as np


def robust(tile, observed, policy="depth"):
    """Return float32 features (D,H,W) and the mask on which to report scores.

    The zero here is a neutral feature after normalization. It is not a measured
    attenuation. Missing raw values can be NaN and have no influence on fitting.
    """
    raw = np.asarray(tile)
    good = np.asarray(observed, dtype=bool)
    if raw.ndim != 3 or raw.shape != good.shape or not raw.size:
        raise ValueError("expected two same-size nonempty D,H,W arrays")
    if policy not in ("depth", "ray"):
        raise ValueError("policy must be depth or ray")
    good = good & np.isfinite(raw)
    valid = good.all(axis=0)
    if policy == "ray":
        good = np.broadcast_to(valid, raw.shape)
    out = np.zeros(raw.shape, np.float32)
    if good.any():
        values = raw[good].astype(np.float32)
        std = float(values.std())
        lo, hi = np.percentile(values, [1., 99.])
        np.clip(values, float(lo), float(hi), out=values)
        median = float(np.median(values))
        scale = next(x for x in (1.4826 * float(np.median(np.abs(values - median))),
                                 std, float(hi - lo) / 2, 1.) if x >= 1e-6 and np.isfinite(x))
        values -= median
        values /= scale
        if not np.isfinite(values).all():
            raise ValueError("feature normalization overflow")
        out[good] = values
    return out, valid


def predict(tile, observed, infer_normalized, policy="depth"):
    """Call a model accepting one normalized D,H,W tile. Return H,W with NaN gaps."""
    features, valid = robust(tile, observed, policy)
    if not valid.any():
        return np.full(valid.shape, np.nan, np.float32)
    scores = np.asarray(infer_normalized(features), dtype=np.float32)
    if scores.shape != valid.shape or not np.isfinite(scores[valid]).all():
        raise ValueError("incompatible model output")
    return np.where(valid, scores, np.nan)

