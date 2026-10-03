"""The paper's existing support-mean baseline, expressed as an external adapter."""

import numpy as np


def fit(base_view, support_view):
    if not np.isfinite(support_view.labels).all():
        raise ValueError("Support mean requires complete support labels")
    return {
        "attributes": support_view.attribute_ids,
        "mean": np.mean(np.asfortranarray(support_view.labels), axis=0),
    }


def predict(model, audio_path, attribute_ids):
    return [model["mean"][model["attributes"].index(a)] for a in attribute_ids]


def save(model, path):
    np.savez(path, attributes=np.asarray(model["attributes"]), mean=model["mean"])


def load(path):
    with np.load(path, allow_pickle=False) as model:
        return {
            "attributes": tuple(model["attributes"].astype(str)),
            "mean": model["mean"],
        }
