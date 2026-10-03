"""Explicit missing-audio policies; support sampling is label blind."""

import numpy as np
from .protocol import digest


def resolve_supports(
    manifest, available_ids, test_ids, policy="original", train_ids=None, seed=20261002
):
    available = set(available_ids)
    cells = manifest["cells"]
    missing = sorted(set(test_ids) - available)
    incomplete = [c for c in cells if not set(c["track_ids"]) <= available]
    for c in cells:
        if (
            int(c["budget"]) <= 0
            or len(c["track_ids"]) != int(c["budget"])
            or len(set(c["track_ids"])) != len(c["track_ids"])
        ):
            raise ValueError(
                "Every support cell must contain exactly K unique recordings"
            )
    identities = [
        (c["scenario_id"], int(c["budget"]), str(c["draw_id"])) for c in cells
    ]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate support cells")
    if policy == "original":
        if missing or incomplete:
            raise ValueError(
                f"Original protocol unavailable: {len(missing)} test recordings, {len(incomplete)} incomplete support cells"
            )
        chosen, cohort, variant = cells, list(test_ids), "original"
    elif policy == "partial":
        chosen = [c for c in cells if c not in incomplete]
        cohort = [i for i in test_ids if i in available]
        variant = "partial-" + digest({"test": cohort, "cells": chosen})[:12]
    elif policy == "resampled":
        if train_ids is None:
            raise ValueError("Resampling requires canonical training IDs")
        pool = sorted(set(train_ids) & available)
        budgets = sorted({int(c["budget"]) for c in cells})
        scenarios = sorted({c["scenario_id"] for c in cells})
        if not budgets or len(pool) < max(budgets):
            raise ValueError(
                "Available training pool cannot satisfy largest support budget"
            )
        chosen = []
        for draw in range(8):
            sampled = np.random.default_rng(seed + draw).permutation(pool).tolist()
            for budget in budgets:
                for scenario in scenarios:
                    chosen.append(
                        {
                            "scenario_id": scenario,
                            "budget": budget,
                            "draw_id": str(draw),
                            "track_ids": sampled[:budget],
                        }
                    )
        cohort = [i for i in test_ids if i in available]
        variant = (
            "resampled-"
            + digest({"seed": seed, "pool": pool, "test": cohort, "cells": chosen})[:12]
        )
    else:
        raise ValueError("Policy must be original, partial, or resampled")
    result = {
        "variant": variant,
        "policy": policy,
        "cells": chosen,
        "test_ids": cohort,
        "missing_test_ids": missing,
        "incomplete_cells": [
            {k: c[k] for k in ("scenario_id", "budget", "draw_id")} for c in incomplete
        ],
        "cohort_hash": digest(cohort),
        "support_hash": digest(chosen),
    }
    if policy == "resampled":
        result.update(
            seed=seed, eligible_pool_hash=digest(pool), eligible_pool_size=len(pool)
        )
    return result
