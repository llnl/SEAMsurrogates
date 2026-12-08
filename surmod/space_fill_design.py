import numpy as np


def _scale_to_bounds(x_unit: np.ndarray, bounds_low, bounds_high) -> np.ndarray:
    """
    Scale unit-hypercube points to the specified lower and upper bounds.

    Args:
        x_unit: Points defined in the unit hypercube.
        bounds_low: Lower bound for each dimension.
        bounds_high: Upper bound for each dimension.

    Returns:
        Points transformed from the unit hypercube to the specified bounds.
    """
    bounds_low = np.asarray(bounds_low, dtype=float)
    bounds_high = np.asarray(bounds_high, dtype=float)
    return bounds_low + x_unit * (bounds_high - bounds_low)


def _lhd_permutation_matrix(
    n_samples: int, dim: int, rng: np.random.Generator
) -> np.ndarray:
    """
    Generate a Latin hypercube permutation matrix.

    Args:
        n_samples: Number of samples, or rows, to generate.
        dim: Number of dimensions, or columns, in the matrix.
        rng: NumPy random number generator used to create permutations.

    Returns:
        An integer array of shape ``(n_samples, dim)`` where each column
        contains a permutation of the integers from 0 to ``n_samples - 1``.
    """
    return np.column_stack([rng.permutation(n_samples) for _ in range(dim)])


def _perm_to_unit_lhd(
    perm: np.ndarray,
    jitter: bool = False,
    rng: np.random.Generator | None = None,
    offsets: np.ndarray | None = None,
) -> np.ndarray:
    """
    Convert a Latin hypercube permutation matrix to unit-hypercube samples.

    Args:
        perm: Permutation matrix of shape ``(n_samples, dim)``.
        jitter: Whether to randomly jitter points within each Latin
            hypercube interval. If ``False``, interval midpoints are used.
            Ignored when ``offsets`` is given.
        rng: Optional random number generator used when jittering. If omitted,
            a default generator is created. Ignored when ``offsets`` is given.
        offsets: Optional positions within each interval, in ``[0, 1]``, with
            the same shape as ``perm``. Passing the same offsets for different
            permutations makes the result depend only on the permutation.

    Returns:
        An array of shape ``(n_samples, dim)`` containing samples in the
        unit hypercube.
    """
    n_samples, dim = perm.shape

    if offsets is not None:
        u = offsets
    elif jitter:
        if rng is None:
            rng = np.random.default_rng()
        u = rng.uniform(size=(n_samples, dim))
    else:
        u = np.full((n_samples, dim), 0.5)

    return (perm + u) / n_samples


def _pairwise_distances(x: np.ndarray) -> np.ndarray:
    """
    Compute Euclidean distances between all unique pairs of points.

    Args:
        x: Array of points with shape ``(n_samples, n_dimensions)``.

    Returns:
        One-dimensional array containing the pairwise distances.
    """
    diff = x[:, None, :] - x[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    iu = np.triu_indices(x.shape[0], k=1)
    return np.sqrt(dist2[iu])


def phi_p_criterion(x: np.ndarray, p: float = 50) -> float:
    """
    Compute the DiceDesign-style phi-p space-filling criterion.

    Lower values indicate better space-filling designs. As ``p`` approaches
    infinity, minimizing this criterion approaches maximin optimization.

    Args:
        x: Design points with shape ``(n_samples, n_dimensions)``.
        p: Exponent controlling the emphasis on small pairwise distances.

    Returns:
        The scalar phi-p criterion value.
    """
    dists = _pairwise_distances(x)
    dists = np.clip(dists, 1e-15, None)
    return float(np.sum(dists ** (-p)) ** (1.0 / p))


def mindist_criterion(x: np.ndarray) -> float:
    """
    Compute the minimum pairwise Euclidean distance between design points.

    Larger values indicate better space-filling designs.

    Args:
        x: Design points with shape ``(n_samples, n_dimensions)``.

    Returns:
        The smallest Euclidean distance between any two distinct points, or
        ``inf`` if there are fewer than two points.
    """
    dists = _pairwise_distances(x)
    if dists.size == 0:
        return float("inf")
    return float(np.min(dists))


def _temperature(profile: str, T0: float, c: float, iteration: int, it: int) -> float:
    """
    Compute the simulated annealing temperature for a given iteration.

    Supports geometric cooling, which scales the initial temperature by
    ``c**iteration``, and linear cooling, which decreases to zero over the
    total number of iterations.

    Args:
        profile: Cooling schedule, either ``"GEOM"`` or ``"LINEAR"``.
        T0: Initial temperature.
        c: Geometric cooling factor.
        iteration: Current iteration number.
        it: Total number of iterations.

    Returns:
        The temperature for the specified iteration.

    Raises:
        ValueError: If ``profile`` is not ``"GEOM"`` or ``"LINEAR"``.
    """
    profile = profile.upper()

    if profile == "GEOM":
        return T0 * (c**iteration)

    if profile == "LINEAR":
        frac = max(0.0, 1.0 - iteration / max(it, 1))
        return T0 * frac

    raise ValueError("profile must be 'GEOM' or 'LINEAR'")


def maximin_sa_lhd(
    bounds_low,
    bounds_high,
    n_samples: int,
    seed: int = 42,
    T0: float = 10.0,
    c: float = 0.95,
    it: int = 2000,
    p: float = 50,
    profile: str = "GEOM",
    jitter: bool = False,
    return_history: bool = False,
):
    """
    Optimize a Latin hypercube design using simulated annealing.

    The optimization operates on the permutation structure of a Latin
    hypercube and minimizes the phi-p space-filling criterion. Candidate
    designs are generated by swapping two entries within a randomly selected
    dimension and are accepted according to a simulated annealing schedule.

    Args:
        bounds_low: Lower bounds for each design dimension.
        bounds_high: Upper bounds for each design dimension.
        n_samples: Number of design points to generate.
        seed: Random seed for reproducibility.
        T0: Initial annealing temperature.
        c: Geometric cooling factor.
        it: Number of simulated annealing iterations.
        p: Exponent used by the phi-p criterion.
        profile: Cooling schedule, either ``"GEOM"`` or ``"LINEAR"``.
        jitter: Whether to randomly jitter points within Latin hypercube
            intervals.
        return_history: If ``True``, return the optimized design and
            optimization diagnostics. Otherwise, return only the design.

    Returns:
        Either the optimized design scaled to the specified bounds, or, with
        ``return_history=True``, a dictionary with the keys ``design``,
        ``initial_design``, the annealing parameters (``T0``, ``c``, ``it``, ``p``,
        ``profile``), the per-iteration histories ``crit_values``,
        ``temp_values`` and ``proba_values``, and the final quality metrics
        ``phi_p_best`` and ``mindist_best``.
    """
    rng = np.random.default_rng(seed)
    bounds_low = np.asarray(bounds_low, dtype=float)
    bounds_high = np.asarray(bounds_high, dtype=float)
    dim = len(bounds_low)

    perm = _lhd_permutation_matrix(n_samples, dim, rng)

    # Draw the position of each point within its interval once. Every candidate
    # then uses the same offsets, so a design's score depends only on its
    # permutation and the design that is returned is the one that was scored.
    if jitter:
        offsets = rng.uniform(size=(n_samples, dim))
    else:
        offsets = np.full((n_samples, dim), 0.5)

    x_unit = _perm_to_unit_lhd(perm, offsets=offsets)
    initial_unit = x_unit.copy()
    current_phi = phi_p_criterion(x_unit, p=p)

    best_perm = perm.copy()
    best_phi = current_phi

    crit_values = [current_phi]
    temp_values = []
    proba_values = []

    # With fewer than two points there is nothing to swap, so skip the annealing.
    n_iterations = it if n_samples >= 2 else 0

    for k in range(n_iterations):
        temp = max(_temperature(profile, T0, c, k, it), 1e-12)
        temp_values.append(temp)

        cand_perm = perm.copy()

        col = rng.integers(dim)
        i, j = rng.choice(n_samples, size=2, replace=False)
        cand_perm[i, col], cand_perm[j, col] = cand_perm[j, col], cand_perm[i, col]

        cand_unit = _perm_to_unit_lhd(cand_perm, offsets=offsets)
        cand_phi = phi_p_criterion(cand_unit, p=p)

        delta = cand_phi - current_phi
        accepted = False
        accept_prob = 0.0

        if delta <= 0:
            accepted = True
            accept_prob = 1.0
        else:
            accept_prob = float(np.exp(-delta / temp))
            if rng.uniform() < accept_prob:
                accepted = True

        proba_values.append(accept_prob)

        if accepted:
            perm = cand_perm
            current_phi = cand_phi

            if cand_phi < best_phi:
                best_phi = cand_phi
                best_perm = cand_perm.copy()

        crit_values.append(current_phi)

    best_unit = _perm_to_unit_lhd(best_perm, offsets=offsets)
    best_design = _scale_to_bounds(best_unit, bounds_low, bounds_high)

    result = {
        "design": best_design,
        "initial_design": _scale_to_bounds(initial_unit, bounds_low, bounds_high),
        "T0": T0,
        "c": c,
        "it": it,
        "p": p,
        "profile": profile,
        "crit_values": np.asarray(crit_values, dtype=float),
        "temp_values": np.asarray(temp_values, dtype=float),
        "proba_values": np.asarray(proba_values, dtype=float),
        "phi_p_best": float(best_phi),
        "mindist_best": mindist_criterion(best_unit),
    }

    if return_history:
        return result
    return best_design


def generate_initial_design(
    bounds_low,
    bounds_high,
    n_samples: int,
    seed: int = 42,
    method: str = "random",
    **kwargs,
):
    """
    Generate an initial design using the selected sampling method.

    Supported methods include uniform random sampling, Latin hypercube
    sampling, and simulated-annealing-optimized maximin Latin hypercube
    sampling.

    Args:
        bounds_low: Lower bound for each dimension.
        bounds_high: Upper bound for each dimension.
        n_samples: Number of design points to generate.
        seed: Random seed for reproducibility.
        method: Design method, one of ``"random"``, ``"lhd"``,
            ``"latin_hypercube"``, or ``"maximin_lhd"``.
        **kwargs: Additional options passed to the selected method, such as
            ``jitter`` for Latin hypercube designs or simulated annealing
            parameters for ``"maximin_lhd"``. ``return_history`` is not
            supported here; call ``maximin_sa_lhd`` directly to get the
            annealing diagnostics.

    Returns:
        The generated design array of shape ``(n_samples, n_dimensions)``.

    Raises:
        ValueError: If ``method`` is not supported, if the bounds are not
            one-dimensional sequences of equal length, or if
            ``return_history`` is requested.
    """
    method = method.lower()

    bounds_low = np.asarray(bounds_low, dtype=float)
    bounds_high = np.asarray(bounds_high, dtype=float)
    if bounds_low.ndim != 1 or bounds_low.shape != bounds_high.shape:
        raise ValueError(
            "bounds_low and bounds_high must be one-dimensional sequences of the "
            f"same length, got shapes {bounds_low.shape} and {bounds_high.shape}."
        )

    if kwargs.get("return_history"):
        raise ValueError(
            "generate_initial_design always returns an array; call maximin_sa_lhd "
            "directly with return_history=True to get the annealing diagnostics."
        )
    kwargs.pop("return_history", None)

    if method == "random":
        rng = np.random.default_rng(seed)
        return rng.uniform(bounds_low, bounds_high, size=(n_samples, len(bounds_low)))

    if method in {"lhd", "latin_hypercube"}:
        rng = np.random.default_rng(seed)
        dim = len(bounds_low)
        perm = np.column_stack([rng.permutation(n_samples) for _ in range(dim)])
        x_unit = _perm_to_unit_lhd(perm, jitter=kwargs.get("jitter", False), rng=rng)
        return _scale_to_bounds(x_unit, bounds_low, bounds_high)

    if method in {"maximin_lhd"}:
        return maximin_sa_lhd(
            bounds_low=bounds_low,
            bounds_high=bounds_high,
            n_samples=n_samples,
            seed=seed,
            **kwargs,
        )

    raise ValueError(f"Unknown method: {method}")
