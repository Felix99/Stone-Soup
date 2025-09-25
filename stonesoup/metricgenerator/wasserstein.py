import numpy as np
from scipy.linalg import cholesky
from itertools import chain, groupby
from .base import MetricGenerator
from ..base import Property
from ..types.state import State, StateMutableSequence
from ..types.metric import SingleTimeMetric, TimeRangeMetric
from ..types.time import TimeRange


def wasserstein_bures_distance(X: np.ndarray, Y: np.ndarray) -> float:
    """Bures–Wasserstein W2 distance between SPD matrices X and Y.

    d_BW^2(X,Y) = tr(X) + tr(Y) - 2 * tr( (X^{1/2} Y X^{1/2})^{1/2} )
    """
    # Symmetrise (numeric safety)
    X = 0.5 * (X + X.T)
    Y = 0.5 * (Y + Y.T)
    # Cholesky square-roots (raises if not PD)
    Xh = cholesky(X, lower=False)
    Mh = cholesky(Xh @ Y @ Xh.T, lower=False)
    d2 = float(np.trace(X) + np.trace(Y) - 2.0 * np.trace(Mh))
    return float(np.sqrt(max(d2, 0.0)))


class WassersteinBuresMetric(MetricGenerator):
    """Compute Bures–Wasserstein distances between *extent matrices* over time.

    This metric pairs (assigns) measured states to truth states at each
    timestamp to minimise the sum of pairwise **Bures–Wasserstein**
    distances between their *shape/extent* matrices. The per-timestamp metric
    returned is the **average matched distance plus a penalty for unmatched
    items**.

    Assumptions
    -----------
    - Each state to be compared carries an extent matrix in ``state.shape_matrix``
      (e.g. a :class:`~.RandomMatrixState` or similar).
    - Distances are computed only between extent matrices; kinematics are not
      used here.

    Attributes
    ----------
    penalty : float
        Penalty added **per unmatched state** when the two sets have different
        cardinalities. Use ``np.inf`` to enforce equal cardinality (default).
    generator_name : str
        Identifier for MetricManager lookup.
    tracks_key : str
        Key under which the set of measured/track states is stored.
    truths_key : str
        Key under which the set of truth states is stored.
    """

    penalty: float = Property(
        doc="Penalty per unmatched element when cardinalities differ. "
            "Use np.inf to enforce equal cardinality.",
        default=np.inf,
    )
    generator_name: str = Property(
        doc="Unique identifier for MetricManager lookup",
        default="wasserstein_bures_generator",
    )
    tracks_key: str = Property(
        doc="Key to access set of track states in MetricManager",
        default="tracks",
    )
    truths_key: str = Property(
        doc="Key to access set of ground truths in MetricManager",
        default="groundtruth_paths",
    )

    # ---- MetricGenerator interface -----------------------------------------

    def compute_metric(self, manager):
        """Compute metric(s) using states stored in the MetricManager."""
        return self.compute_over_time(
            *self._extract_states(manager.states_sets[self.tracks_key], True),
            *self._extract_states(manager.states_sets[self.truths_key], True),
        )

    # ---- Helpers ------------------------------------------------------------

    @staticmethod
    def _extract_states(obj_with_states, return_ids=False):
        """Extract a flat list of states (and optional ids) from inputs."""
        state_list = StateMutableSequence()
        ids = []
        for i, element in enumerate(list(obj_with_states)):
            if isinstance(element, StateMutableSequence) and not isinstance(element, State):
                states = list(element.last_timestamp_generator())
                state_list.extend(states)
                ids.extend([i] * len(states))
            elif isinstance(element, State):
                state_list.append(element)
                ids.append(i)
            else:
                raise ValueError(f"{element!r} has no state extraction method")
        return (state_list, ids) if return_ids else state_list

    # ---- Core over-time computation ----------------------------------------

    def compute_over_time(self, measured_states, measured_state_ids, truth_states, truth_state_ids):
        """Compute Wasserstein (Bures) metric at each timestamp."""
        # Collect and order by timestamp
        meas_ts = np.fromiter((s.timestamp for s in measured_states), dtype="O")
        truth_ts = np.fromiter((s.timestamp for s in truth_states), dtype="O")
        meas_order = np.argsort(meas_ts); truth_order = np.argsort(truth_ts)

        meas_ts = meas_ts[meas_order]
        truth_ts = truth_ts[truth_order]
        meas_points = np.array(measured_states, dtype="O")[meas_order]
        truth_points = np.array(truth_states, dtype="O")[truth_order]

        # Group by timestamp (like in GOSPA)
        truth_iter = iter(groupby(range(len(truth_points)), truth_ts.__getitem__))
        meas_iter = iter(groupby(range(len(meas_points)), meas_ts.__getitem__))

        next_truth = next(truth_iter, None)
        next_meas = next(meas_iter, None)
        metrics = []

        while next_truth is not None or next_meas is not None:
            timestamp = min(g[0] for g in [next_truth, next_meas] if g is not None)

            truth_idxs = np.fromiter(next_truth[1], dtype=int) if (next_truth and timestamp == next_truth[0]) else np.array([], dtype=int)
            if next_truth and timestamp == next_truth[0]:
                next_truth = next(truth_iter, None)

            meas_idxs = np.fromiter(next_meas[1], dtype=int) if (next_meas and timestamp == next_meas[0]) else np.array([], dtype=int)
            if next_meas and timestamp == next_meas[0]:
                next_meas = next(meas_iter, None)

            truth_set = truth_points[truth_idxs].tolist()
            meas_set = meas_points[meas_idxs].tolist()

            metric_value = self._compute_wasserstein_for_timestamp(meas_set, truth_set)
            metrics.append(SingleTimeMetric(
                title="Wasserstein (Bures) extent distance",
                value=metric_value,
                timestamp=timestamp,
                generator=self,
            ))

        # Collapse to single-time or build time range metric
        if len(metrics) == 1:
            return metrics[0]
        else:
            start = min(
                (meas_ts[0] if len(meas_ts) else None),
                (truth_ts[0] if len(truth_ts) else None)
            )
            end = max(
                (meas_ts[-1] if len(meas_ts) else None),
                (truth_ts[-1] if len(truth_ts) else None)
            )
            return TimeRangeMetric(
                title="Wasserstein (Bures) extent distances",
                value=metrics,
                time_range=TimeRange(start=start, end=end),
                generator=self,
            )

    # ---- Per-timestamp assignment + distance -------------------------------

    def _compute_wasserstein_for_timestamp(self, measured_states, truth_states) -> float:
        """Assign measured to truth and return average matched distance plus penalties."""
        m, n = len(measured_states), len(truth_states)

        if m == 0 and n == 0:
            return 0.0
        if (m == 0 or n == 0) and not np.isfinite(self.penalty):
            # No way to compare if enforcing equal cardinality
            return float("inf")

        # Build cost matrix (truth x measured)
        cost = np.zeros((n, m), dtype=float)
        for i, ts in enumerate(truth_states):
            Xi = getattr(ts, "shape_matrix", None)
            if Xi is None:
                raise AttributeError("State missing 'shape_matrix' for Wasserstein metric.")
            for j, ms in enumerate(measured_states):
                Yj = getattr(ms, "shape_matrix", None)
                if Yj is None:
                    raise AttributeError("State missing 'shape_matrix' for Wasserstein metric.")
                cost[i, j] = wasserstein_bures_distance(Xi, Yj)

        # Solve assignment (Hungarian). If sets are unequal, pad with penalties.
        if n == m:
            from scipy.optimize import linear_sum_assignment
            r, c = linear_sum_assignment(cost)
            matched = cost[r, c].mean() if len(r) else 0.0
            return float(matched)

        # Pad to square with penalty
        k = max(m, n)
        padded = np.full((k, k), self.penalty, dtype=float)
        padded[:n, :m] = cost

        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(padded)
        total = padded[r, c].sum()
        # Average over number of *truth* items (could also choose k)
        denom = max(1, n)
        return float(total / denom)
