"""WP model artifact loading + batch prediction."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from .features import MASSEY_FEATURES, STATE_FEATURES, WpState, vector

_DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[3] / "artifacts" / "wp" / "v0"


class WpModel:
    """Loads the LightGBM boosters once; predicts single states or batches.

    variant selection: 'wp_massey' is used when the state carries a prior
    (offense_spread is not None) and the massey booster is loaded; otherwise
    'wp' (state-only). Mirrors nflfastR's wp / vegas_wp split.
    """

    def __init__(self, artifact_dir: Optional[Path] = None):
        import lightgbm as lgb
        d = Path(artifact_dir) if artifact_dir else _DEFAULT_ARTIFACT_DIR
        self.version = d.name
        self.wp = lgb.Booster(model_file=str(d / "wp.txt"))
        mp = d / "wp_massey.txt"
        self.wp_massey = lgb.Booster(model_file=str(mp)) if mp.exists() else None

    def _predict(self, rows: list[list], massey: bool) -> np.ndarray:
        booster = self.wp_massey if (massey and self.wp_massey is not None) else self.wp
        arr = np.array(rows, dtype=float)  # None -> nan
        return booster.predict(arr)

    def predict_batch(self, states: Iterable[WpState]) -> np.ndarray:
        """WP for each state. Splits into massey / state-only sub-batches so a
        mixed batch still uses the best variant per row."""
        states = list(states)
        out = np.empty(len(states))
        m_idx = [i for i, s in enumerate(states) if s.offense_spread is not None]
        s_idx = [i for i, s in enumerate(states) if s.offense_spread is None]
        if m_idx and self.wp_massey is not None:
            out[m_idx] = self._predict(
                [vector(states[i], MASSEY_FEATURES) for i in m_idx], massey=True)
        elif m_idx:
            s_idx = sorted(s_idx + m_idx)
        if s_idx:
            out[s_idx] = self._predict(
                [vector(states[i], STATE_FEATURES) for i in s_idx], massey=False)
        return np.clip(out, 0.001, 0.999)

    def predict(self, state: WpState) -> float:
        return float(self.predict_batch([state])[0])

    @property
    def served_by(self) -> str:
        return f"refiner-models-{self.version}"
