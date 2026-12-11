"""The non-AI baseline: a hand-written rule list built from acoustic intuition.

No labels are used anywhere in this file. The only thing computed from data is a
set of low/high cut-offs (tertiles) of a few feature columns on the *training*
audio, so the rules adapt to the scale of our features without learning which
instrument is which. The rules themselves were written once, from general
knowledge of how instruments sound, and were not tuned on results.
"""
from __future__ import annotations

import numpy as np

from features import FEATURE_NAMES

_COL = {n: i for i, n in enumerate(FEATURE_NAMES)}


class RuleBasedClassifier:
    """If-then rules on a handful of interpretable features."""

    def fit(self, X: np.ndarray):
        """Compute tertile cut-offs (label-free) from unlabeled feature rows."""
        self.cuts_ = {}
        for name in ["centroid_mean", "bandwidth_mean", "flatness_mean", "flux_mean", "zcr_mean", "low_ratio_mean"]:
            col = X[:, _COL[name]]
            self.cuts_[name] = (np.percentile(col, 33.3), np.percentile(col, 66.7))
        return self

    def _band(self, X, name):
        lo, hi = self.cuts_[name]
        v = X[:, _COL[name]]
        return v <= lo, v >= hi  # (is_low, is_high)

    def predict(self, X: np.ndarray) -> np.ndarray:
        c_lo, c_hi = self._band(X, "centroid_mean")
        bw_lo, bw_hi = self._band(X, "bandwidth_mean")
        fl_lo, fl_hi = self._band(X, "flatness_mean")
        fx_lo, fx_hi = self._band(X, "flux_mean")
        z_lo, z_hi = self._band(X, "zcr_mean")
        lo_lo, lo_hi = self._band(X, "low_ratio_mean")

        from data import INST_INDEX as I

        pred = np.full(len(X), I["voi"])  # default: the most common thing in mixed music is a voice
        done = np.zeros(len(X), dtype=bool)

        def rule(mask, label):
            nonlocal pred, done
            m = mask & ~done
            pred[m] = I[label]
            done |= m

        rule(c_lo & fx_lo, "org")               # dark + very steady spectrum -> organ drone
        rule(c_lo & lo_hi, "cel")               # dark with lots of bass energy -> cello
        rule(c_lo & fx_hi, "pia")               # dark with sharp note onsets -> piano
        rule(c_lo, "gac")                       # other dark, warm sounds -> acoustic guitar
        rule(fl_hi & z_hi, "gel")               # noisy broadband sound (distortion) -> electric guitar
        rule(c_hi & bw_lo, "flu")               # bright but narrow, breathy -> flute
        rule(c_hi & bw_hi, "tru")               # bright and wide, brassy -> trumpet
        rule(c_hi & fx_lo, "vio")               # bright and sustained -> violin
        rule(~c_lo & ~c_hi & fx_lo, "cla")      # mid-brightness, steady -> clarinet
        rule(~c_lo & ~c_hi & fx_hi, "sax")      # mid-brightness, lively -> saxophone
        return pred
