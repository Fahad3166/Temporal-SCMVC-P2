"""Small deterministic checks without datasets or checkpoints."""
import numpy as np
from threadpoolctl import threadpool_limits
from adaptive_fusion import mix, select, unit, WEIGHTS


def check():
    rng = np.random.default_rng(42)
    h, s = [unit(rng.normal(size=(150, d))) for d in (20, 45)]
    for a in WEIGHTS:
        x = mix(h, s, a)
        np.testing.assert_allclose(x @ x.T, a*(h @ h.T)+(1-a)*(s @ s.T), atol=1e-6)
    np.testing.assert_array_equal(mix(h, s, .5), unit(np.concatenate([h,s], 1)))
    np.testing.assert_array_equal(mix(h, s, 0), s)
    np.testing.assert_array_equal(mix(h, s, 1), h)
    with threadpool_limits(limits=1):
        chosen, scores = select(h, s, 3, 42)
        assert (chosen, scores) == select(h, s, 3, 42)
        assert chosen == max(WEIGHTS, key=lambda a: np.mean(scores[a]))
        try:
            select(h, s[:-1], 3, 42)
        except ValueError:
            pass
        else:
            raise AssertionError("Unpaired inputs accepted")
    print("PASS: distance weights, endpoints, equal fusion and repeatable selection")


if __name__ == "__main__":
    check()
