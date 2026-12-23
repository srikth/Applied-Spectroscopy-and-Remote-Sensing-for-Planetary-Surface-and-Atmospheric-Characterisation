
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

RNG = np.random.default_rng(11)
wl = np.linspace(0.8, 2.6, 450)                 # um


def bands(*items):
    """Sum of Gaussian bands given as (centre, width, depth)."""
    return sum(d * np.exp(-0.5 * ((wl - c) / w) ** 2) for c, w, d in items)


# surface endmember reflectances
SURFACE = {
    "olivine":  0.45 * (1 - bands((1.05, 0.17, 0.55))),
    "pyroxene": 0.35 * (1 - bands((0.93, 0.08, 0.45), (1.95, 0.22, 0.35))),
    "clay":     0.55 * (1 - bands((1.41, 0.03, 0.20), (1.91, 0.05, 0.35), (2.21, 0.03, 0.25))),
    "dust":     0.20 + 0.04 * (wl - 0.8),
}
# gas optical depth per unit column amount
GAS = {
    "CO2": bands((1.44, 0.020, 0.35), (1.60, 0.025, 0.15), (2.01, 0.040, 1.2)),
    "H2O": bands((1.14, 0.020, 0.15), (1.38, 0.035, 0.9), (1.87, 0.040, 0.8)),
    "CH4": bands((1.67, 0.025, 0.4), (2.32, 0.060, 0.8)),
}
S = np.array(list(SURFACE.values()))
G = np.array(list(GAS.values()))
NAMES = list(SURFACE) + list(GAS)

TRUE_FRAC = np.array([0.30, 0.25, 0.15, 0.30])
TRUE_GAS = np.array([1.00, 0.30, 0.10])
AIRMASS = 2.2                                    # sun-to-surface + surface-to-sensor


def forward(p):
    """p = 4 surface weights followed by 3 gas columns."""
    frac = p[:4] / p[:4].sum()                   # fractions add to 1
    return (frac @ S) * np.exp(-AIRMASS * (p[4:] @ G))


def retrieve(obs, sigma):
    start = np.r_[np.full(4, 0.25), np.full(3, 0.2)]
    fit = least_squares(lambda p: (forward(p) - obs) / sigma, start,
                        bounds=(0, [1] * 4 + [5] * 3))

    def physical(p):
        return np.r_[p[:4] / p[:4].sum(), p[4:]]

    # propagate the covariance to normalised fractions
    cov = np.linalg.pinv(fit.jac.T @ fit.jac)
    eps = 1e-6
    T = np.array([(physical(fit.x + eps * e) - physical(fit.x)) / eps
                  for e in np.eye(7)]).T
    err = np.sqrt(np.diag(T @ cov @ T.T))
    chi2 = np.sum(fit.fun ** 2) / (obs.size - 6)
    return physical(fit.x), err, chi2, forward(fit.x)


def main():
    truth = np.r_[TRUE_FRAC, TRUE_GAS]
    clean = forward(truth)

    snr = 100
    sigma = clean.mean() / snr
    obs = clean + RNG.normal(0, sigma, wl.size)
    est, err, chi2, model = retrieve(obs, sigma)

    print(f"SNR {snr}, reduced chi-square {chi2:.2f}")
    for n, t, e, s in zip(NAMES, truth, est, err):
        print(f"{n:9s} true {t:.3f}   retrieved {e:.3f} +/- {s:.3f}")

    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for name, spec in SURFACE.items():
        ax[0, 0].plot(wl, spec, label=name)
    ax[0, 0].set(title="Surface endmembers", ylabel="reflectance")
    for name, tau in GAS.items():
        ax[0, 1].plot(wl, np.exp(-AIRMASS * TRUE_GAS[list(GAS).index(name)] * tau), label=name)
    ax[0, 1].set(title="Gas transmission", ylabel="transmission")
    ax[1, 0].plot(wl, obs, ".", ms=2, label="observed")
    ax[1, 0].plot(wl, model, "k", lw=1, label="fit")
    ax[1, 0].set(title="Retrieval", ylabel="reflectance")
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.set_xlabel("wavelength (um)")
        a.legend()

    snrs = [20, 40, 80, 160, 320]
    errors = []
    for s in snrs:
        sg = clean.mean() / s
        runs = [retrieve(clean + RNG.normal(0, sg, wl.size), sg)[0] - truth for _ in range(30)]
        errors.append(np.sqrt(np.mean(np.square(runs), axis=0)))
    for i, name in enumerate(NAMES):
        ax[1, 1].loglog(snrs, np.array(errors)[:, i], "o-", label=name)
    ax[1, 1].set(title="Retrieval error vs SNR", xlabel="SNR", ylabel="rms error")
    ax[1, 1].legend(ncol=2)

    plt.tight_layout()
    plt.savefig("spectroscopy_results.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
