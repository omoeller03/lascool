import numpy as np
import pytest

from lascool import Ion, Transition, Laser, LaserIonInteraction
from lascool.ensemble import simulate_ensemble
from lascool import ensemble_scans
from lascool.ensemble_scans import scan_ensemble_detuning


@pytest.fixture
def interaction():
    ion = Ion(
        name="Test ion",
        mass_kg=40 * 1.66053906660e-27,
        charge_state=1,
    )

    transition = Transition(
        name="Test transition",
        energy_eV=1000.0,
        linewidth_eV=0.1,
        saturation_intensity=1e4,
    )

    beta = 0.5
    gamma = 1.0 / np.sqrt(1.0 - beta**2)

    # Counter-propagating laser, resonant for beta = 0.5.
    laser_energy = transition.energy_eV / (gamma * (1.0 + beta))

    laser = Laser(
        name="Test laser",
        energy_eV=laser_energy,
        intensity=1e4,
        direction=(0.0, 0.0, -1.0),
    )

    return LaserIonInteraction(
        ion=ion,
        transition=transition,
        laser=laser,
    )


def test_ensemble_reproducibility(interaction):
    kwargs = dict(
        interaction=interaction,
        beta_mean=0.5,
        beta_sigma=1e-4,
        n_ions=5,
        duration=1e-8,
        n_points=5,
        seed=42,
    )

    result_a = simulate_ensemble(**kwargs)
    result_b = simulate_ensemble(**kwargs)

    assert np.array_equal(result_a.beta_initial, result_b.beta_initial)
    assert np.allclose(result_a.beta, result_b.beta)
    assert np.allclose(result_a.photon_count, result_b.photon_count)


def test_ensemble_shapes_and_finite_values(interaction):
    result = simulate_ensemble(
        interaction=interaction,
        beta_mean=0.5,
        beta_sigma=1e-4,
        n_ions=5,
        duration=1e-8,
        n_points=5,
        seed=42,
    )

    assert result.beta.shape == (5, 5)
    assert result.beta_initial.shape == (5,)
    assert result.photon_count.shape == (5,)
    assert result.time.shape == (5,)

    assert np.all(np.isfinite(result.beta))
    assert np.all(np.isfinite(result.beta_initial))
    assert np.all(np.isfinite(result.photon_count))

    assert np.all(np.abs(result.beta) < 1.0)


def test_ensemble_initial_distribution(interaction):
    result = simulate_ensemble(
        interaction=interaction,
        beta_mean=0.5,
        beta_sigma=1e-4,
        n_ions=10,
        duration=1e-8,
        n_points=5,
        seed=123,
    )

    assert np.allclose(result.beta[:, 0], result.beta_initial)
    assert result.mean_beta[0] == pytest.approx(
        np.mean(result.beta_initial)
    )
    assert result.sigma_beta[0] == pytest.approx(
        np.std(result.beta_initial)
    )


def test_ensemble_accepts_fixed_initial_distribution(interaction):
    beta_initial = np.array([0.4999, 0.5, 0.5001])

    result = simulate_ensemble(
        interaction=interaction,
        beta_mean=0.5,
        beta_sigma=1e-4,
        n_ions=3,
        duration=1e-8,
        n_points=5,
        beta_initial=beta_initial,
    )

    assert np.array_equal(result.beta_initial, beta_initial)
    assert np.allclose(result.beta[:, 0], beta_initial)


@pytest.mark.parametrize(
    "beta_initial",
    [
        np.array([0.5, 0.5]),
        np.array([0.5, 1.0, 0.5]),
        np.array([0.5, np.nan, 0.5]),
    ],
)
def test_ensemble_rejects_invalid_initial_distribution(
    interaction,
    beta_initial,
):
    with pytest.raises(ValueError):
        simulate_ensemble(
            interaction=interaction,
            beta_mean=0.5,
            beta_sigma=1e-4,
            n_ions=3,
            duration=1e-8,
            n_points=5,
            beta_initial=beta_initial,
        )


def test_ensemble_rejects_invalid_parameters(interaction):
    with pytest.raises(ValueError):
        simulate_ensemble(
            interaction, 0.5, -1e-4, 5, 1e-8
        )

    with pytest.raises(ValueError):
        simulate_ensemble(
            interaction, 0.5, 1e-4, 0, 1e-8
        )

    with pytest.raises(ValueError):
        simulate_ensemble(
            interaction, 0.5, 1e-4, 5, np.nan
        )


def test_detuning_scan_uses_same_initial_ensemble(
    interaction,
    monkeypatch,
):
    original_simulate_ensemble = ensemble_scans.simulate_ensemble
    initial_samples = []

    def recording_simulate_ensemble(*args, **kwargs):
        initial_samples.append(kwargs["beta_initial"].copy())
        return original_simulate_ensemble(*args, **kwargs)

    monkeypatch.setattr(
        ensemble_scans,
        "simulate_ensemble",
        recording_simulate_ensemble,
    )

    result = scan_ensemble_detuning(
        interaction=interaction,
        beta_mean=0.5,
        beta_sigma=1e-4,
        n_ions=5,
        detuning_range=(-0.01, 0.01),
        n_detunings=3,
        duration=1e-8,
        n_points=5,
        seed=42,
    )

    assert len(initial_samples) == 3

    for sample in initial_samples[1:]:
        assert np.array_equal(sample, initial_samples[0])

    assert result.final_mean_beta.shape == (3,)
    assert result.final_sigma_beta.shape == (3,)
    assert result.mean_photon_count.shape == (3,)
    assert result.detunings_eV.shape == (3,)

    assert np.all(np.isfinite(result.final_mean_beta))
    assert np.all(np.isfinite(result.final_sigma_beta))
    assert np.all(np.isfinite(result.mean_photon_count))


def test_detuning_scan_reproducibility(interaction):
    kwargs = dict(
        interaction=interaction,
        beta_mean=0.5,
        beta_sigma=1e-4,
        n_ions=5,
        detuning_range=(-0.01, 0.01),
        n_detunings=3,
        duration=1e-8,
        n_points=5,
        seed=42,
    )

    result_a = scan_ensemble_detuning(**kwargs)
    result_b = scan_ensemble_detuning(**kwargs)

    assert np.allclose(result_a.final_mean_beta, result_b.final_mean_beta)
    assert np.allclose(result_a.final_sigma_beta, result_b.final_sigma_beta)
    assert np.allclose(result_a.mean_photon_count, result_b.mean_photon_count)


def test_detuning_scan_rejects_invalid_range(interaction):
    with pytest.raises(ValueError):
        scan_ensemble_detuning(
            interaction=interaction,
            beta_mean=0.5,
            beta_sigma=1e-4,
            n_ions=5,
            detuning_range=(0.1, -0.1),
            n_detunings=3,
            duration=1e-8,
            n_points=5,
        )
