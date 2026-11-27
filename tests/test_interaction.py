import numpy as np
import pytest

from lascool import Ion, Transition, Laser, LaserIonInteraction
from lascool.physics import C


@pytest.fixture
def ion():
    return Ion(
        name="Test ion",
        mass_kg=40 * 1.66053906660e-27,
        charge_state=1,
    )


@pytest.fixture
def transition():
    return Transition(
        name="Test transition",
        energy_eV=1000.0,
        linewidth_eV=0.1,
        saturation_intensity=1e4,
    )


def make_interaction(ion, transition, direction, intensity=100.0):
    laser = Laser(
        name="Test laser",
        energy_eV=1000.0,
        intensity=intensity,
        direction=direction,
    )

    return LaserIonInteraction(
        ion=ion,
        transition=transition,
        laser=laser,
    )


def test_stationary_ion_force_direction(ion, transition):
    interaction = make_interaction(
        ion, transition, direction=(0.0, 0.0, 1.0)
    )

    force = interaction.radiation_force_lab(np.zeros(3))

    assert force[2] > 0
    assert np.isclose(force[0], 0.0)
    assert np.isclose(force[1], 0.0)


def test_counter_propagating_laser_slows_ion(ion, transition):
    interaction = make_interaction(
        ion, transition, direction=(0.0, 0.0, -1.0)
    )

    beta = np.array([0.0, 0.0, 0.5])
    force = interaction.radiation_force_lab(beta)

    assert force[2] < 0


def test_zero_intensity_produces_zero_force(ion, transition):
    interaction = make_interaction(
        ion, transition, direction=(0.0, 0.0, -1.0),
        intensity=0.0,
    )

    force = interaction.radiation_force_lab(
        np.array([0.0, 0.0, 0.5])
    )

    assert np.allclose(force, 0.0)


def test_zero_intensity_produces_zero_acceleration(ion, transition):
    interaction = make_interaction(
        ion, transition, direction=(0.0, 0.0, -1.0),
        intensity=0.0,
    )

    acceleration = interaction.acceleration_lab(
        np.array([0.0, 0.0, 0.5])
    )

    assert np.allclose(acceleration, 0.0)


def test_resonance_condition(ion, transition):
    beta = np.array([0.0, 0.0, 0.5])
    gamma = 1.0 / np.sqrt(1.0 - 0.5**2)

    laser_energy = transition.energy_eV / (gamma * (1.0 + 0.5))

    laser = Laser(
        name="Resonant laser",
        energy_eV=laser_energy,
        intensity=100.0,
        direction=(0.0, 0.0, -1.0),
    )

    interaction = LaserIonInteraction(ion, transition, laser)

    rest_energy = interaction.laser_energy_rest_eV(beta)

    assert rest_energy == pytest.approx(transition.energy_eV)


def test_beta_derivative_zero_without_laser(ion, transition):
    interaction = make_interaction(
        ion, transition, direction=(0.0, 0.0, -1.0),
        intensity=0.0,
    )

    beta_derivative = interaction.beta_derivative_lab(
        np.array([0.0, 0.0, 0.5])
    )

    assert np.allclose(beta_derivative, 0.0)



def test_energy_balance_on_resonance(ion, transition):
    beta = np.array([0.0, 0.0, 0.5])

    gamma = 1.0 / np.sqrt(1.0 - np.dot(beta, beta))

    # Laser energy chosen such that the ion sees the
    # transition energy in its rest frame.
    laser_energy = transition.energy_eV / (gamma * (1.0 + 0.5))

    laser = Laser(
        name="Resonant laser",
        energy_eV=laser_energy,
        intensity=100.0,
        direction=(0.0, 0.0, -1.0),
    )

    interaction = LaserIonInteraction(ion, transition, laser)

    force = interaction.radiation_force_lab(beta)

    rate_lab = interaction.scattering_rate_lab(beta)

    # Net photon energy transferred to the ion per unit time.
    photon_energy_rate = rate_lab * (
        laser_energy - gamma * transition.energy_eV
    ) * 1.602176634e-19

    # Mechanical power transferred to the ion.
    velocity = C * beta
    mechanical_power = np.dot(velocity, force)

    assert mechanical_power == pytest.approx(
        photon_energy_rate,
        rel=1e-10,
        abs=1e-20,
    )


def test_scattering_rate_zero_at_zero_intensity(ion, transition):
    interaction = make_interaction(
        ion,
        transition,
        direction=(0.0, 0.0, -1.0),
        intensity=0.0,
    )

    rate = interaction.scattering_rate_rest(np.zeros(3))

    assert rate == pytest.approx(0.0)


def test_scattering_rate_on_resonance(ion, transition):
    # Stationary ion and resonant laser.
    laser = Laser(
        name="Resonant laser",
        energy_eV=transition.energy_eV,
        intensity=transition.saturation_intensity,
        direction=(0.0, 0.0, -1.0),
    )

    interaction = LaserIonInteraction(ion, transition, laser)

    rate = interaction.scattering_rate_rest(np.zeros(3))

    # For s = 1 and zero detuning:
    # R = Gamma / 4.
    expected_rate = transition.decay_rate / 4.0

    assert rate == pytest.approx(expected_rate)


def test_scattering_rate_saturation_limit(ion, transition):
    laser = Laser(
        name="Strong resonant laser",
        energy_eV=transition.energy_eV,
        intensity=1e8 * transition.saturation_intensity,
        direction=(0.0, 0.0, -1.0),
    )

    interaction = LaserIonInteraction(ion, transition, laser)

    rate = interaction.scattering_rate_rest(np.zeros(3))

    # At very high saturation, the rate approaches Gamma / 2.
    assert rate == pytest.approx(
        transition.decay_rate / 2.0,
        rel=1e-7,
    )









