"""
Test PME (Particle-Mesh Ewald) calculator against NUFFT implementation.
Verifies energy/force accuracy, force-energy consistency, spline convergence, and stress.
"""
from ase import Atoms
import pytest
import numpy as np
import sys
import os

import cellconstructor as CC
import cellconstructor.Phonons
import pyelectrostatic.calculator as calc


np.random.seed(42)


def load_batio3():
    """Load BaTiO3 dynamical matrix from test data."""
    total_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "BaTiO3")
    orig_dir = os.getcwd()
    os.chdir(total_path)
    ba_tio3 = CC.Phonons.Phonons("BaTiO3_")
    ba_tio3.Symmetrize()
    os.chdir(orig_dir)
    return ba_tio3


def test_pme_matches_nufft_batio3():
    """
    Test PME vs NUFFT on BaTiO3 2x2x2 supercell with displaced atom.
    PME is approximate due to B-splines, so tolerance is ~1e-4 eV.
    """
    ba_tio3 = load_batio3()
    supercell_size = (2, 2, 2)

    s_sc = ba_tio3.structure.generate_supercell(supercell_size)
    s_sc.coords[0, :] += np.array([0.05, 0.03, 0.02])

    # NUFFT calculator (reference)
    calc_nufft = calc.ElectrostaticCalculator()
    calc_nufft.eta = 0.5
    calc_nufft.cutoff = 5.0
    calc_nufft.compute_stress = False
    calc_nufft.init(ba_tio3.structure.copy(),
                    ba_tio3.effective_charges.copy(),
                    ba_tio3.dielectric_tensor.copy(),
                    unique_atom_element=ba_tio3.structure.atoms[0],
                    supercell=supercell_size,
                    use_nufft=True)

    # PME calculator
    calc_pme = calc.ElectrostaticCalculator()
    calc_pme.eta = 0.5
    calc_pme.cutoff = 5.0
    calc_pme.compute_stress = False
    calc_pme.spline_order = 8
    calc_pme.init(ba_tio3.structure.copy(),
                  ba_tio3.effective_charges.copy(),
                  ba_tio3.dielectric_tensor.copy(),
                  unique_atom_element=ba_tio3.structure.atoms[0],
                  supercell=supercell_size,
                  use_pme=True)

    atm = s_sc.get_ase_atoms()

    # NUFFT reference
    atm.calc = calc_nufft
    energy_nufft = atm.get_total_energy()
    forces_nufft = atm.get_forces()

    # PME
    atm.calc = calc_pme
    energy_pme = atm.get_total_energy()
    forces_pme = atm.get_forces()

    # Energy should be non-zero
    assert abs(energy_nufft) > 1e-6, f"NUFFT energy is zero: {energy_nufft}"
    assert abs(energy_pme) > 1e-6, f"PME energy is zero: {energy_pme}"

    energy_diff = abs(energy_nufft - energy_pme)
    force_diff = np.max(np.abs(forces_nufft - forces_pme))

    print(f"\nPME vs NUFFT (BaTiO3 2x2x2):")
    print(f"  Energy NUFFT: {energy_nufft:.10f} eV")
    print(f"  Energy PME:   {energy_pme:.10f} eV")
    print(f"  Energy diff:  {energy_diff:.2e} eV")
    print(f"  Max force diff: {force_diff:.2e} eV/Ang")

    assert energy_diff < 1e-4, \
        f"PME energy differs from NUFFT by {energy_diff:.2e} eV"
    assert force_diff < 1e-3, \
        f"PME forces differ from NUFFT by {force_diff:.2e} eV/Ang"


def test_pme_forces_are_energy_derivatives():
    """
    Verify F = -dE/dr by numerical differentiation.
    This tests internal consistency of the PME implementation.
    """
    ba_tio3 = load_batio3()
    supercell_size = (2, 2, 2)

    s_sc = ba_tio3.structure.generate_supercell(supercell_size)
    s_sc.coords[0, :] += np.array([0.05, 0.03, 0.02])

    calc_pme = calc.ElectrostaticCalculator()
    calc_pme.eta = 0.5
    calc_pme.cutoff = 5.0
    calc_pme.compute_stress = False
    calc_pme.spline_order = 8
    calc_pme.init(ba_tio3.structure.copy(),
                  ba_tio3.effective_charges.copy(),
                  ba_tio3.dielectric_tensor.copy(),
                  unique_atom_element=ba_tio3.structure.atoms[0],
                  supercell=supercell_size,
                  use_pme=True)

    atm = s_sc.get_ase_atoms()
    atm.calc = calc_pme
    forces = atm.get_forces()

    # Numerical differentiation
    delta = 0.001  # Angstrom
    forces_num = np.zeros_like(forces)

    for i in range(s_sc.N_atoms):
        for j in range(3):
            s_plus = s_sc.copy()
            s_plus.coords[i, j] += delta
            atm_p = s_plus.get_ase_atoms()
            atm_p.calc = calc_pme
            e_plus = atm_p.get_total_energy()

            s_minus = s_sc.copy()
            s_minus.coords[i, j] -= delta
            atm_m = s_minus.get_ase_atoms()
            atm_m.calc = calc_pme
            e_minus = atm_m.get_total_energy()

            forces_num[i, j] = -(e_plus - e_minus) / (2 * delta)

    max_diff = np.max(np.abs(forces - forces_num))
    print(f"\nPME force-energy consistency:")
    print(f"  Max |F_analytical - F_numerical|: {max_diff:.2e} eV/Ang")

    assert max_diff < 5e-4, \
        f"PME forces are not energy derivatives: max diff = {max_diff:.2e} eV/Ang"


@pytest.mark.skipif(not calc.__PME_JULIA_EXT__, reason="Julia PME backend is unavailable")
@pytest.mark.parametrize("spline_order", [4, 6])
def test_pme_position_force_matches_energy(spline_order):
    """Finite displacements exercise the derivative of the moving mesh weights."""
    reference = Atoms(
        "NaClMgO",
        scaled_positions=[[0.0, 0.0, 0.0], [0.39, 0.31, 0.21],
                          [0.63, 0.73, 0.47], [0.19, 0.62, 0.78]],
        cell=[[5.1, 0.0, 0.0], [0.7, 5.4, 0.0], [0.3, 0.4, 6.1]],
        pbc=True,
    )
    structure = CC.Structure.Structure()
    structure.generate_from_ase_atoms(reference)
    charges = np.array([1.4, -1.6, 2.0, -1.8])[:, None, None] * np.diag([1.0, 0.8, 1.2])
    dielectric = np.diag([2.0, 2.8, 3.2])

    pme = calc.ElectrostaticCalculator()
    pme.eta = 1.1
    pme.cutoff = 5.0
    pme.spline_order = spline_order
    pme.compute_stress = False
    pme.init(structure, charges, dielectric, use_nufft=False, use_pme=True)
    assert pme.julia_speedup

    atoms = reference.copy()
    positions = reference.positions + [[0.0, 0.0, 0.0], [0.34, -0.24, 0.15],
                                       [-0.23, 0.38, -0.29], [-0.11, -0.14, 0.14]]
    atoms.positions[:] = positions
    atoms.calc = pme
    assert atoms.get_potential_energy() > 1e-4
    forces = atoms.get_forces()

    # Equal and opposite shifts leave the anchor fixed and make the directional
    # derivative orthogonal to the uniform force removed by the acoustic sum rule.
    h = 1e-4  # Å
    numerical = np.empty(3)
    for axis in range(3):
        step = np.zeros_like(positions)
        step[1, axis] = h
        step[2, axis] = -h
        plus = atoms.copy()
        minus = atoms.copy()
        plus.positions[:] += step
        minus.positions[:] -= step
        plus.calc = minus.calc = pme
        e_plus = plus.get_potential_energy()
        e_minus = minus.get_potential_energy()
        numerical[axis] = -(e_plus - e_minus) / (2 * h)

    np.testing.assert_allclose(forces[1] - forces[2], numerical, rtol=0.0, atol=1e-7)


def test_pme_spline_order_convergence():
    """
    Show that increasing spline order improves agreement with NUFFT.
    """
    ba_tio3 = load_batio3()
    supercell_size = (2, 2, 2)

    s_sc = ba_tio3.structure.generate_supercell(supercell_size)
    s_sc.coords[0, :] += np.array([0.05, 0.03, 0.02])

    # NUFFT reference
    calc_nufft = calc.ElectrostaticCalculator()
    calc_nufft.eta = 0.5
    calc_nufft.cutoff = 5.0
    calc_nufft.compute_stress = False
    calc_nufft.init(ba_tio3.structure.copy(),
                    ba_tio3.effective_charges.copy(),
                    ba_tio3.dielectric_tensor.copy(),
                    unique_atom_element=ba_tio3.structure.atoms[0],
                    supercell=supercell_size,
                    use_nufft=True)

    atm = s_sc.get_ase_atoms()
    atm.calc = calc_nufft
    energy_ref = atm.get_total_energy()
    forces_ref = atm.get_forces()

    errors = []
    spline_orders = [4, 6, 8]

    for p in spline_orders:
        calc_pme = calc.ElectrostaticCalculator()
        calc_pme.eta = 0.5
        calc_pme.cutoff = 5.0
        calc_pme.compute_stress = False
        calc_pme.spline_order = p
        calc_pme.init(ba_tio3.structure.copy(),
                      ba_tio3.effective_charges.copy(),
                      ba_tio3.dielectric_tensor.copy(),
                      unique_atom_element=ba_tio3.structure.atoms[0],
                      supercell=supercell_size,
                      use_pme=True)

        atm.calc = calc_pme
        energy_pme = atm.get_total_energy()
        forces_pme = atm.get_forces()

        energy_err = abs(energy_pme - energy_ref)
        force_err = np.max(np.abs(forces_pme - forces_ref))
        errors.append((energy_err, force_err))

        print(f"  Spline order {p}: energy err = {energy_err:.2e}, force err = {force_err:.2e}")

    # Verify convergence: error should decrease with increasing spline order
    assert errors[-1][0] < errors[0][0], \
        f"Energy error did not decrease: p={spline_orders[0]} err={errors[0][0]:.2e}, p={spline_orders[-1]} err={errors[-1][0]:.2e}"
    assert errors[-1][1] < errors[0][1], \
        f"Force error did not decrease: p={spline_orders[0]} err={errors[0][1]:.2e}, p={spline_orders[-1]} err={errors[-1][1]:.2e}"


def test_pme_stress():
    """
    Compare PME stress tensor to numerical strain derivatives.
    Same approach as tests/BaTiO3/test_stress.py.
    """
    ba_tio3 = load_batio3()
    supercell_size = (2, 2, 2)

    s_sc = ba_tio3.structure.generate_supercell(supercell_size)
    s_sc.coords[0, :] += np.array([0.05, 0.03, 0.02])

    calc_pme = calc.ElectrostaticCalculator()
    calc_pme.eta = 0.5
    calc_pme.cutoff = 5.0
    calc_pme.compute_stress = True
    calc_pme.spline_order = 8
    calc_pme.init(ba_tio3.structure.copy(),
                  ba_tio3.effective_charges.copy(),
                  ba_tio3.dielectric_tensor.copy(),
                  unique_atom_element=ba_tio3.structure.atoms[0],
                  supercell=supercell_size,
                  use_pme=True)

    atm = s_sc.get_ase_atoms()
    atm.calc = calc_pme

    energy = atm.get_potential_energy()
    stress = atm.get_stress()  # Voigt notation, 6 components

    # Numerical stress via strain derivatives
    delta_value = 1e-4
    delta_eps = np.zeros(6)

    for i in range(6):
        eps_voigt = np.zeros(6)
        eps_voigt[i] = delta_value

        s_strained = s_sc.strain(eps_voigt, voigt=True)
        atm_strain = s_strained.get_ase_atoms()
        atm_strain.calc = calc_pme
        delta_eps[i] = (atm_strain.get_potential_energy() - energy) / delta_value

    numerical_stress = delta_eps / s_sc.get_volume()

    print(f"\nPME Stress test:")
    print(f"  Analytical stress: {stress}")
    print(f"  Numerical stress:  {numerical_stress}")
    print(f"  Max difference:    {np.max(np.abs(stress - numerical_stress)):.2e}")

    assert np.allclose(stress, numerical_stress, atol=1e-5), \
        f"PME stress mismatch:\n  Analytical: {stress}\n  Numerical: {numerical_stress}"


@pytest.mark.skipif(not calc.__PME_JULIA_EXT__, reason="Julia PME backend is unavailable")
@pytest.mark.parametrize("spline_order,mesh", [(4, [11, 12, 13]), (6, [12, 14, 16])])
def test_pme_analytic_stress_fixed_mesh(spline_order, mesh):
    """Test the exact strained mesh energy, including anisotropy and shear.

    Call the same Julia entry points as the ASE calculator, but keep the
    mesh fixed explicitly so the numerical reference cannot change grid
    dimensions across a strain step.
    """
    cell = np.array([[10.2, 0.0, 0.0],
                     [1.4, 10.8, 0.0],
                     [0.6, 0.8, 12.2]])
    reference = np.array([[0.08, 0.11, 0.14], [0.39, 0.31, 0.21],
                          [0.63, 0.73, 0.47], [0.19, 0.62, 0.78]]) @ cell
    displacements = np.array([[0.01, -0.02, 0.03],
                              [0.68, -0.48, 0.30],
                              [-0.46, 0.76, -0.58],
                              [-0.22, -0.28, 0.28]])
    positions = reference + displacements
    # General (not necessarily symmetric) Born tensors, exactly neutral.
    rng = np.random.default_rng(42)
    charges = rng.normal(size=(4, 3, 3)) + np.array(
        [1.4, -1.6, 2.0, -1.8])[:, None, None] * np.eye(3)
    charges -= charges.mean(axis=0)
    z = np.hstack(charges)
    dielectric = np.array([[2.0, 0.2, -0.1],
                           [0.2, 2.8, 0.3],
                           [-0.1, 0.3, 3.2]])
    eta = 2.2
    volume = np.linalg.det(cell)
    mesh = np.array(mesh, dtype=np.int64)
    jl = calc.julia.Main

    def energy_force(j):
        return jl.get_energy_forces_pme(
            positions @ j, reference @ j, cell @ j, z, dielectric, eta,
            volume * np.linalg.det(j), mesh, spline_order)

    energy, force = energy_force(np.eye(3))
    energy_stress, force_stress, stress = jl.get_energy_forces_pme_stress(
        positions, reference, cell, z, dielectric, eta, volume, mesh, spline_order)
    stress = np.asarray(stress)
    assert abs(energy) > 1e-6
    np.testing.assert_allclose(energy_stress, energy, rtol=0, atol=1e-13)
    np.testing.assert_allclose(force_stress, force, rtol=0, atol=1e-13)
    np.testing.assert_allclose(stress, stress.T, rtol=0, atol=1e-14)
    assert np.max(np.abs(stress)) > 1e-8

    numerical = np.zeros((3, 3))
    h = 2e-5
    for a in range(3):
        for b in range(a, 3):
            strain = np.zeros((3, 3))
            if a == b:
                strain[a, b] = h
            else:
                strain[a, b] = strain[b, a] = h / 2
            e_plus, _ = energy_force(np.eye(3) + strain)
            e_minus, _ = energy_force(np.eye(3) - strain)
            numerical[a, b] = numerical[b, a] = -(e_plus - e_minus) / (2 * h * volume)
    np.testing.assert_allclose(stress, numerical, rtol=2e-7, atol=2e-11)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
