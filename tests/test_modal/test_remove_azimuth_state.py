# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""Tests for vane.modal.averaging.remove_azimuth_state."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from vane.io.mbc_transform import MBCResult
from vane.modal.averaging import delete_azimuth_state, remove_azimuth_state
from vane.modal.eigensolver import modes_from_mbc
from vane.sysid.state_space import state_space_from_mbc

TFA = "ED 1st tower fore-aft bending mode DOF (internal DOF index = DOF_TFA1), m"
GEAZ = "ED Variable speed generator DOF (internal DOF index = DOF_GeAz), rad"
D_TFA = (
    "ED First time derivative of 1st tower fore-aft bending mode DOF "
    "(internal DOF index = DOF_TFA1), m/s"
)
D_GEAZ = (
    "ED First time derivative of Variable speed generator DOF "
    "(internal DOF index = DOF_GeAz), rad/s"
)
RAD = "HD Radiation state 1, -"
STATES = [TFA, GEAZ, D_TFA, D_GEAZ, RAD]
AZ, SPEED = 1, 3


def _system(seed: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return a coupled tower/rotor/radiation model in [q2, q2dot, q1] order."""
    rng = np.random.default_rng(seed)
    a = np.zeros((5, 5))
    a[0, 2] = 1.0
    a[1, 3] = 1.0
    a[2, :] = [-4.0, 0.03, -0.08, 0.02, 0.1]
    a[3, :] = [0.05, 0.004, 0.01, -0.06, 0.0]
    a[4, :] = [0.0, 0.0, 0.3, 0.0, -0.5]
    b = rng.normal(size=(5, 2))
    c = rng.normal(size=(3, 5))
    d = rng.normal(size=(3, 2))
    return a, b, c, d


def _result(*, per_azimuth: bool = False) -> MBCResult:
    a, b, c, d = _system()
    stack_a = [a + 0.01 * k * np.eye(5) for k in range(3)] if per_azimuth else None
    stack_b = [b * (1 + 0.1 * k) for k in range(3)] if per_azimuth else None
    stack_c = [c * (1 + 0.2 * k) for k in range(3)] if per_azimuth else None
    return MBCResult(
        avg_a=a,
        avg_b=b,
        avg_c=c,
        avg_d=d,
        state_descriptions=list(STATES),
        ndof2=2,
        ndof1=1,
        n_blades=3,
        performed_transformation=True,
        rotor_speed_rpm=7.0,
        wind_speed=10.0,
        azimuths_deg=np.array([0.0, 120.0, 240.0]),
        mbc_coordinates=["", "", "", "", ""],
        per_azimuth_a=stack_a,
        output_descriptions=["y0", "y1", "y2"],
        input_descriptions=["u0", "u1"],
        per_azimuth_b=stack_b,
        per_azimuth_c=stack_c,
    )


def _transfer(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, s: complex
) -> np.ndarray:
    return np.asarray(c @ np.linalg.solve(s * np.eye(a.shape[0]) - a, b) + d)


class TestRemoveAzimuthState:
    """Algebra, layout and validation of remove_azimuth_state."""

    def test_eigenvalues_equal_deletion(self) -> None:
        """The eigenvalues are those of delete_azimuth_state on the averaged A."""
        result = _result()
        removed = remove_azimuth_state(result)
        assert removed.avg_a is not None
        assert result.avg_a is not None
        expected = np.sort_complex(
            np.linalg.eigvals(delete_azimuth_state(result.avg_a, AZ))
        )
        np.testing.assert_allclose(
            np.sort_complex(np.linalg.eigvals(removed.avg_a)), expected, atol=1e-12
        )

    def test_transfer_function_equals_zeroed_azimuth_columns(self) -> None:
        """H(s) equals the original model with the azimuth columns of A and C zeroed."""
        a, b, c, d = _system()
        zeroed_a, zeroed_c = a.copy(), c.copy()
        zeroed_a[:, AZ] = 0.0
        zeroed_c[:, AZ] = 0.0
        removed = remove_azimuth_state(_result())
        assert removed.avg_a is not None
        assert removed.avg_b is not None
        assert removed.avg_c is not None
        assert removed.avg_d is not None
        reduced = (removed.avg_a, removed.avg_b, removed.avg_c, removed.avg_d)
        for s in (0.3j, 1.0 + 2.0j, 5.0j):
            np.testing.assert_allclose(
                _transfer(*reduced, s),
                _transfer(zeroed_a, b, zeroed_c, d, s),
                rtol=1e-11,
                atol=1e-12,
            )

    def test_layout_moves_rotor_speed_to_first_order_block(self) -> None:
        """The speed state ends the first-order block and the counts are updated."""
        removed = remove_azimuth_state(_result())
        assert removed.ndof2 == 1
        assert removed.ndof1 == 2
        assert removed.state_descriptions == [TFA, D_TFA, RAD, D_GEAZ]
        assert removed.mbc_coordinates == ["", "", "", ""]
        assert removed.input_descriptions == ["u0", "u1"]
        assert removed.output_descriptions == ["y0", "y1", "y2"]

    def test_per_azimuth_matrices_follow_the_averaged_order(self) -> None:
        """Every retained per-azimuth matrix is reduced in the same order."""
        result = _result(per_azimuth=True)
        removed = remove_azimuth_state(result)
        order = [0, 2, 4, 3]
        assert result.per_azimuth_a is not None
        assert result.per_azimuth_b is not None
        assert result.per_azimuth_c is not None
        assert removed.per_azimuth_a is not None
        assert removed.per_azimuth_b is not None
        assert removed.per_azimuth_c is not None
        for k in range(3):
            np.testing.assert_array_equal(
                removed.per_azimuth_a[k], result.per_azimuth_a[k][np.ix_(order, order)]
            )
            np.testing.assert_array_equal(
                removed.per_azimuth_b[k], result.per_azimuth_b[k][order, :]
            )
            np.testing.assert_array_equal(
                removed.per_azimuth_c[k], result.per_azimuth_c[k][:, order]
            )

    def test_input_is_not_modified(self) -> None:
        """The function returns a new result and leaves its argument unchanged."""
        result = _result()
        assert result.avg_a is not None
        before = result.avg_a.copy()
        remove_azimuth_state(result)
        np.testing.assert_array_equal(result.avg_a, before)
        assert result.state_descriptions == STATES
        assert result.ndof2 == 2

    def test_missing_matrices_stay_missing(self) -> None:
        """Absent B, C and D stay None."""
        removed = remove_azimuth_state(
            replace(_result(), avg_b=None, avg_c=None, avg_d=None)
        )
        assert removed.avg_b is None
        assert removed.avg_c is None
        assert removed.avg_d is None

    def test_modes_and_state_space_accept_the_result(self) -> None:
        """The reduced result passes through the modal and state-space paths."""
        removed = remove_azimuth_state(_result())
        solution = modes_from_mbc(removed)
        assert solution.full_eigenvectors.shape[0] == 4
        system = state_space_from_mbc(removed)
        assert system.a.shape == (4, 4)
        assert list(system.state_names) == [TFA, D_TFA, RAD, D_GEAZ]

    def test_untransformed_result_is_rejected(self) -> None:
        """A result in native state order is refused."""
        with pytest.raises(ValueError, match="MBC-transformed"):
            remove_azimuth_state(replace(_result(), performed_transformation=False))

    def test_result_without_azimuth_state_is_rejected(self) -> None:
        """A model with the generator DOF disabled has no azimuth state to remove."""
        side_side = "ED 1st tower side-side DOF (internal DOF index = DOF_TSS1), m"
        side_side_rate = "ED First time derivative of tower side-side, m/s"
        descriptions = [TFA, side_side, D_TFA, side_side_rate, RAD]
        with pytest.raises(ValueError, match="rotor-azimuth position"):
            remove_azimuth_state(replace(_result(), state_descriptions=descriptions))

    def test_unpaired_rotor_speed_is_rejected(self) -> None:
        """The rate must be the velocity partner of the azimuth position."""
        descriptions = [TFA, GEAZ, D_TFA, RAD, D_GEAZ]
        with pytest.raises(ValueError, match="not a displacement/velocity pair"):
            remove_azimuth_state(replace(_result(), state_descriptions=descriptions))

    def test_description_count_must_match_layout(self) -> None:
        """Inconsistent descriptions and layout counts are refused."""
        with pytest.raises(ValueError, match="do not match"):
            remove_azimuth_state(replace(_result(), state_descriptions=STATES[:4]))
