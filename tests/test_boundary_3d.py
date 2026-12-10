import math
import numpy as np
import pytest

from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D, PlanarBoundary3D


def _shifts_to_set(shifts, decimals=9):
    return {tuple(np.round(np.asarray(s, dtype=float), decimals)) for s in shifts}


class TestPlanarBoundary3D:
    def test_get_move_vector_returns_copy_of_inward_normal(self):
        normal = np.array([0.0, 1.0, 0.0], dtype=float)
        plane = PlanarBoundary3D(
            "front",
            np.array([0.0, 0.0, 0.0], dtype=float),
            normal,
            BoundaryType.FINITE,
        )
        mv1 = plane.get_move_vector()
        assert isinstance(mv1, np.ndarray)
        assert mv1.shape == (3,)
        np.testing.assert_allclose(mv1, normal)

        # Mutating the returned vector must not affect internal state
        mv1[:] = np.array([-9.0, -9.0, -9.0])
        mv2 = plane.get_move_vector()
        np.testing.assert_allclose(mv2, np.array([0.0, 1.0, 0.0]))
        np.testing.assert_allclose(plane.inward_normal, np.array([0.0, 1.0, 0.0]))

    @pytest.mark.parametrize("scale", [1e-6, 1.0, 1e3])
    def test_get_signed_distance_scalar_and_batch_across_scales(self, scale):
        point_on_plane = np.array([2.0, -1.0, 0.5]) * scale
        normal = np.array([1.0, 2.0, -2.0]) / 3.0  # exact unit vector
        plane = PlanarBoundary3D("oblique", point_on_plane, normal, BoundaryType.FINITE)

        # Scalar points: inside (+), on plane (0), outside (-)
        p_in = point_on_plane + 1.75 * scale * normal + np.array([2.0, -1.0, 0.0]) * scale
        p_on = point_on_plane + np.array([0.0, 1.0, 1.0]) * scale  # dot(t, normal) == 0
        p_out = point_on_plane - 0.4 * scale * normal

        d_in = plane.get_signed_distance(p_in)
        d_on = plane.get_signed_distance(p_on)
        d_out = plane.get_signed_distance(p_out)

        assert isinstance(d_in, float)
        assert isinstance(d_on, float)
        assert isinstance(d_out, float)
        assert math.isclose(d_in, 1.75 * scale, rel_tol=1e-12, abs_tol=1e-12 * scale)
        assert abs(d_on) <= 1e-12 * scale
        assert math.isclose(d_out, -0.4 * scale, rel_tol=1e-12, abs_tol=1e-12 * scale)

        # Batch (N, 3) points
        batch = np.vstack([p_in, p_on, p_out])
        dists = plane.get_signed_distance(batch)
        assert isinstance(dists, np.ndarray)
        assert dists.shape == (3,)
        assert dists.dtype == np.float64
        np.testing.assert_allclose(
            dists,
            np.array([1.75 * scale, 0.0, -0.4 * scale]),
            rtol=1e-12,
            atol=1e-12 * scale,
        )

        # Single-row (1, 3) batch stays 1D array of shape (1,)
        single_batch = plane.get_signed_distance(p_in.reshape(1, 3))
        assert isinstance(single_batch, np.ndarray)
        assert single_batch.shape == (1,)
        assert math.isclose(float(single_batch[0]), 1.75 * scale, rel_tol=1e-12, abs_tol=1e-12 * scale)

    @pytest.mark.parametrize("scale", [1e-6, 1.0, 1e3])
    def test_is_pair_accepts_opposite_planes_and_rejects_invalid_pairs(self, scale):
        left = PlanarBoundary3D(
            "left",
            np.array([0.0, 0.0, 0.0]) * scale,
            np.array([1.0, 0.0, 0.0]),
            BoundaryType.PERIODIC,
        )
        right = PlanarBoundary3D(
            "right",
            np.array([1.0, 0.5, -0.25]) * scale,
            np.array([-1.0, 0.0, 0.0]),
            BoundaryType.PERIODIC,
        )
        # True opposite pair
        assert left.is_pair(right) is True
        assert right.is_pair(left) is True

        # Rejects self and non-PlanarBoundary3D
        assert left.is_pair(left) is False
        assert left.is_pair(None) is False
        assert left.is_pair("right") is False

        # Rejects same-direction normal (parallel, not anti-parallel)
        same_normal = PlanarBoundary3D(
            "parallel",
            np.array([1.0, 0.0, 0.0]) * scale,
            np.array([1.0, 0.0, 0.0]),
            BoundaryType.PERIODIC,
        )
        assert left.is_pair(same_normal) is False

        # Rejects perpendicular and slightly tilted non-anti-parallel planes
        perp = PlanarBoundary3D(
            "front",
            np.array([0.0, 1.0, 0.0]) * scale,
            np.array([0.0, 1.0, 0.0]),
            BoundaryType.PERIODIC,
        )
        assert left.is_pair(perp) is False

        angle = 1e-2  # dot = -cos(1e-2) ~= -0.99995 > -1 + 1e-7
        tilted = PlanarBoundary3D(
            "tilted",
            np.array([1.0, 0.0, 0.0]) * scale,
            np.array([-math.cos(angle), math.sin(angle), 0.0]),
            BoundaryType.PERIODIC,
        )
        assert left.is_pair(tilted) is False

        # Rejects coincident opposite planes (even with tangentially shifted reference point)
        coincident_same_pt = PlanarBoundary3D(
            "coincident_1",
            np.array([0.0, 0.0, 0.0]) * scale,
            np.array([-1.0, 0.0, 0.0]),
            BoundaryType.PERIODIC,
        )
        coincident_tangential_pt = PlanarBoundary3D(
            "coincident_2",
            np.array([0.0, 3.0, -2.0]) * scale,
            np.array([-1.0, 0.0, 0.0]),
            BoundaryType.PERIODIC,
        )
        assert left.is_pair(coincident_same_pt) is False
        assert left.is_pair(coincident_tangential_pt) is False

    def test_is_pair_oblique_planes(self):
        n = np.array([1.0, -2.0, 2.0]) / 3.0
        p1 = PlanarBoundary3D("a", np.array([0.0, 0.0, 0.0]), n, BoundaryType.PERIODIC)
        p2 = PlanarBoundary3D("b", 4.5 * n + np.array([2.0, 1.0, 0.0]), -n, BoundaryType.PERIODIC)
        assert p1.is_pair(p2) is True
        assert p2.is_pair(p1) is True

    def test_get_periodic_vector_paired_and_unpaired(self):
        n = np.array([1.0, 2.0, -2.0]) / 3.0
        t = np.array([0.0, 1.0, 1.0])  # orthogonal to n
        p1 = PlanarBoundary3D("a", np.array([1.0, -1.0, 2.0]), n, BoundaryType.PERIODIC)
        p2 = PlanarBoundary3D(
            "b",
            np.array([1.0, -1.0, 2.0]) + 6.0 * n + 3.0 * t,
            -n,
            BoundaryType.PERIODIC,
        )

        # Unpaired returns None
        assert p1.get_periodic_vector() is None
        assert p2.get_periodic_vector() is None

        # Paired returns perpendicular vector from self toward self.pair
        p1.pair = p2
        p2.pair = p1
        v12 = p1.get_periodic_vector()
        v21 = p2.get_periodic_vector()
        assert v12 is not None and v21 is not None
        np.testing.assert_allclose(v12, 6.0 * n, atol=1e-12)
        np.testing.assert_allclose(v21, -6.0 * n, atol=1e-12)
        np.testing.assert_allclose(v12, -v21, atol=1e-12)

    def test_reflect_point_involution_midpoint_and_isometry(self):
        n = np.array([2.0, -1.0, 2.0]) / 3.0
        origin_pt = np.array([1.5, -2.0, 0.75])
        plane = PlanarBoundary3D("mirror", origin_pt, n, BoundaryType.SYMMETRIC)

        p = np.array([4.0, 1.0, -3.0])
        p_ref = plane.reflect_point(p)
        assert p_ref.shape == (3,)

        # Involution
        np.testing.assert_allclose(plane.reflect_point(p_ref), p, atol=1e-12)

        # Signed distance negates, midpoint lies on plane
        assert math.isclose(
            plane.get_signed_distance(p_ref),
            -plane.get_signed_distance(p),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        midpoint = 0.5 * (p + p_ref)
        assert abs(plane.get_signed_distance(midpoint)) < 1e-12

        # Points on plane are fixed
        np.testing.assert_allclose(plane.reflect_point(origin_pt), origin_pt, atol=1e-12)

        # Batch reflection preserves shape, involution, and pairwise distances
        pts = np.array(
            [
                [4.0, 1.0, -3.0],
                [-2.0, 5.5, 1.2],
                origin_pt,
                origin_pt + 2.5 * n,
            ]
        )
        pts_ref = plane.reflect_point(pts)
        assert pts_ref.shape == (4, 3)
        np.testing.assert_allclose(plane.reflect_point(pts_ref), pts, atol=1e-12)
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                d_orig = np.linalg.norm(pts[i] - pts[j])
                d_ref = np.linalg.norm(pts_ref[i] - pts_ref[j])
                assert math.isclose(d_ref, d_orig, rel_tol=1e-12, abs_tol=1e-12)

    def test_reflect_vector_involution_and_orthogonality(self):
        n = np.array([2.0, -1.0, 2.0]) / 3.0
        plane = PlanarBoundary3D("mirror", np.array([5.0, -3.0, 2.0]), n, BoundaryType.SYMMETRIC)

        # Normal flips sign; tangent vector is unchanged
        np.testing.assert_allclose(plane.reflect_vector(n), -n, atol=1e-12)
        tangent = np.array([1.0, 2.0, 0.0])  # dot(tangent, n) == 0
        np.testing.assert_allclose(plane.reflect_vector(tangent), tangent, atol=1e-12)

        # Single arbitrary vector
        v = np.array([1.5, -0.7, 2.3])
        v_ref = plane.reflect_vector(v)
        assert v_ref.shape == (3,)
        np.testing.assert_allclose(plane.reflect_vector(v_ref), v, atol=1e-12)
        assert math.isclose(np.linalg.norm(v_ref), np.linalg.norm(v), rel_tol=1e-12)

        # Batch vectors: orthogonal transformation preserves inner products and norms
        vecs = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.5, -0.7, 2.3],
                [-0.4, 3.1, -1.9],
            ]
        )
        vecs_ref = plane.reflect_vector(vecs)
        assert vecs_ref.shape == vecs.shape
        np.testing.assert_allclose(plane.reflect_vector(vecs_ref), vecs, atol=1e-12)
        np.testing.assert_allclose(vecs_ref @ vecs_ref.T, vecs @ vecs.T, atol=1e-12)


class TestBoxDomain3D:
    def test_canonical_faces_normals_metadata_and_pairing(self):
        origin = (-2.0, 3.0, 1.5)
        dims = (10.0, 20.0, 30.0)
        domain = BoxDomain3D(dims=dims, boundary_type=BoundaryType.PERIODIC, origin=origin)

        expected_names = ("left", "right", "front", "back", "bottom", "top")
        assert BoxDomain3D.FACE_NAMES == expected_names
        assert len(domain.boundaries) == 6
        assert [b.name for b in domain.boundaries] == list(expected_names)
        assert set(domain.face_map.keys()) == set(expected_names)
        for idx, name in enumerate(expected_names):
            assert domain.face_map[name] is domain.boundaries[idx]
            assert domain.boundaries[idx].index == idx

        expected_specs = [
            # (name, axis, side, inward_normal, periodic_vec)
            ("left", 0, -1, np.array([1.0, 0.0, 0.0]), np.array([10.0, 0.0, 0.0])),
            ("right", 0, 1, np.array([-1.0, 0.0, 0.0]), np.array([-10.0, 0.0, 0.0])),
            ("front", 1, -1, np.array([0.0, 1.0, 0.0]), np.array([0.0, 20.0, 0.0])),
            ("back", 1, 1, np.array([0.0, -1.0, 0.0]), np.array([0.0, -20.0, 0.0])),
            ("bottom", 2, -1, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 30.0])),
            ("top", 2, 1, np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, -30.0])),
        ]
        for name, axis, side, inward_n, pvec in expected_specs:
            b = domain.face_map[name]
            assert b.axis == axis
            assert b.side == side
            assert b.type is BoundaryType.PERIODIC
            np.testing.assert_allclose(b.inward_normal, inward_n, atol=1e-12)
            np.testing.assert_allclose(b.get_move_vector(), inward_n, atol=1e-12)
            np.testing.assert_allclose(b.get_periodic_vector(), pvec, atol=1e-12)

        # Opposite face pairing
        assert domain.face_map["left"].pair is domain.face_map["right"]
        assert domain.face_map["right"].pair is domain.face_map["left"]
        assert domain.face_map["front"].pair is domain.face_map["back"]
        assert domain.face_map["back"].pair is domain.face_map["front"]
        assert domain.face_map["bottom"].pair is domain.face_map["top"]
        assert domain.face_map["top"].pair is domain.face_map["bottom"]

        # Geometric properties
        np.testing.assert_allclose(domain.dims, np.array([10.0, 20.0, 30.0]))
        np.testing.assert_allclose(domain.origin, np.array([-2.0, 3.0, 1.5]))
        np.testing.assert_allclose(domain.max_corner, np.array([8.0, 23.0, 31.5]))
        np.testing.assert_allclose(domain.center, np.array([3.0, 13.0, 16.5]))
        assert isinstance(domain.volume, float)
        assert math.isclose(domain.volume, 6000.0, rel_tol=1e-12)
        assert domain.periodic_axes == (True, True, True)

        # Center signed distances equal half-dims
        for b in domain.boundaries:
            assert math.isclose(
                b.get_signed_distance(domain.center),
                0.5 * dims[b.axis],
                rel_tol=1e-12,
            )

    def test_constructor_boundary_type_variants(self):
        # Default is all PERIODIC
        d_default = BoxDomain3D((1.0, 2.0, 3.0))
        assert all(b.type is BoundaryType.PERIODIC for b in d_default.boundaries)
        assert d_default.periodic_axes == (True, True, True)

        # Single BoundaryType
        d_single = BoxDomain3D((1.0, 2.0, 3.0), BoundaryType.FINITE)
        assert all(b.type is BoundaryType.FINITE for b in d_single.boundaries)
        assert d_single.periodic_axes == (False, False, False)
        # Opposite faces are still paired geometrically
        assert d_single.face_map["left"].pair is d_single.face_map["right"]

        # 3-tuple (x, y, z)
        d_3tuple = BoxDomain3D(
            (1.0, 2.0, 3.0),
            (BoundaryType.PERIODIC, BoundaryType.FINITE, BoundaryType.SYMMETRIC),
        )
        assert d_3tuple.face_map["left"].type is BoundaryType.PERIODIC
        assert d_3tuple.face_map["right"].type is BoundaryType.PERIODIC
        assert d_3tuple.face_map["front"].type is BoundaryType.FINITE
        assert d_3tuple.face_map["back"].type is BoundaryType.FINITE
        assert d_3tuple.face_map["bottom"].type is BoundaryType.SYMMETRIC
        assert d_3tuple.face_map["top"].type is BoundaryType.SYMMETRIC
        assert d_3tuple.periodic_axes == (True, False, False)

        # 6-tuple (left, right, front, back, bottom, top) with mixed non-periodic pairs
        d_6tuple = BoxDomain3D(
            (1.0, 2.0, 3.0),
            (
                BoundaryType.FINITE,
                BoundaryType.SYMMETRIC,
                BoundaryType.PERIODIC,
                BoundaryType.PERIODIC,
                BoundaryType.SYMMETRIC,
                BoundaryType.FINITE,
            ),
        )
        assert d_6tuple.face_map["left"].type is BoundaryType.FINITE
        assert d_6tuple.face_map["right"].type is BoundaryType.SYMMETRIC
        assert d_6tuple.face_map["front"].type is BoundaryType.PERIODIC
        assert d_6tuple.face_map["back"].type is BoundaryType.PERIODIC
        assert d_6tuple.face_map["bottom"].type is BoundaryType.SYMMETRIC
        assert d_6tuple.face_map["top"].type is BoundaryType.FINITE
        assert d_6tuple.periodic_axes == (False, True, False)

        # 3-key dict {"x", "y", "z"}
        d_3dict = BoxDomain3D(
            (1.0, 2.0, 3.0),
            {
                "x": BoundaryType.SYMMETRIC,
                "y": BoundaryType.PERIODIC,
                "z": BoundaryType.PERIODIC,
            },
        )
        assert d_3dict.face_map["left"].type is BoundaryType.SYMMETRIC
        assert d_3dict.face_map["right"].type is BoundaryType.SYMMETRIC
        assert d_3dict.face_map["front"].type is BoundaryType.PERIODIC
        assert d_3dict.face_map["back"].type is BoundaryType.PERIODIC
        assert d_3dict.face_map["bottom"].type is BoundaryType.PERIODIC
        assert d_3dict.face_map["top"].type is BoundaryType.PERIODIC
        assert d_3dict.periodic_axes == (False, True, True)

        # 6-key dict {"left", "right", "front", "back", "bottom", "top"}
        d_6dict = BoxDomain3D(
            (1.0, 2.0, 3.0),
            {
                "left": BoundaryType.PERIODIC,
                "right": BoundaryType.PERIODIC,
                "front": BoundaryType.FINITE,
                "back": BoundaryType.SYMMETRIC,
                "bottom": BoundaryType.FINITE,
                "top": BoundaryType.FINITE,
            },
        )
        assert d_6dict.face_map["left"].type is BoundaryType.PERIODIC
        assert d_6dict.face_map["right"].type is BoundaryType.PERIODIC
        assert d_6dict.face_map["front"].type is BoundaryType.FINITE
        assert d_6dict.face_map["back"].type is BoundaryType.SYMMETRIC
        assert d_6dict.face_map["bottom"].type is BoundaryType.FINITE
        assert d_6dict.face_map["top"].type is BoundaryType.FINITE
        assert d_6dict.periodic_axes == (True, False, False)

    @pytest.mark.parametrize(
        "bad_btypes",
        [
            # 6-tuple mismatches on x, y, z
            (
                BoundaryType.PERIODIC,
                BoundaryType.FINITE,
                BoundaryType.FINITE,
                BoundaryType.FINITE,
                BoundaryType.FINITE,
                BoundaryType.FINITE,
            ),
            (
                BoundaryType.FINITE,
                BoundaryType.FINITE,
                BoundaryType.SYMMETRIC,
                BoundaryType.PERIODIC,
                BoundaryType.FINITE,
                BoundaryType.FINITE,
            ),
            (
                BoundaryType.FINITE,
                BoundaryType.FINITE,
                BoundaryType.FINITE,
                BoundaryType.FINITE,
                BoundaryType.PERIODIC,
                BoundaryType.SYMMETRIC,
            ),
            # 6-key dict mismatch
            {
                "left": BoundaryType.PERIODIC,
                "right": BoundaryType.SYMMETRIC,
                "front": BoundaryType.PERIODIC,
                "back": BoundaryType.PERIODIC,
                "bottom": BoundaryType.FINITE,
                "top": BoundaryType.FINITE,
            },
        ],
    )
    def test_mismatched_periodic_pair_raises_value_error(self, bad_btypes):
        with pytest.raises(ValueError, match=r"(?i)periodic"):
            BoxDomain3D((10.0, 10.0, 10.0), bad_btypes)

    @pytest.mark.parametrize(
        "bad_dims",
        [
            (0.0, 1.0, 1.0),
            (1.0, -2.0, 1.0),
            (1.0, 1.0, float("nan")),
            (float("inf"), 1.0, 1.0),
            (1.0, float("-inf"), 1.0),
            (1.0, 2.0),
            (1.0, 2.0, 3.0, 4.0),
        ],
    )
    def test_invalid_dims_raise_value_error(self, bad_dims):
        with pytest.raises(ValueError):
            BoxDomain3D(bad_dims)

    @pytest.mark.parametrize(
        "bad_origin",
        [
            (0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0),
            (float("nan"), 0.0, 0.0),
            (0.0, float("inf"), 0.0),
            (0.0, 0.0, float("-inf")),
        ],
    )
    def test_invalid_origin_raises_value_error(self, bad_origin):
        with pytest.raises(ValueError):
            BoxDomain3D((1.0, 1.0, 1.0), BoundaryType.PERIODIC, origin=bad_origin)

    @pytest.mark.parametrize(
        "bad_boundary_type",
        [
            "periodic",
            123,
            None,
            (BoundaryType.PERIODIC,),
            (BoundaryType.PERIODIC, BoundaryType.PERIODIC),
            (BoundaryType.PERIODIC,) * 4,
            (BoundaryType.PERIODIC,) * 5,
            (BoundaryType.PERIODIC,) * 7,
            (BoundaryType.PERIODIC, "finite", BoundaryType.FINITE),
            (0, 1, 2),
            {"x": BoundaryType.PERIODIC, "y": BoundaryType.PERIODIC},
            {
                "x": BoundaryType.PERIODIC,
                "y": BoundaryType.PERIODIC,
                "z": BoundaryType.PERIODIC,
                "w": BoundaryType.PERIODIC,
            },
            {
                "x": BoundaryType.PERIODIC,
                "left": BoundaryType.PERIODIC,
                "z": BoundaryType.PERIODIC,
            },
            {
                "x": "periodic",
                "y": BoundaryType.PERIODIC,
                "z": BoundaryType.PERIODIC,
            },
            {
                "left": BoundaryType.FINITE,
                "right": BoundaryType.FINITE,
                "front": BoundaryType.FINITE,
                "back": BoundaryType.FINITE,
                "bottom": BoundaryType.FINITE,
                "north": BoundaryType.FINITE,
            },
            {
                "left": BoundaryType.FINITE,
                "right": BoundaryType.FINITE,
                "front": BoundaryType.FINITE,
                "back": BoundaryType.FINITE,
                "bottom": BoundaryType.FINITE,
                "top": 0,
            },
        ],
    )
    def test_invalid_boundary_type_inputs_raise_value_error(self, bad_boundary_type):
        with pytest.raises(ValueError):
            BoxDomain3D((5.0, 5.0, 5.0), bad_boundary_type)

    def test_is_inside_scalar_and_batch_with_tolerance(self):
        domain = BoxDomain3D((10.0, 20.0, 30.0), BoundaryType.FINITE, origin=(-5.0, 2.0, -1.0))
        # Box is [-5, 5] x [2, 22] x [-1, 29]

        # Scalar inside, on corner, on face, slightly outside within tol, outside beyond tol
        assert domain.is_inside(np.array([0.0, 12.0, 10.0])) is True
        assert domain.is_inside(np.array([-5.0, 2.0, -1.0])) is True
        assert domain.is_inside(np.array([5.0, 22.0, 29.0])) is True
        assert domain.is_inside(np.array([5.0 + 5e-13, 12.0, 10.0])) is True
        assert domain.is_inside(np.array([5.0 + 1e-6, 12.0, 10.0])) is False
        assert domain.is_inside(np.array([-5.0 - 1e-6, 12.0, 10.0])) is False

        # Custom positive tolerance
        assert domain.is_inside(np.array([5.05, 12.0, 10.0]), tol=0.1) is True
        assert domain.is_inside(np.array([5.15, 12.0, 10.0]), tol=0.1) is False

        # Negative tolerance shrinks the accepted interior
        assert domain.is_inside(np.array([-4.95, 12.0, 10.0]), tol=-0.1) is False
        assert domain.is_inside(np.array([-4.85, 12.0, 10.0]), tol=-0.1) is True

        # Batch (N, 3)
        pts = np.array(
            [
                [0.0, 12.0, 10.0],       # inside
                [-5.0, 2.0, -1.0],       # min corner
                [5.0, 22.0, 29.0],       # max corner
                [5.0 + 1e-3, 12.0, 10.0],  # outside +x
                [0.0, 1.9, 10.0],        # outside -y
                [0.0, 12.0, 29.5],       # outside +z
            ]
        )
        mask = domain.is_inside(pts)
        assert isinstance(mask, np.ndarray)
        assert mask.shape == (6,)
        assert mask.dtype == bool
        np.testing.assert_array_equal(mask, np.array([True, True, True, False, False, False]))

        # Single-row batch (1, 3) stays 1D boolean array
        single_mask = domain.is_inside(np.array([[0.0, 12.0, 10.0]]))
        assert isinstance(single_mask, np.ndarray)
        assert single_mask.shape == (1,)
        assert single_mask.dtype == bool
        assert bool(single_mask[0]) is True

    def test_wrap_point_periodic_and_non_periodic_axes(self):
        # x and z periodic, y finite; non-zero origin
        domain = BoxDomain3D(
            dims=(10.0, 20.0, 5.0),
            boundary_type=(BoundaryType.PERIODIC, BoundaryType.FINITE, BoundaryType.PERIODIC),
            origin=(-3.0, 4.0, 1.0),
        )
        # Ranges: x in [-3, 7), y unchanged, z in [1, 6)

        # Interior point stays identical
        p_in = np.array([2.5, 10.0, 3.5])
        wrapped_in = domain.wrap_point(p_in)
        np.testing.assert_allclose(wrapped_in, p_in, atol=1e-12)
        assert wrapped_in is not p_in

        # Negative and multi-period overflow on periodic axes; y outside bounds preserved
        p_neg = np.array([-3.0 - 2.25 * 10.0, -100.0, 1.0 - 0.3])
        wrapped_neg = domain.wrap_point(p_neg)
        np.testing.assert_allclose(wrapped_neg, np.array([4.5, -100.0, 5.7]), atol=1e-12)
        assert -3.0 <= wrapped_neg[0] < 7.0
        assert 1.0 <= wrapped_neg[2] < 6.0

        # Positive multi-period overflow
        p_pos = np.array([-3.0 + 3.4 * 10.0, 500.0, 1.0 + 2.2 * 5.0])
        wrapped_pos = domain.wrap_point(p_pos)
        np.testing.assert_allclose(wrapped_pos, np.array([1.0, 500.0, 2.0]), atol=1e-12)

        # Exact min and max boundary coordinates -> [origin, origin + dim)
        p_min = np.array([-3.0, 4.0, 1.0])
        np.testing.assert_allclose(domain.wrap_point(p_min), np.array([-3.0, 4.0, 1.0]), atol=1e-12)

        p_max = np.array([7.0, 24.0, 6.0])
        wrapped_max = domain.wrap_point(p_max)
        np.testing.assert_allclose(wrapped_max, np.array([-3.0, 24.0, 1.0]), atol=1e-12)
        assert wrapped_max[0] < 7.0
        assert wrapped_max[2] < 6.0

        # Largest float strictly below origin must still wrap strictly into [origin, origin + dim)
        p_tiny_neg = np.array(
            [np.nextafter(-3.0, -np.inf), 10.0, np.nextafter(1.0, -np.inf)]
        )
        wrapped_tiny = domain.wrap_point(p_tiny_neg)
        assert -3.0 <= wrapped_tiny[0] < 7.0
        assert 1.0 <= wrapped_tiny[2] < 6.0

    @pytest.mark.parametrize("scale", [1e-6, 1.0, 1e3])
    def test_minimum_image_vector_periodic_and_mixed_axes(self, scale):
        domain = BoxDomain3D(
            dims=(10.0 * scale, 20.0 * scale, 30.0 * scale),
            boundary_type=(BoundaryType.PERIODIC, BoundaryType.FINITE, BoundaryType.PERIODIC),
            origin=(-2.0 * scale, 5.0 * scale, 1.0 * scale),
        )

        # Cross periodic x and z boundaries; y is non-periodic and must NOT wrap
        p1 = np.array([-1.0, 6.0, 29.5]) * scale
        p2 = np.array([7.5, 24.0, 2.5]) * scale
        # Raw p2 - p1 = (8.5, 18.0, -27.0) * scale
        # Wrapped on x (L=10): 8.5 - 10 = -1.5; y unchanged: 18.0; z (L=30): -27 + 30 = +3.0
        vec = domain.minimum_image_vector(p1, p2)
        np.testing.assert_allclose(
            vec,
            np.array([-1.5, 18.0, 3.0]) * scale,
            rtol=1e-12,
            atol=1e-12 * scale,
        )

        # Antisymmetry
        vec_rev = domain.minimum_image_vector(p2, p1)
        np.testing.assert_allclose(vec_rev, -vec, rtol=1e-12, atol=1e-12 * scale)

        # Multi-period separation wraps into [-L/2, L/2] on periodic axes
        p3 = p1 + np.array([23.0, 25.0, -64.0]) * scale
        vec_multi = domain.minimum_image_vector(p1, p3)
        np.testing.assert_allclose(
            vec_multi,
            np.array([3.0, 25.0, -4.0]) * scale,
            rtol=1e-12,
            atol=1e-12 * scale,
        )
        assert abs(vec_multi[0]) <= 5.0 * scale + 1e-12 * scale
        assert abs(vec_multi[2]) <= 15.0 * scale + 1e-12 * scale

    @pytest.mark.parametrize(
        "btypes,expected_no_zero,expected_with_zero",
        [
            ((BoundaryType.PERIODIC, BoundaryType.PERIODIC, BoundaryType.PERIODIC), 26, 27),
            ((BoundaryType.PERIODIC, BoundaryType.PERIODIC, BoundaryType.FINITE), 8, 9),
            ((BoundaryType.FINITE, BoundaryType.PERIODIC, BoundaryType.SYMMETRIC), 2, 3),
            ((BoundaryType.FINITE, BoundaryType.SYMMETRIC, BoundaryType.FINITE), 0, 1),
        ],
    )
    def test_get_periodic_shifts_counts_and_values(
        self, btypes, expected_no_zero, expected_with_zero
    ):
        dims = (2.0, 3.0, 5.0)
        domain = BoxDomain3D(dims, btypes)

        shifts_default = domain.get_periodic_shifts()
        shifts_no_zero = domain.get_periodic_shifts(include_zero=False)
        shifts_with_zero = domain.get_periodic_shifts(include_zero=True)

        assert len(shifts_default) == expected_no_zero
        assert len(shifts_no_zero) == expected_no_zero
        assert len(shifts_with_zero) == expected_with_zero

        set_no_zero = _shifts_to_set(shifts_no_zero)
        set_with_zero = _shifts_to_set(shifts_with_zero)
        assert len(set_no_zero) == expected_no_zero
        assert len(set_with_zero) == expected_with_zero
        assert (0.0, 0.0, 0.0) not in set_no_zero
        assert (0.0, 0.0, 0.0) in set_with_zero
        assert set_with_zero - set_no_zero == {(0.0, 0.0, 0.0)}

        # Verify exact Cartesian product of allowed axis multipliers
        axis_opts = [
            (-dims[a], 0.0, dims[a]) if domain.periodic_axes[a] else (0.0,)
            for a in range(3)
        ]
        expected_set = {
            (sx, sy, sz)
            for sx in axis_opts[0]
            for sy in axis_opts[1]
            for sz in axis_opts[2]
        }
        assert set_with_zero == expected_set

    def test_get_relevant_periodic_shifts_interior_face_corner_and_large_margin(self):
        origin = np.array([-2.0, 1.0, 3.0])
        dims = np.array([10.0, 12.0, 14.0])
        domain = BoxDomain3D(dims, BoundaryType.PERIODIC, origin=origin)
        # Box is [-2, 8] x [1, 13] x [3, 17]

        # 1. Strictly interior AABB with margin=0 -> no non-zero shifts
        aabb_min = np.array([1.0, 4.0, 6.0])
        aabb_max = np.array([4.0, 9.0, 12.0])
        assert domain.get_relevant_periodic_shifts(aabb_min, aabb_max, margin=0.0) == []
        rel_with_zero = domain.get_relevant_periodic_shifts(
            aabb_min, aabb_max, margin=0.0, include_zero=True
        )
        assert _shifts_to_set(rel_with_zero) == {(0.0, 0.0, 0.0)}

        # 2. Near left face only (within margin=1.5 of x=-2, far from all other faces)
        face_min = np.array([-1.2, 5.0, 8.0])
        face_max = np.array([0.5, 8.0, 11.0])
        rel_face = domain.get_relevant_periodic_shifts(face_min, face_max, margin=1.5)
        assert _shifts_to_set(rel_face) == {(10.0, 0.0, 0.0)}

        # 3. Near (-x, -y, -z) corner -> all 7 positive-combination corner/edge/face shifts
        corner_min = np.array([-1.5, 1.5, 3.5])
        corner_max = np.array([0.0, 3.0, 5.0])
        rel_corner = domain.get_relevant_periodic_shifts(corner_min, corner_max, margin=1.0)
        expected_corner = {
            (10.0, 0.0, 0.0),
            (0.0, 12.0, 0.0),
            (0.0, 0.0, 14.0),
            (10.0, 12.0, 0.0),
            (10.0, 0.0, 14.0),
            (0.0, 12.0, 14.0),
            (10.0, 12.0, 14.0),
        }
        assert _shifts_to_set(rel_corner) == expected_corner

        rel_corner_zero = domain.get_relevant_periodic_shifts(
            corner_min, corner_max, margin=1.0, include_zero=True
        )
        assert _shifts_to_set(rel_corner_zero) == expected_corner | {(0.0, 0.0, 0.0)}

        # 4. Large margin covering entire neighboring period -> all 26 / 27 shifts
        rel_large = domain.get_relevant_periodic_shifts(aabb_min, aabb_max, margin=20.0)
        assert len(rel_large) == 26
        rel_large_zero = domain.get_relevant_periodic_shifts(
            aabb_min, aabb_max, margin=20.0, include_zero=True
        )
        assert len(rel_large_zero) == 27

    def test_get_relevant_periodic_shifts_matches_exact_aabb_intersection_oracle(self):
        rng = np.random.default_rng(42)
        for btypes in [
            (BoundaryType.PERIODIC, BoundaryType.PERIODIC, BoundaryType.PERIODIC),
            (BoundaryType.PERIODIC, BoundaryType.FINITE, BoundaryType.PERIODIC),
            (BoundaryType.FINITE, BoundaryType.SYMMETRIC, BoundaryType.PERIODIC),
        ]:
            origin = np.array([-3.0, 2.0, -1.0])
            dims = np.array([8.0, 10.0, 6.0])
            domain = BoxDomain3D(dims, btypes, origin=origin)
            all_shifts = domain.get_periodic_shifts(include_zero=False)

            for _ in range(15):
                center = origin + rng.uniform(-0.2, 1.2, size=3) * dims
                half = rng.uniform(0.1, 2.5, size=3)
                aabb_min = center - half
                aabb_max = center + half
                margin = float(rng.uniform(0.0, 4.0))

                box_min = origin - margin
                box_max = origin + dims + margin
                expected = [
                    s
                    for s in all_shifts
                    if np.all(aabb_max + s >= box_min) and np.all(aabb_min + s <= box_max)
                ]
                actual = domain.get_relevant_periodic_shifts(
                    aabb_min, aabb_max, margin=margin, include_zero=False
                )
                assert _shifts_to_set(actual) == _shifts_to_set(expected)
