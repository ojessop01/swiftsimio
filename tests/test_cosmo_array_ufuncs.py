"""Tests that ufuncs handling cosmo_array's properly handle our extra attributes."""

import pytest
import numpy as np
import unyt as u
from swiftsimio.objects import (
    cosmo_array,
    cosmo_quantity,
    cosmo_factor,
    a,
    multiple_output_operators,
    InvalidScaleFactor,
)


class TestCopyFuncs:
    """Test ufuncs that copy arrays."""

    @pytest.mark.parametrize(
        ("func"), ["byteswap", "diagonal", "flatten", "ravel", "transpose", "view"]
    )
    def test_argless_copyfuncs(self, func):
        """
        Make sure that our attributes are preserved through copying functions.

        This test checks the simplest ones that take no arguments. Others are handled
        in other tests in this class.
        """
        arr = cosmo_array(
            np.ones((10, 10)),
            units="Mpc",
            cosmo_factor=cosmo_factor("a^1", 1),
            comoving=False,
        )
        assert hasattr(getattr(arr, func)(), "cosmo_factor")
        assert hasattr(getattr(arr, func)(), "comoving")

    def test_astype(self):
        """Make sure that our attributes are preserved through astype."""
        arr = cosmo_array(
            np.ones((10, 10)),
            units="Mpc",
            cosmo_factor=cosmo_factor("a^1", 1),
            comoving=False,
        )
        res = arr.astype(np.float64)
        assert hasattr(res, "cosmo_factor")
        assert hasattr(res, "comoving")

    def test_in_units(self):
        """Make sure that our attributes are preserved through in_units (from unyt)."""
        arr = cosmo_array(
            np.ones((10, 10)),
            units="Mpc",
            cosmo_factor=cosmo_factor("a^1", 1),
            comoving=False,
        )
        res = arr.in_units("kpc")
        assert hasattr(res, "cosmo_factor")
        assert hasattr(res, "comoving")

    def test_compress(self):
        """Make sure that our attributes are preserved through compress."""
        arr = cosmo_array(
            np.ones((10, 10)),
            units="Mpc",
            cosmo_factor=cosmo_factor("a^1", 1),
            comoving=False,
        )
        res = arr.compress([True])
        assert hasattr(res, "cosmo_factor")
        assert hasattr(res, "comoving")

    def test_repeat(self):
        """Make sure that our attributes are preserved through repeat."""
        arr = cosmo_array(
            np.ones((10, 10)),
            units="Mpc",
            cosmo_factor=cosmo_factor("a^1", 1),
            comoving=False,
        )
        res = arr.repeat(2)
        assert hasattr(res, "cosmo_factor")
        assert hasattr(res, "comoving")

    def test_T(self):
        """Make sure that our attributes are preserved through transpose (T)."""
        arr = cosmo_array(
            np.ones((10, 10)),
            units="Mpc",
            cosmo_factor=cosmo_factor("a^1", 1),
            comoving=False,
        )
        res = arr.T
        assert hasattr(res, "cosmo_factor")
        assert hasattr(res, "comoving")

    def test_ua(self):
        """Make sure that our attributes are preserved through ua (from unyt)."""
        arr = cosmo_array(
            np.ones((10, 10)),
            units="Mpc",
            cosmo_factor=cosmo_factor("a^1", 1),
            comoving=False,
        )
        res = arr.ua
        assert hasattr(res, "cosmo_factor")
        assert hasattr(res, "comoving")

    def test_unit_array(self):
        """Make sure that our attributes are preserved through unit_array (from unyt)."""
        arr = cosmo_array(
            np.ones((10, 10)),
            units="Mpc",
            cosmo_factor=cosmo_factor("a^1", 1),
            comoving=False,
        )
        res = arr.unit_array
        assert hasattr(res, "cosmo_factor")
        assert hasattr(res, "comoving")

    def test_compatibility(self):
        """
        Check comoving/physical conversion compatibility flags for consistency.

        Check that the compatible_with_comoving and compatible_with_physical functions
        give correct compatibility checks.
        """
        # comoving array at high redshift
        arr = cosmo_array(
            np.ones((10, 10)),
            units="Mpc",
            cosmo_factor=cosmo_factor(a**1, 0.5),
            comoving=True,
        )
        assert arr.compatible_with_comoving()
        assert not arr.compatible_with_physical()
        # physical array at high redshift
        arr = cosmo_array(
            np.ones((10, 10)),
            units="Mpc",
            cosmo_factor=cosmo_factor(a**1, 0.5),
            comoving=False,
        )
        assert not arr.compatible_with_comoving()
        assert arr.compatible_with_physical()
        # comoving array with no scale factor dependency at high redshift
        arr = cosmo_array(
            np.ones((10, 10)),
            units="Mpc",
            cosmo_factor=cosmo_factor(a**0, 0.5),
            comoving=True,
        )
        assert arr.compatible_with_comoving()
        assert arr.compatible_with_physical()
        # physical array with no scale factor dependency at high redshift
        arr = cosmo_array(
            np.ones((10, 10)),
            units="Mpc",
            cosmo_factor=cosmo_factor(a**0, 0.5),
            comoving=False,
        )
        assert arr.compatible_with_comoving()
        assert arr.compatible_with_physical()
        # comoving array at redshift 0
        arr = cosmo_array(
            np.ones((10, 10)),
            units="Mpc",
            cosmo_factor=cosmo_factor(a**1, 1.0),
            comoving=True,
        )
        assert arr.compatible_with_comoving()
        assert arr.compatible_with_physical()
        # physical array at redshift 0
        arr = cosmo_array(
            np.ones((10, 10)),
            units="Mpc",
            cosmo_factor=cosmo_factor(a**1, 1.0),
            comoving=False,
        )
        assert arr.compatible_with_comoving()
        assert arr.compatible_with_physical()


class TestCheckUfuncCoverage:
    """Check that we've wrapped all functions that unyt wraps."""

    def test_multi_output_coverage(self):
        """
        Make sure we cover all multi-output operators that unyt does.

        We compare our list of multi_output_operators and unyt's to check.
        """
        assert set(multiple_output_operators.keys()) == set(
            (np.modf, np.frexp, np.divmod)
        )

    def test_ufunc_coverage(self):
        """Compare our list of ufuncs with unyt's to make sure we cover everything."""
        assert set(u.unyt_array._ufunc_registry.keys()) == set(
            cosmo_array._ufunc_registry.keys()
        )


class TestCosmoArrayUfuncs:
    """Test some example functions using each of our wrappers for correct output."""

    def test_preserving_ufunc(self):
        """Test the _preserve_cosmo_factor wrapper."""
        # 1 argument
        inp = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res = np.ones_like(inp)
        assert res.to_value(u.kpc) == 1
        assert res.comoving is False
        assert res.cosmo_factor == inp.cosmo_factor
        # 2 argument, no cosmo_factors
        inp = cosmo_array([2], u.kpc, comoving=False)
        res = inp + inp
        assert res.to_value(u.kpc) == 4
        assert res.comoving is False
        assert res.cosmo_factor == cosmo_factor(None, None)
        # 2 argument, one is not cosmo_array
        inp1 = u.unyt_array([2], u.kpc)
        inp2 = cosmo_array([2], u.kpc, comoving=False)
        with pytest.warns(RuntimeWarning, match="Mixing arguments"):
            res = inp1 + inp2
        assert res.to_value(u.kpc) == 4
        assert res.comoving is False
        assert res.cosmo_factor == cosmo_factor(None, None)
        # 2 argument, two is not cosmo_array
        inp1 = cosmo_array([2], u.kpc, comoving=False)
        inp2 = u.unyt_array([2], u.kpc)
        with pytest.warns(RuntimeWarning, match="Mixing arguments"):
            res = inp1 + inp2
        assert res.to_value(u.kpc) == 4
        assert res.comoving is False
        assert res.cosmo_factor == cosmo_factor(None, None)
        # 2 argument, only one has cosmo_factor
        inp1 = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        inp2 = cosmo_array([2], u.kpc, comoving=False)
        with pytest.raises(
            ValueError, match="Arguments have cosmo_factors that differ"
        ):
            inp1 + inp2
        # 2 argument, only two has cosmo_factor
        inp1 = cosmo_array([2], u.kpc, comoving=False)
        inp2 = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        with pytest.raises(
            ValueError, match="Arguments have cosmo_factors that differ"
        ):
            inp1 + inp2
        # 2 argument, mismatched cosmo_factors
        inp1 = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        inp2 = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=0.5),
        )
        with pytest.raises(
            ValueError, match="Arguments have cosmo_factors that differ"
        ):
            inp1 + inp2
        # 2 argument, matched cosmo_factors
        inp = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res = inp + inp
        assert res.to_value(u.kpc) == 4
        assert res.comoving is False
        assert res.cosmo_factor == inp.cosmo_factor

    def test_multiplying_ufunc(self):
        """Test the _multiply_cosmo_factor wrapper."""
        # no cosmo_factors
        inp = cosmo_array([2], u.kpc, comoving=False)
        res = inp * inp
        assert res.to_value(u.kpc**2) == 4
        assert res.comoving is False
        assert res.cosmo_factor == cosmo_factor(None, None)
        # one is not cosmo_array
        inp1 = 2
        inp2 = cosmo_array([2], u.kpc, comoving=False)
        res = inp1 * inp2
        assert res.to_value(u.kpc) == 4
        assert res.comoving is False
        assert res.cosmo_factor == inp2.cosmo_factor
        # two is not cosmo_array
        inp1 = cosmo_array([2], u.kpc, comoving=False)
        inp2 = 2
        res = inp1 * inp2
        assert res.to_value(u.kpc) == 4
        assert res.comoving is False
        assert res.cosmo_factor == inp1.cosmo_factor
        # only one has cosmo_factor
        inp1 = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        inp2 = cosmo_array([2], u.kpc, comoving=False)
        with pytest.raises(InvalidScaleFactor, match="Attempting to multiply"):
            inp1 * inp2
        # only two has cosmo_factor
        inp1 = cosmo_array([2], u.kpc, comoving=False)
        inp2 = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        with pytest.raises(InvalidScaleFactor, match="Attempting to multiply"):
            inp1 * inp2
        # cosmo_factors both present
        inp = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res = inp * inp
        assert res.to_value(u.kpc**2) == 4
        assert res.comoving is False
        assert res.cosmo_factor == inp.cosmo_factor**2

    def test_dividing_ufunc(self):
        """Test the _divide_cosmo_factor wrapper."""
        inp = cosmo_array(
            [2.0],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res = inp / inp
        assert res.to_value(u.dimensionless) == 1  # also ensures units ok
        assert res.comoving is False
        assert res.cosmo_factor == inp.cosmo_factor**0

    def test_return_without_ufunc(self):
        """Test the _return_without_cosmo_factor wrapper."""
        # 1 argument
        inp = cosmo_array(
            [1],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res = np.logical_not(inp)
        assert res == np.logical_not(1)
        assert isinstance(res, np.ndarray) and not isinstance(res, u.unyt_array)
        # 2 arguments, both cosmo_array
        inp = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res = np.logaddexp(inp, inp)
        assert res == np.logaddexp(2, 2)
        assert isinstance(res, np.ndarray) and not isinstance(res, u.unyt_array)
        # 2 arguments, mismatched cosmo_factor
        inp1 = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        inp2 = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=0.5),
        )
        with pytest.raises(
            ValueError, match="Arguments have cosmo_factors that differ"
        ):
            np.logaddexp(inp1, inp2)
        # 2 arguments, one missing comso_factor
        inp1 = cosmo_array([2], u.kpc, comoving=False)
        inp2 = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        with pytest.raises(
            ValueError, match="Arguments have cosmo_factors that differ"
        ):
            np.logaddexp(inp1, inp2)
        # 2 arguments, two missing comso_factor
        inp1 = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        inp2 = cosmo_array([2], u.kpc, comoving=False)
        with pytest.raises(
            ValueError, match="Arguments have cosmo_factors that differ"
        ):
            np.logaddexp(inp1, inp2)
        assert res == np.logaddexp(2, 2)
        assert isinstance(res, np.ndarray) and not isinstance(res, u.unyt_array)
        # 2 arguments, one not cosmo_array
        inp1 = u.unyt_array([2], u.kpc)
        inp2 = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        with pytest.warns(RuntimeWarning, match="Mixing arguments"):
            res = np.logaddexp(inp1, inp2)
        assert res == np.logaddexp(2, 2)
        assert isinstance(res, np.ndarray) and not isinstance(res, u.unyt_array)
        # 2 arguments, two not cosmo_array
        inp1 = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        inp2 = u.unyt_array([2], u.kpc)
        with pytest.warns(RuntimeWarning, match="Mixing arguments"):
            res = np.logaddexp(inp1, inp2)
        assert res == np.logaddexp(2, 2)
        assert isinstance(res, np.ndarray) and not isinstance(res, u.unyt_array)

    def test_sqrt_ufunc(self):
        """Test the _sqrt_cosmo_factor wrapper."""
        inp = cosmo_array(
            [4],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res = np.sqrt(inp)
        assert res.to_value(u.kpc**0.5) == 2  # also ensures units ok
        assert res.comoving is False
        assert res.cosmo_factor == inp.cosmo_factor**0.5

    def test_square_ufunc(self):
        """Test the _square_cosmo_factor wrapper."""
        inp = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res = np.square(inp)
        assert res.to_value(u.kpc**2) == 4  # also ensures units ok
        assert res.comoving is False
        assert res.cosmo_factor == inp.cosmo_factor**2

    def test_cbrt_ufunc(self):
        """Test the _cbrt_cosmo_factor wrapper."""
        inp = cosmo_array(
            [8],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res = np.cbrt(inp)
        assert res.to_value(u.kpc ** (1.0 / 3.0)) == 2  # also ensures units ok
        assert res.comoving is False
        assert res.cosmo_factor == inp.cosmo_factor ** (1.0 / 3.0)

    def test_reciprocal_ufunc(self):
        """Test the _reciprocal_cosmo_factor wrapper."""
        inp = cosmo_array(
            [2.0],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res = np.reciprocal(inp)
        assert res.to_value(u.kpc**-1) == 0.5  # also ensures units ok
        assert res.comoving is False
        assert res.cosmo_factor == inp.cosmo_factor**-1

    def test_passthrough_ufunc(self):
        """Test the _passthrough_cosmo_factor wrapper."""
        # 1 argument
        inp = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res = np.negative(inp)
        assert res.to_value(u.kpc) == -2
        assert res.comoving is False
        assert res.cosmo_factor == inp.cosmo_factor
        # 2 argument, matching
        inp = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res = np.copysign(inp, inp)
        assert res.to_value(u.kpc) == inp.to_value(u.kpc)
        assert res.comoving is False
        assert res.cosmo_factor == inp.cosmo_factor
        # 2 argument, not matching
        inp1 = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        inp2 = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=0.5),
        )
        with pytest.raises(
            ValueError, match="Arguments have cosmo_factors that differ"
        ):
            np.copysign(inp1, inp2)

    def test_arctan2_ufunc(self):
        """Test the _arctan2_cosmo_factor wrapper."""
        inp = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res = np.arctan2(inp, inp)
        assert res.to_value(u.dimensionless) == np.arctan2(2, 2)
        assert res.comoving is False
        assert res.cosmo_factor.a_factor == 1  # also ensures cosmo_factor present

    def test_comparison_ufunc(self):
        """Test the _comparison_cosmo_factor wrapper."""
        inp1 = cosmo_array(
            [1],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        inp2 = cosmo_array(
            [2],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res = inp1 < inp2
        assert res.all()
        assert isinstance(res, np.ndarray) and not isinstance(res, u.unyt_array)

    def test_out_arg(self):
        """Test that our helpers can handle functions with an ``out`` kwarg."""
        inp = cosmo_array(
            [1],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        out = cosmo_array([np.nan], u.dimensionless, comoving=True)
        np.abs(inp, out=out)
        assert out.to_value(u.kpc) == np.abs(inp.to_value(u.kpc))
        assert out.comoving is False
        assert out.cosmo_factor == inp.cosmo_factor
        inp = cosmo_array(
            [1],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        # make sure we can also pass a non-cosmo type for out without crashing
        out = np.array([np.nan])
        np.abs(inp, out=out)
        assert out == np.abs(inp.to_value(u.kpc))

    def test_reduce_multiply(self):
        """Test that we can handle the reduce method for the multiply ufunc."""
        inp = cosmo_array(
            [[1, 2], [3, 4]],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=0.5),
        )
        res = np.multiply.reduce(inp, axis=0)
        np.testing.assert_allclose(res.to_value(u.kpc**2), np.array([3.0, 8.0]))
        assert res.comoving is False
        assert res.cosmo_factor == inp.cosmo_factor**2

    def test_reduce_divide(self):
        """Test that we can handle the reduce method for the divide ufunc."""
        inp = cosmo_array(
            [[1.0, 2.0], [1.0, 4.0], [1.0, 1.0]],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=0.5),
        )
        res = np.divide.reduce(inp, axis=0)
        np.testing.assert_allclose(res.to_value(u.kpc**-1), np.array([1.0, 0.5]))
        assert res.comoving is False
        assert res.cosmo_factor == inp.cosmo_factor**-1

    def test_reduce_other(self):
        """Test that we can handle other ufuncs with a reduce method."""
        inp = cosmo_array(
            [[1.0, 2.0], [1.0, 2.0]],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res = np.add.reduce(inp, axis=0)
        np.testing.assert_allclose(res.to_value(u.kpc), np.array([2.0, 4.0]))
        assert res.comoving is False
        assert res.cosmo_factor == inp.cosmo_factor

    def test_multi_output(self):
        """Test that we can handle functions with multiple return values."""
        # with passthrough
        inp = cosmo_array(
            [2.5],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res1, res2 = np.modf(inp)
        assert res1.to_value(u.kpc) == 0.5
        assert res2.to_value(u.kpc) == 2.0
        assert res1.comoving is False
        assert res2.comoving is False
        assert res1.cosmo_factor == inp.cosmo_factor
        assert res2.cosmo_factor == inp.cosmo_factor
        # with return_without
        inp = cosmo_array(
            [2.5],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res1, res2 = np.frexp(inp)
        assert res1 == 0.625
        assert res2 == 2
        assert isinstance(res1, np.ndarray) and not isinstance(res1, u.unyt_array)
        assert isinstance(res2, np.ndarray) and not isinstance(res2, u.unyt_array)

    def test_multi_output_with_out_arg(self):
        """Test that we can handle multiple return values with an ``out`` kwarg."""
        # with two out arrays
        inp = cosmo_array(
            [2.5],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        out1 = cosmo_array([np.nan], u.dimensionless, comoving=True)
        out2 = cosmo_array([np.nan], u.dimensionless, comoving=True)
        np.modf(inp, out=(out1, out2))
        assert out1.to_value(u.kpc) == 0.5
        assert out2.to_value(u.kpc) == 2.0
        assert out1.comoving is False
        assert out2.comoving is False
        assert out1.cosmo_factor == inp.cosmo_factor
        assert out2.cosmo_factor == inp.cosmo_factor

    def test_comparison_with_zero(self):
        """Test that we don't warn on dangerous comparisons on zero comparison."""
        inp1 = cosmo_array(
            [1, 1, 1],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        inp2 = 0
        res = inp1 > inp2
        assert res.all()
        inp1 = cosmo_array(
            [1, 1, 1],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        inp2 = 0.5
        with pytest.warns(RuntimeWarning, match="Mixing arguments"):
            res = inp1 > inp2
        assert res.all()
        inp1 = cosmo_array(
            [1, 1, 1],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        inp2 = cosmo_array(
            [0, 0, 0],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        assert (inp1 > inp2).all()
        inp1 = cosmo_array(
            [1, 1, 1],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        inp2 = np.ones(3) * u.kpc
        with pytest.warns(RuntimeWarning, match="Mixing arguments"):
            assert (inp1 == inp2).all()
        inp1 = cosmo_array(
            [1, 1, 1],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        inp2 = np.zeros(3) * u.kpc
        assert (inp1 > inp2).all()
        inp1 = cosmo_array(
            [1, 1, 1],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        inp2 = cosmo_quantity(
            1,
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res = inp1 == inp2
        assert res.all()
        inp1 = cosmo_array(
            [1, 1, 1],
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        inp2 = cosmo_quantity(
            0,
            u.kpc,
            comoving=False,
            cosmo_factor=cosmo_factor(a**1, scale_factor=1.0),
        )
        res = inp1 > inp2
        assert res.all()


class TestComovingConversion:
    """Tests of physical/comoving conversion."""

    def test_conversion_happens(self):
        """
        Check that physical/comoving conversion happens when needed.

        Given a physical and a comoving input to e.g. addition, conversion
        should happen and we should get a correct result.
        """
        inp1 = cosmo_array(
            [1, 2, 3],
            u.kpc,
            comoving=True,
            cosmo_factor=cosmo_factor(a**1, scale_factor=0.5),
        )
        inp2 = cosmo_array(
            [1, 2, 3],
            u.Mpc,  # different units, expect conversion
            comoving=False,  # different comoving, expect conversion
            cosmo_factor=cosmo_factor(a**1, scale_factor=0.5),  # not z=0
        )
        result = inp1 + inp2
        assert np.allclose(
            result.to_comoving_value(u.kpc), np.array([2001, 4002, 6003])
        )


class TestCosmoFactorEqualityAndRegistry:
    """Tests for cosmo_factor equality and specific ufunc cosmo_factor handlers."""

    def test_cosmo_factor_equality_checks_expr(self):
        """Different exponents at a=1 must not compare equal; != works for others."""
        assert cosmo_factor(a**1, 1.0) != cosmo_factor(a**2, 1.0)
        assert cosmo_factor(a**1, 1.0) == cosmo_factor(a**1.0, 1.0)
        assert cosmo_factor.create(0.5, 0) == cosmo_factor(a**0.0, 0.5)
        assert cosmo_factor(a**1, 1.0) != "foo"
        assert not (cosmo_factor(a**1, 1.0) == "foo")

    def test_maximum_minimum_preserve(self):
        """maximum/minimum keep the cosmo_factor when one input is plain unyt."""
        ca = cosmo_array(
            [1.0, 2.0], u.Mpc, comoving=True, scale_factor=0.5, scale_exponent=1
        )
        with pytest.warns(RuntimeWarning, match="Mixing arguments"):
            res = np.maximum(1.5 * u.Mpc, ca)
        assert res.cosmo_factor == ca.cosmo_factor
        with pytest.warns(RuntimeWarning, match="Mixing arguments"):
            res = np.minimum(1.5 * u.Mpc, ca)
        assert res.cosmo_factor == ca.cosmo_factor

    def test_copysign_different_exponents(self):
        """Check copysign takes the cosmo_factor of the first argument only."""
        pos = cosmo_array(
            [1.0, 2.0], u.Mpc, comoving=True, scale_factor=0.5, scale_exponent=1
        )
        sgn = cosmo_array(
            [-1.0, 1.0], u.Mpc, comoving=True, scale_factor=0.5, scale_exponent=2
        )
        res = np.copysign(pos, sgn)
        assert np.allclose(res.to_value(u.Mpc), [-1.0, 2.0])
        assert res.cosmo_factor == pos.cosmo_factor

    def test_divmod_cosmo_factors(self):
        """Check divmod quotient is cf1/cf2 and remainder is cf1."""
        x = cosmo_array(
            [5.0, 7.0], u.Mpc, comoving=True, scale_factor=0.5, scale_exponent=1
        )
        q, r = np.divmod(x, x)
        assert q.cosmo_factor == cosmo_factor.create(0.5, 0)
        assert r.cosmo_factor == x.cosmo_factor

    def test_heaviside_no_cosmo_factor(self):
        """Heaviside output is a dimensionless step with no cosmo_factor scaling."""
        x = cosmo_array(
            [-1.0, 2.0],
            u.dimensionless,
            comoving=True,
            scale_factor=0.5,
            scale_exponent=0,
        )
        res = np.heaviside(x, x)
        assert np.allclose(np.asarray(res), [0.0, 1.0])
        assert getattr(res, "cosmo_factor", None) in (None, cosmo_factor(None, None))

    def test_exception_args(self):
        """Custom exceptions forward their message to Exception.__init__."""
        from swiftsimio.objects import (
            InvalidConversionError,
            InvalidSnapshot,
            InvalidCosmoUnit,
        )

        for exc_cls in (
            InvalidConversionError,
            InvalidScaleFactor,
            InvalidSnapshot,
            InvalidCosmoUnit,
        ):
            exc = exc_cls("msg")
            assert exc.args[0] == "msg"
            assert "msg" in str(exc)


class TestNumpyCosmoFactorPropagation:
    """Check cosmo_factor (and unit) propagation for specific numpy functions."""

    def _ca(self, x: np.ndarray, exp: float = 1) -> cosmo_array:
        """
        Make a comoving test array.

        Parameters
        ----------
        x : np.ndarray
            The values.

        exp : float
            The scale factor exponent.

        Returns
        -------
        cosmo_array
            The test array.
        """
        return cosmo_array(
            x, u.Mpc, comoving=True, scale_factor=0.5, scale_exponent=exp
        )

    def test_var(self):
        """Variance has squared units and cosmo_factor."""
        res = np.var(self._ca(np.arange(4.0)))
        assert res.units == u.Mpc**2
        assert res.cosmo_factor == cosmo_factor.create(0.5, 2)

    def test_fft(self):
        """FFTs preserve units and cosmo_factor."""
        for func in (np.fft.fft, np.fft.ifft, np.fft.rfft):
            res = func(self._ca(np.arange(4.0)))
            assert res.units == u.Mpc
            assert res.cosmo_factor == cosmo_factor.create(0.5, 1)

    def test_einsum(self):
        """Einsum multiplies operand units and cosmo_factors."""
        x = self._ca(np.array([1.0, 2.0]))
        v = cosmo_array(
            [3.0, 4.0], u.km / u.s, comoving=True, scale_factor=0.5, scale_exponent=0
        )
        res = np.einsum("i,i->", x, x)
        assert res.units == u.Mpc**2
        assert res.cosmo_factor == cosmo_factor.create(0.5, 2)
        assert np.isclose(res.to_value(u.Mpc**2), 5.0)
        res = np.einsum("i,i->", x, v)
        assert res.units == u.Mpc * u.km / u.s
        assert res.cosmo_factor == cosmo_factor.create(0.5, 1)

    def test_det_batched(self):
        """Batched determinants scale with the matrix size, not the batch size."""
        res = np.linalg.det(self._ca(np.tile(2 * np.eye(2), (5, 1, 1))))
        assert res.shape == (5,)
        assert res.units == u.Mpc**2
        assert res.cosmo_factor == cosmo_factor.create(0.5, 2)
        assert np.allclose(res.to_value(u.Mpc**2), 4.0)

    def test_svd_singular_values(self):
        """Singular values from svd carry cosmo attributes."""
        U, S, Vh = np.linalg.svd(self._ca(np.eye(2)))
        assert isinstance(S, cosmo_array)
        assert S.cosmo_factor == cosmo_factor.create(0.5, 1)
        assert S.comoving is True

    def test_prod(self):
        """Prod handles empty reductions and axis tuples."""
        res = np.prod(self._ca(np.empty((0, 3))), axis=1)
        assert res.shape == (0,)
        assert res.units == u.Mpc**3
        assert res.cosmo_factor == cosmo_factor.create(0.5, 3)
        res = np.prod(self._ca(np.full((2, 3), 2.0)), axis=(0, 1))
        assert res.units == u.Mpc**6
        assert res.cosmo_factor == cosmo_factor.create(0.5, 6)
        assert np.isclose(res.to_value(u.Mpc**6), 64.0)

    @pytest.mark.parametrize("density", (False, True))
    def test_histogramdd_bin_cosmo_factors(self, density):
        """Each histogramdd bin-edge array keeps its own dimension's cosmo_factor."""
        x = self._ca(np.array([1.0, 2.0, 3.0]), exp=1)
        v = self._ca(np.array([1.0, 2.0, 3.0]), exp=0)
        _, (e0, e1) = np.histogramdd([x, v], bins=2, density=density)
        assert e0.cosmo_factor == cosmo_factor.create(0.5, 1)
        assert e1.cosmo_factor == cosmo_factor.create(0.5, 0)

    def test_histogram2d_density_mixed_comoving(self):
        """With density=True, bin edges are labelled with the coerced comoving state."""
        x = self._ca(np.array([1.0, 2.0, 3.0]))
        y = cosmo_array(
            [1.0, 2.0, 3.0], u.Mpc, comoving=False, scale_factor=0.5, scale_exponent=1
        )
        _, xedges, yedges = np.histogram2d(x, y, bins=2, density=True)
        assert yedges.comoving is True
        assert np.allclose(yedges.to_physical_value(u.Mpc), [1.0, 2.0, 3.0])
