"""Tests for OnnxDriver: loading, the differentiability guardrails, derivatives."""

import logging

import numpy as np
import pytest

from flexcore.exceptions import FlexConfigError

pytestmark = [pytest.mark.unit, pytest.mark.needs_onnx2torch]


def _driver(path, n_inputs=1):
    """Construct an OnnxDriver, importing it only once the marker allows it."""
    from flexops.surrogates.drivers.onnx_driver import OnnxDriver

    return OnnxDriver(path, n_inputs=n_inputs)


def _cube(onnx_file):
    """A graph computing ``x ** 3``."""
    from onnx import helper

    return onnx_file(
        [helper.make_node("Pow", ["x", "three"], ["y"])],
        initializers={"three": np.array(3.0)},
    )


def _warnings(caplog, call):
    """Run ``call`` and return the warning messages the driver module logged."""
    logger = logging.getLogger("flexops.surrogates.drivers.onnx_driver")
    logger.addHandler(caplog.handler)
    try:
        call()
    finally:
        logger.removeHandler(caplog.handler)
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_cube_value_gradient_and_hessian_are_exact(onnx_file):
    driver = _driver(_cube(onnx_file))
    x = np.array([2.0])

    assert driver.evaluate(x) == pytest.approx(8.0, abs=1e-12)
    np.testing.assert_allclose(driver.jacobian(x), [12.0], atol=1e-12)
    np.testing.assert_allclose(driver.hessian(x), [[12.0]], atol=1e-12)


def test_batched_float32_mlp_has_float64_accurate_derivatives(onnx_file):
    from onnx import TensorProto, helper

    rng = np.random.default_rng(0)
    w1 = rng.normal(size=(2, 4)).astype(np.float32)
    b1 = rng.normal(size=(4,)).astype(np.float32)
    w2 = rng.normal(size=(4, 1)).astype(np.float32)
    path = onnx_file(
        [
            helper.make_node("Gemm", ["x", "w1", "b1"], ["h"]),
            helper.make_node("Tanh", ["h"], ["a"]),
            helper.make_node("MatMul", ["a", "w2"], ["y"]),
        ],
        input_shape=(1, 2),
        initializers={"w1": w1, "b1": b1, "w2": w2},
        elem_type=TensorProto.FLOAT,
    )
    driver = _driver(path, n_inputs=2)
    x = np.array([0.3, -0.7])

    w1, b1, w2 = (a.astype(float) for a in (w1, b1, w2.ravel()))
    t = np.tanh(x @ w1 + b1)
    assert driver.evaluate(x) == pytest.approx(t @ w2, abs=1e-12)
    np.testing.assert_allclose(driver.jacobian(x), w1 @ (w2 * (1 - t**2)), atol=1e-12)
    expected_hessian = w1 @ np.diag(w2 * -2 * t * (1 - t**2)) @ w1.T
    np.testing.assert_allclose(driver.hessian(x), expected_hessian, atol=1e-12)


def _attention_block(onnx_file, n, d=4):
    """A one-head self-attention block over ``n`` one-feature tokens, with LayerNorm."""
    from onnx import helper

    rng = np.random.default_rng(1)
    weights = {
        name: rng.normal(size=shape) * 0.5
        for name, shape in {
            "w_embed": (1, d),
            "w_q": (d, d),
            "w_k": (d, d),
            "w_v": (d, d),
            "w_out": (d, 1),
        }.items()
    }
    return onnx_file(
        [
            helper.make_node("Unsqueeze", ["x", "last_axis"], ["tokens"]),
            helper.make_node("MatMul", ["tokens", "w_embed"], ["embedded"]),
            helper.make_node(
                "LayerNormalization", ["embedded", "ln_scale", "ln_bias"], ["h"]
            ),
            helper.make_node("MatMul", ["h", "w_q"], ["q"]),
            helper.make_node("MatMul", ["h", "w_k"], ["k"]),
            helper.make_node("MatMul", ["h", "w_v"], ["v"]),
            helper.make_node("Transpose", ["k"], ["k_t"], perm=[0, 2, 1]),
            helper.make_node("MatMul", ["q", "k_t"], ["scores"]),
            helper.make_node("Softmax", ["scores"], ["attention"], axis=-1),
            helper.make_node("MatMul", ["attention", "v"], ["mixed"]),
            helper.make_node("ReduceMean", ["mixed"], ["pooled"], axes=[1]),
            helper.make_node("MatMul", ["pooled", "w_out"], ["y"]),
        ],
        input_shape=(1, n),
        initializers={
            **weights,
            "last_axis": np.array([-1], dtype=np.int64),
            "ln_scale": np.ones(d),
            "ln_bias": np.zeros(d),
        },
    )


def test_attention_block_derivatives_match_finite_differences(onnx_file):
    n = 3
    driver = _driver(_attention_block(onnx_file, n), n_inputs=n)
    x = np.array([0.2, -0.4, 0.9])
    step = 1e-5

    fd_gradient = [
        (driver.evaluate(x + step * e) - driver.evaluate(x - step * e)) / (2 * step)
        for e in np.eye(n)
    ]
    fd_hessian = np.array(
        [
            (driver.jacobian(x + step * e) - driver.jacobian(x - step * e)) / (2 * step)
            for e in np.eye(n)
        ]
    )
    hessian = driver.hessian(x)

    np.testing.assert_allclose(driver.jacobian(x), fd_gradient, atol=1e-7)
    np.testing.assert_allclose(hessian, fd_hessian, atol=1e-6)
    np.testing.assert_allclose(hessian, hessian.T, atol=1e-12)


def test_output_disconnected_from_the_input_is_rejected(onnx_file):
    from onnx import TensorProto, helper

    path = onnx_file(
        [
            helper.make_node("Shape", ["x"], ["shape"]),
            helper.make_node("Cast", ["shape"], ["y"], to=TensorProto.DOUBLE),
        ]
    )
    driver = _driver(path)

    with pytest.raises(FlexConfigError, match="not differentiable"):
        driver.check_differentiable(np.array([1.0]))


@pytest.mark.parametrize("op", ["Round", "Ceil", "ArgMax"])
def test_piecewise_constant_op_is_rejected_by_name(onnx_file, op):
    from onnx import helper

    path = onnx_file([helper.make_node(op, ["x"], ["y"])])

    with pytest.raises(FlexConfigError, match=f"not differentiable.*{op}"):
        _driver(path)


def test_ai_onnx_ml_node_is_rejected(onnx_file):
    from onnx import helper

    path = onnx_file(
        [helper.make_node("TreeEnsembleRegressor", ["x"], ["y"], domain="ai.onnx.ml")]
    )

    with pytest.raises(FlexConfigError, match="TreeEnsembleRegressor"):
        _driver(path)


def test_unsupported_op_names_the_op(onnx_file):
    from onnx import helper

    path = onnx_file([helper.make_node("Asinh", ["x"], ["y"])])

    with pytest.raises(FlexConfigError, match="Asinh"):
        _driver(path)


def test_wrong_input_size_raises(onnx_file):
    from onnx import helper

    path = onnx_file([helper.make_node("ReduceSum", ["x"], ["y"])], input_shape=(3,))

    with pytest.raises(FlexConfigError, match="input_variables") as info:
        _driver(path, n_inputs=1)
    assert info.value.field == "input_variables"


def test_two_graph_outputs_raise(onnx_file):
    from onnx import helper

    path = onnx_file(
        [
            helper.make_node("Identity", ["x"], ["y"]),
            helper.make_node("Neg", ["x"], ["z"]),
        ],
        outputs=("y", "z"),
    )

    with pytest.raises(FlexConfigError) as info:
        _driver(path)
    assert info.value.field == "output_variables"


def test_non_scalar_output_raises_at_the_probe(onnx_file):
    from onnx import helper

    path = onnx_file([helper.make_node("Identity", ["x"], ["y"])], input_shape=(2,))
    driver = _driver(path, n_inputs=2)

    with pytest.raises(FlexConfigError, match="one scalar"):
        driver.check_differentiable(np.array([1.0, 2.0]))


def test_missing_file_raises_on_model_path(tmp_path):
    with pytest.raises(FlexConfigError) as info:
        _driver(str(tmp_path / "missing.onnx"))
    assert info.value.field == "model_path"


def test_infinite_gradient_at_the_probe_warns_without_raising(onnx_file, caplog):
    from onnx import helper

    driver = _driver(onnx_file([helper.make_node("Sqrt", ["x"], ["y"])]))

    messages = _warnings(caplog, lambda: driver.check_differentiable(np.array([0.0])))

    assert any("non-finite gradient" in m for m in messages)


def test_zero_gradient_at_the_probe_warns_without_raising(onnx_file, caplog):
    from onnx import helper

    driver = _driver(onnx_file([helper.make_node("Relu", ["x"], ["y"])]))

    messages = _warnings(caplog, lambda: driver.check_differentiable(np.array([-1.0])))

    assert any("zero gradient" in m for m in messages)
