"""Shared fixtures for surrogate tests."""

import pytest


@pytest.fixture
def onnx_file(tmp_path):
    """Return a builder that saves an input-``x``, output-``y`` graph as ``.onnx``.

    The builder takes ``nodes`` (``onnx.helper.make_node`` results),
    ``input_shape``, ``initializers`` (``{name: numpy array}``), ``outputs``
    (graph output names) and ``elem_type`` (the input's ONNX dtype), and
    returns the saved file's path as a string.
    """
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    def build(
        nodes,
        input_shape=(1,),
        initializers=None,
        outputs=("y",),
        elem_type=TensorProto.DOUBLE,
    ):
        graph = helper.make_graph(
            nodes,
            "test_graph",
            [helper.make_tensor_value_info("x", elem_type, list(input_shape))],
            [helper.make_tensor_value_info(name, elem_type, ["n"]) for name in outputs],
            initializer=[
                numpy_helper.from_array(value, name)
                for name, value in (initializers or {}).items()
            ],
        )
        model = helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("", 17),
                helper.make_opsetid("ai.onnx.ml", 3),
            ],
        )
        path = tmp_path / f"model_{len(list(tmp_path.glob('*.onnx')))}.onnx"
        onnx.save(model, path)
        return str(path)

    return build
