"""An ``ExternalModelDriver`` that converts an ONNX graph to PyTorch for derivatives."""

import enum
import math

import numpy as np
import onnx
import torch
from google.protobuf.message import DecodeError
from onnx2torch import convert

from flexcore.exceptions import FlexConfigError
from flexcore.logger import get_logger
from flexops.surrogates.grey_box import ExternalFramework, ExternalModelDriver

_log = get_logger(__name__)


class NonDifferentiableOp(enum.StrEnum):
    """ONNX ops with a piecewise-constant output: zero or undefined gradient."""

    ROUND = "Round"
    FLOOR = "Floor"
    CEIL = "Ceil"
    SIGN = "Sign"
    ARGMAX = "ArgMax"
    ARGMIN = "ArgMin"


class OnnxDriver(ExternalModelDriver):
    """Evaluates an ONNX model and its exact first and second derivatives via torch."""

    framework = ExternalFramework.ONNX

    def __init__(self, model_path: str, n_inputs: int) -> None:
        """Load, check and convert the ``.onnx`` file at ``model_path``.

        Args:
            model_path: Path to a ``.onnx`` file with one input tensor and one
                single-element output.
            n_inputs: Number of scalar inputs the model takes.

        Raises:
            FlexConfigError: If the file can't be read or isn't a valid ONNX
                model, uses a non-differentiable or unconvertible op, or its
                input or output count doesn't match.
        """
        super().__init__(model_path, n_inputs)
        try:
            model = onnx.load(model_path)
            onnx.checker.check_model(model)
        except (OSError, DecodeError, onnx.checker.ValidationError) as exc:
            raise FlexConfigError(
                f"Could not load ONNX model {model_path!r}: {exc}",
                field="model_path",
                value=model_path,
            ) from exc

        # shortcut: top-level nodes only, not If subgraphs; recurse if those appear.
        blocked = sorted(
            {
                node.op_type
                for node in model.graph.node
                if node.op_type in set(NonDifferentiableOp)
                or node.domain == "ai.onnx.ml"
            }
        )
        if blocked:
            raise FlexConfigError(
                f"model {model_path!r} is not differentiable: it uses {blocked}, "
                "whose gradient is zero or undefined, so the optimizer can't use "
                "it. Tree ensembles and rounding/arg-max ops aren't supported.",
                field="model_path",
                value=blocked,
            )

        weights = {tensor.name for tensor in model.graph.initializer}
        inputs = [i for i in model.graph.input if i.name not in weights]
        if len(inputs) != 1:
            raise FlexConfigError(
                f"model {model_path!r} must take one input tensor, got "
                f"{[i.name for i in inputs]}.",
                field="input_variables",
            )
        # A dynamic (named) dimension has dim_value 0; treat it as a batch of 1.
        self._shape = tuple(
            dim.dim_value or 1 for dim in inputs[0].type.tensor_type.shape.dim
        )
        if math.prod(self._shape) != n_inputs:
            raise FlexConfigError(
                f"model {model_path!r} takes {math.prod(self._shape)} input(s) "
                f"but 'input_variables' declares {n_inputs} input(s).",
                field="input_variables",
                value=n_inputs,
            )
        if len(model.graph.output) != 1:
            raise FlexConfigError(
                f"model {model_path!r} must have one output, got "
                f"{[o.name for o in model.graph.output]}.",
                field="output_variables",
            )

        try:
            module = convert(model)
        except NotImplementedError as exc:
            raise FlexConfigError(
                f"model {model_path!r} uses an ONNX op that can't be converted "
                f"to PyTorch: {exc}",
                field="model_path",
                value=model_path,
            ) from exc
        self._module = module.double().eval()

    def _as_tensor(self, x: np.ndarray) -> torch.Tensor:
        """Convert ``x`` to a flat float64 tensor."""
        return torch.as_tensor(np.asarray(x, dtype=float))

    def _output(self, t: torch.Tensor) -> torch.Tensor:
        """Run the module on ``t`` reshaped to the model's input shape."""
        return self._module(t.reshape(self._shape))

    def _scalar_fn(self, t: torch.Tensor) -> torch.Tensor:
        """Run the module and normalize its output to a 0-d tensor."""
        return self._output(t).reshape(())

    def evaluate(self, x: np.ndarray) -> float:
        """Return the model's scalar output at ``x``."""
        with torch.no_grad():
            return float(self._scalar_fn(self._as_tensor(x)))

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        """Dense gradient at ``x``, shape ``(n_inputs,)``."""
        jac = torch.autograd.functional.jacobian(self._scalar_fn, self._as_tensor(x))
        return jac.reshape(self._n_inputs).detach().numpy()

    def hessian(self, x: np.ndarray) -> np.ndarray:
        """Dense full symmetric Hessian at ``x``, shape ``(n_inputs, n_inputs)``."""
        hess = torch.autograd.functional.hessian(self._scalar_fn, self._as_tensor(x))
        return hess.reshape(self._n_inputs, self._n_inputs).detach().numpy()

    def check_differentiable(self, x: np.ndarray) -> None:
        """Raise if the output is not a scalar or ignores the input; warn on bad grads.

        Args:
            x: The probe point, in the surrogate's declared input units.

        Raises:
            FlexConfigError: If the model's output at ``x`` has more than one
                element, or doesn't depend on its input through differentiable ops.
        """
        t = self._as_tensor(x).requires_grad_(True)
        output = self._output(t)
        if output.numel() != 1:
            raise FlexConfigError(
                f"model {self._model_path!r} must return one scalar, got shape "
                f"{tuple(output.shape)}.",
                field="output_variables",
            )
        gradient = None
        if output.requires_grad:
            (gradient,) = torch.autograd.grad(output.sum(), t, allow_unused=True)
        if gradient is None:
            raise FlexConfigError(
                f"model {self._model_path!r} is not differentiable: its output "
                "doesn't depend on its input through differentiable ops (e.g. it "
                "only reads the input's shape, or casts it to an integer).",
                field="model_path",
            )
        if not torch.isfinite(gradient).all():
            _log.warning(
                "model %r has a non-finite gradient at the probe point %s "
                "(expected for e.g. sqrt/log/1/x evaluated near a singularity).",
                self._model_path,
                x,
            )
        elif not gradient.any():
            _log.warning(
                "model %r has a zero gradient at the probe point %s (a dead ReLU "
                "region, or a piecewise-constant path); the optimizer may not move "
                "from it. Set 'probe_point' where the model responds to its inputs.",
                self._model_path,
                x,
            )
