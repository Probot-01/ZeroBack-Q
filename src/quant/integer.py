"""Integer path for the fake-quant vs integer agreement check (plan 1.9, P17, gate G13).

`integer_onnx(qm, example, path)` writes an ONNX model of a statically calibrated QuantModel
(INT8, per-tensor activations, as on hardware: Eq. 44) in which every quantized convolution
runs on integers in ONNX Runtime:

    QuantizeLinear(x; s_x, z_x) -> uint8 codes
    ConvInteger(codes, W_q; z_x, 128) -> int32 accumulators (W_q: the int8 weight codes + 128)
    Cast -> float, Mul by s_x * s_w (per output channel), Add the folded bias

The simulation computes the same convolution in float on the dequantized codes, so the two
agree up to float rounding: a code that sits on a rounding boundary may flip by one, and a
flip propagates. Everything outside the convolutions (SiLU, concatenation, upsampling, the
detection decode) stays FP32, as in the simulation (quant/PLACEMENT.md).

`IntegerModel` runs such files (one per input size) and looks like the model to
`train.models.detect`/`segment`, so the same prediction and scoring code serves both paths.
`layer_check` runs each convolution alone on the simulation's own input, so a difference there
is the arithmetic itself, not a flip carried in from an earlier layer.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .affine import weight_params
from .qmodel import QuantModel

CODE_PREFIX = "code::"            # graph outputs holding each quantizer's uint8 codes


def weight_codes(w: torch.Tensor, bits: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """int8 codes and per-output-channel scales of `affine.fake_quant_weight`."""
    scale, _ = weight_params(w, bits)
    half = 2 ** (bits - 1) - 1
    s = scale.reshape(-1, *([1] * (w.dim() - 1)))
    q = torch.clamp(torch.round(w.detach() / s), -half, half)
    return q.cpu().numpy().astype(np.int8), scale.detach().cpu().numpy().astype(np.float32)


def check_supported(qm: QuantModel) -> None:
    for n, q in qm.qconvs.items():
        a = q.act
        if a.mode != "static" or not q.quant_weights:
            raise ValueError(f"{n}: the integer path needs static PTQ with quantized weights "
                             f"(mode {a.mode!r}, weights {q.quant_weights})")
        if a.per_channel or a.bits != 8 or q.weight_bits != 8:
            raise ValueError(f"{n}: the integer path is INT8 per-tensor only (Eq. 44; INT4 runs "
                             "in simulation only, P15)")
        if q.conv.padding_mode != "zeros":
            raise ValueError(f"{n}: padding mode {q.conv.padding_mode!r} not supported")


def _attrs(conv: nn.Conv2d) -> dict:
    pad = conv.padding
    if isinstance(pad, str):
        raise ValueError(f"string padding {pad!r} not supported")
    return {"kernel_shape": list(conv.kernel_size), "strides": list(conv.stride),
            "dilations": list(conv.dilation), "group": conv.groups,
            "pads": [pad[0], pad[1], pad[0], pad[1]]}


def _conv_nodes(q, name: str, x: str, y: str) -> tuple[list, list]:
    """ONNX nodes and initializers computing QConv2d `q` on integers, from float tensor x to
    float tensor y; the uint8 codes are tensor CODE_PREFIX + name."""
    from onnx import TensorProto, helper, numpy_helper
    a, conv = q.act, q.conv
    s_x = float(a.scale.reshape(-1)[0])
    z_x = int(a.zero.reshape(-1)[0])
    wq, s_w = weight_codes(conv.weight, q.weight_bits)
    mult = (np.float32(s_x) * s_w).reshape(1, -1, 1, 1).astype(np.float32)
    bias = (conv.bias.detach().cpu().numpy() if conv.bias is not None
            else np.zeros(conv.out_channels, np.float32)).reshape(1, -1, 1, 1).astype(np.float32)
    p = f"q::{name}"
    inits = [numpy_helper.from_array(np.array(s_x, np.float32), f"{p}::s_x"),
             numpy_helper.from_array(np.array(z_x, np.uint8), f"{p}::z_x"),
             # weights as uint8 with zero point 128: the int8 codes shifted, exactly. ONNX
             # Runtime's u8 x s8 kernels on x86 CPUs without VNNI add pairs of products in
             # int16 and can saturate (255 * 127 * 2 > 32767); its u8 x u8 kernels do not.
             numpy_helper.from_array((wq.astype(np.int16) + 128).astype(np.uint8), f"{p}::w"),
             numpy_helper.from_array(np.array(128, np.uint8), f"{p}::z_w"),
             numpy_helper.from_array(mult, f"{p}::mult"),
             numpy_helper.from_array(bias, f"{p}::bias")]
    code = CODE_PREFIX + name
    nodes = [
        helper.make_node("QuantizeLinear", [x, f"{p}::s_x", f"{p}::z_x"], [code],
                         name=f"{p}::quant"),
        helper.make_node("ConvInteger", [code, f"{p}::w", f"{p}::z_x", f"{p}::z_w"],
                         [f"{p}::acc"], name=f"{p}::conv", **_attrs(conv)),
        helper.make_node("Cast", [f"{p}::acc"], [f"{p}::accf"], to=TensorProto.FLOAT,
                         name=f"{p}::cast"),
        helper.make_node("Mul", [f"{p}::accf", f"{p}::mult"], [f"{p}::scaled"], name=f"{p}::mul"),
        helper.make_node("Add", [f"{p}::scaled", f"{p}::bias"], [y], name=f"{p}::add"),
    ]
    return nodes, inits


def _weight_key(w: np.ndarray) -> tuple:
    return w.shape, hash(np.ascontiguousarray(w, np.float32).tobytes())


def _weight_index(qm: QuantModel) -> dict:
    """Exported Conv nodes are found by their (folded) weights, since the exporter may rename
    the initializers."""
    idx = {}
    for n, q in qm.qconvs.items():
        k = _weight_key(q.conv.weight.detach().cpu().numpy())
        if k in idx:
            raise ValueError(f"{n} and {idx[k]} have identical weights; cannot tell them apart")
        idx[k] = n
    return idx


def integer_onnx(qm: QuantModel, example: torch.Tensor, path: str | Path,
                 codes: bool = False, opset: int = 17) -> Path:
    """Write the integer model of `qm` (static, INT8 per-tensor) to `path`. `example` fixes the
    input shape (batch 1). codes=True also exposes every quantizer's codes as graph outputs
    named CODE_PREFIX + quantizer name."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    check_supported(qm)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plain = copy.deepcopy(qm).cpu().eval()
    plain.set_mode("fp32", weights=False)          # export the folded FP32 graph, then rewrite
    tmp = path.with_suffix(".fp32.onnx")
    torch.onnx.export(plain, (example[:1].cpu(),), str(tmp), opset_version=opset, dynamo=False,
                      input_names=["input"], do_constant_folding=True)
    model = onnx.load(str(tmp))
    tmp.unlink()

    inits = {i.name: i for i in model.graph.initializer}
    by_weight = _weight_index(qm)
    nodes, new_inits, drop, seen = [], [], set(), set()
    for node in model.graph.node:
        name = None
        if node.op_type == "Conv" and node.input[1] in inits:
            name = by_weight.get(_weight_key(numpy_helper.to_array(inits[node.input[1]])))
        if name is None:
            nodes.append(node)
            continue
        n_, i_ = _conv_nodes(qm.qconvs[name], name, node.input[0], node.output[0])
        nodes += n_
        new_inits += i_
        drop.update(node.input[1:])
        seen.add(name)
    missing = set(qm.qconvs) - seen
    if missing:
        raise ValueError(f"convolutions not found in the exported graph: {sorted(missing)[:5]}")

    used = {i for n in nodes for i in n.input}
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    keep = [i for n, i in inits.items() if n not in drop or n in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(keep + new_inits)
    if codes:
        model.graph.output.extend(helper.make_tensor_value_info(CODE_PREFIX + n, TensorProto.UINT8,
                                                                [None] * 4) for n in qm.qconvs)
    model.ir_version = min(model.ir_version, 8)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _session(model):
    import onnxruntime as ort
    return ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])


def layer_sessions(qm: QuantModel, opset: int = 17) -> dict:
    """One ONNX Runtime session per quantized convolution: float input -> codes, output."""
    import onnx
    from onnx import TensorProto, helper
    check_supported(qm)
    out = {}
    for name, q in qm.qconvs.items():
        nodes, inits = _conv_nodes(q, name, "x", "y")
        g = helper.make_graph(
            nodes, "conv", [helper.make_tensor_value_info("x", TensorProto.FLOAT, list("nchw"))],
            [helper.make_tensor_value_info(CODE_PREFIX + name, TensorProto.UINT8, [None] * 4),
             helper.make_tensor_value_info("y", TensorProto.FLOAT, [None] * 4)], inits)
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
        m.ir_version = 8
        onnx.checker.check_model(m)
        out[name] = _session(m)
    return out


@torch.no_grad()
def layer_check(qm: QuantModel, x: torch.Tensor, sessions: dict) -> dict[str, dict]:
    """Each convolution on its own, fed the simulation's own input (so differences cannot
    propagate): codes of QuantizeLinear vs the simulation's codes, and the integer convolution's
    output vs the simulation's float convolution of the same codes."""
    from .affine import quantize
    ins, outs, hooks = {}, {}, []

    def keep(n):
        def hook(m, i, o):
            ins[n], outs[n] = i[0].detach().cpu().clone(), o.detach().cpu().clone()
        return hook

    for name, q in qm.qconvs.items():
        hooks.append(q.register_forward_hook(keep(name)))
    try:
        qm(x)
    finally:
        for h in hooks:
            h.remove()
    res = {}
    for name, sess in sessions.items():
        a = qm.qconvs[name].act
        t = ins[name]
        codes, y = sess.run(None, {"x": t.numpy()})
        sim = quantize(t, a.scale.cpu(), a.zero.cpu(), a.bits).to(torch.uint8).numpy()
        n, flips, dmax = code_flips(sim, codes)
        ref = outs[name].numpy()
        err = float(np.abs(ref - y).max()) if ref.size else 0.0
        res[name] = {"elements": n, "code_flips": flips, "max_code_diff": dmax,
                     "max_abs_err": err, "max_rel_err": err / max(float(np.abs(ref).max()), 1e-12)}
    return res


class IntegerModel(nn.Module):
    """The integer path of a calibrated QuantModel, run by ONNX Runtime (CPU) and callable like
    the PyTorch model, so `train.models.detect`/`segment` and `pilot.run.predict` serve both
    paths. The ONNX graph is written once per input size (batch 1) into `work_dir`. Returns the
    first graph output, or a tuple when the model has several, as torch tensors. With
    codes=True the uint8 codes of the last image are kept in `last_codes`."""

    def __init__(self, qm: QuantModel, work_dir: str | Path, codes: bool = False,
                 threads: int | None = None):
        super().__init__()
        check_supported(qm)
        self.qm = copy.deepcopy(qm).cpu().eval()
        self.work_dir, self.codes, self.threads = Path(work_dir), codes, threads
        self.sessions: dict[tuple, object] = {}
        self._device = nn.Parameter(torch.zeros(1), requires_grad=False)   # for detect()
        self.last_codes: dict[str, np.ndarray] = {}

    def session(self, x: torch.Tensor):
        key = tuple(x.shape[1:])
        if key not in self.sessions:
            import onnxruntime as ort
            name = "x".join(map(str, key)) + ".onnx"
            path = integer_onnx(self.qm, x[:1].cpu(), self.work_dir / name, codes=self.codes)
            opts = ort.SessionOptions()
            if self.threads:
                opts.intra_op_num_threads = self.threads
            sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            self.sessions[key] = (sess, sess.get_inputs()[0].name,
                                  [o.name for o in sess.get_outputs()])
        return self.sessions[key]

    def forward(self, x: torch.Tensor):
        outs = []
        for i in range(x.shape[0]):
            sess, inp, names = self.session(x)
            res = sess.run(None, {inp: x[i:i + 1].detach().cpu().float().numpy()})
            outs.append([r for n, r in zip(names, res) if not n.startswith(CODE_PREFIX)])
            self.last_codes = {n[len(CODE_PREFIX):]: r for n, r in zip(names, res)
                               if n.startswith(CODE_PREFIX)}
        main = [torch.from_numpy(np.concatenate([o[k] for o in outs])) for k in range(len(outs[0]))]
        return main[0] if len(main) == 1 else tuple(main)


def torch_codes(qm: QuantModel, x: torch.Tensor) -> tuple[object, dict[str, np.ndarray]]:
    """Run the fake-quant model on x and return (output, {quantizer: uint8 codes}) - the codes
    the simulation feeds each convolution, for comparison with the integer graph's."""
    from .affine import quantize
    codes: dict[str, np.ndarray] = {}

    def tap(name, t, a_of=qm.quantizers()):
        a = a_of[name]
        codes[name] = quantize(t, a.scale, a.zero, a.bits).to(torch.uint8).cpu().numpy()

    for a in qm.quantizers().values():
        a.tap = tap
    try:
        with torch.no_grad():
            out = qm(x)
    finally:
        for a in qm.quantizers().values():
            a.tap = None
    return out, codes


def code_flips(a: np.ndarray, b: np.ndarray) -> tuple[int, int, int]:
    """(elements, elements that differ, largest difference) between two code arrays."""
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return int(d.size), int((d > 0).sum()), int(d.max()) if d.size else 0

