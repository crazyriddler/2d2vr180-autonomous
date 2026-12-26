"""A graphics card that is not there, for computers without one (scripts/engine_tests.py --card).

What is "on the card" has its numbers in RAM and is computed by the CPU, but it says ``cuda:0`` and behaves as on a real card where
mistakes hide: it cannot be mixed with tensors in RAM, NumPy does not take it, the random generators must be the card's, and half
precision, autocast and every choice made with ``device.type == "cuda"`` are those of a card. The code of a test may mix both to
compare; the engines may not.

It says nothing about speed or memory, nor about CUDA's own kernels, gsplat among them. It uses inner functions of PyTorch 2.10.
"""

import contextlib
import os
import sys
import threading
import types
from collections import Counter
from pathlib import Path

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

DEV = "cuda" if os.environ.get("TWOD2VR_IMAGINARY_CARD") else "cpu"          # where the tests run the engines
HERE, RAM = torch.device("cuda:0"), torch.device("cpu")
TESTS = str(Path(__file__).resolve().parent)

# operations that take tensors from both places; those with places inside are looked at one by one in run()
BOTH = {"aten::copy_", "aten::_to_copy", "aten::to", "aten::index", "aten::index_put_", "aten::_index_put_impl_", "aten::set_data",
        "aten::_local_scalar_dense", "aten::is_pinned", "aten::_pin_memory", "aten::pin_memory", "prim::device"}
# made of steps that cannot be imitated (they change shapes in place): done in one go, without gradients
WHOLE = {torch.quantile, torch.Tensor.quantile, torch.nanquantile, torch.Tensor.nanquantile}

GENERATORS = {}             # the card's random generators, by the address of what they hold
COMPOSITE = {}              # which operations are only a name for others
IN_FLOAT32 = Counter()      # operations that the CPU does not know in 16 bits: done in 32 and rounded afterwards


class Mixed(RuntimeError):
    """What PyTorch says when a tensor of the card meets one in RAM."""


class Card(torch.Tensor):
    """A tensor of the card; ``ram`` has its numbers."""

    __torch_function__ = torch._C._disabled_torch_function_impl

    @staticmethod
    def __new__(cls, ram):
        return torch.Tensor._make_wrapper_subclass(cls, ram.size(), strides=ram.stride(), storage_offset=ram.storage_offset(),
                                                   dtype=ram.dtype, layout=ram.layout, device=HERE, requires_grad=False)

    def __init__(self, ram):
        self.ram = ram

    def __repr__(self):
        return f"Card({self.ram!r})"

    def tolist(self):
        return self.ram.tolist()

    def numpy(self, *, force=False):
        if not force and not a_test_asks():
            raise TypeError("can't convert cuda:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.")
        return self.ram.detach().numpy()

    def __array__(self, dtype=None, copy=None):
        a = self.numpy()
        return a if dtype is None else a.astype(dtype)

    @classmethod
    def __torch_dispatch__(cls, func, kinds, args=(), kwargs=None):
        return run(func, args, kwargs or {})


def a_test_asks():
    """Is the nearest code that is no library that of a test?"""
    f = sys._getframe(2)
    while f is not None:
        name = f.f_code.co_filename
        if name != __file__ and "site-packages" not in name and "contextlib" not in name and not name.startswith("<"):
            return name.startswith(TESTS)
        f = f.f_back
    return False


def plain(x):
    return x.ram if isinstance(x, Card) else x


def composite(func):
    if func not in COMPOSITE:
        COMPOSITE[func] = torch._C._dispatch_has_kernel_for_dispatch_key(func.name(), "CompositeImplicitAutograd")
    return COMPOSITE[func]


def check(name, args, tensors):
    """Complains as a card does when an operation gets tensors from both places."""
    on_card = [isinstance(x, Card) for x in tensors]
    if any(on_card) and name not in BOTH and any(x.dim() > 0 for x, c in zip(tensors, on_card) if not c):
        what = ", ".join(f"{'cuda' if c else 'cpu'}{list(x.shape)}" for x, c in zip(tensors, on_card))
        raise Mixed(f"Expected all tensors to be on the same device, but {name} got {what}")
    if name in ("aten::index", "aten::index_put_", "aten::_index_put_impl_") and not isinstance(args[0], Card):
        if any(isinstance(i, Card) for i in args[1]):
            raise Mixed("indices should be either on cpu or on the same device as the indexed tensor (cpu)")
    if name in ("aten::index_put_", "aten::_index_put_impl_"):
        if isinstance(args[0], Card) != isinstance(args[2], Card) and args[2].dim() > 0:
            raise Mixed(f"index_put: values {list(args[2].shape)} on another device")


def run(func, args, kwargs):
    """One operation, by the CPU; its answer is on the card if anything that went in was, or if it was asked to be there."""
    name = func._schema.name
    flat, spec = tree_flatten((args, kwargs))
    if name == "aten::_pin_memory":
        return args[0].clone()
    tensors = [x for x in flat if isinstance(x, torch.Tensor)]
    if not a_test_asks():
        check(name, args, tensors)
    cards, device = [x for x in tensors if isinstance(x, Card)], kwargs.get("device")
    target = torch.device(device).type if device is not None else ("cuda" if cards else "cpu")
    if name == "aten::copy_":
        target = "cuda" if isinstance(args[0], Card) else "cpu"
    if any(isinstance(g, torch._C.Generator) and (target == "cuda") != (g._cdata in GENERATORS) for g in flat):
        raise Mixed(f"Expected a '{target}' device type for generator ({name})")
    if device is not None:
        flat, spec = tree_flatten((args, dict(kwargs, device=RAM)))
    flat = [plain(x) for x in flat]
    if name == "aten::cudnn_batch_norm":
        x, w, b, mean, var, training, momentum, eps = tree_unflatten(flat, spec)[0]
        out = (*torch.native_batch_norm(x, w, b, mean, var, training, momentum, eps), torch.empty(0, dtype=torch.uint8))
    else:
        out = by_the_cpu(func, name, flat, spec)

    same, back = {id(x.ram): x for x in cards}, []                  # what changes a tensor gives back that same tensor
    flat, spec = tree_flatten(out)
    for x in flat:
        if isinstance(x, torch.Tensor) and id(x) in same:
            if same[id(x)].shape != x.shape:
                raise NotImplementedError(f"{name} changes the shape of a tensor in place")
            x = same[id(x)]
        elif isinstance(x, torch.Tensor) and target == "cuda" and not isinstance(x, Card):
            x = Card(x)
        back.append(x)
    return tree_unflatten(back, spec)


def by_the_cpu(func, name, flat, spec):
    args, kwargs = tree_unflatten(flat, spec)
    try:
        return func(*args, **kwargs)
    except (RuntimeError, NotImplementedError) as e:
        if not any(s in str(e) for s in ("not implemented for", "Half", "BFloat16", "bfloat16")) or func._schema.is_mutable:
            raise
        kinds = {x.dtype for x in flat if isinstance(x, torch.Tensor) and x.is_floating_point()}
        low = kinds & {torch.float16, torch.bfloat16}
        if len(low) != 1 or (kinds - low and name not in ("aten::batch_norm", "aten::native_batch_norm")):
            raise                                                   # a real mixture of types, which a card does not take either
        low = low.pop()
        IN_FLOAT32[name] += 1
        args, kwargs = tree_unflatten([x.float() if isinstance(x, torch.Tensor) and x.dtype == low else x for x in flat], spec)
        return tree_map(lambda x: x.to(low) if isinstance(x, torch.Tensor) and x.is_floating_point() else x, func(*args, **kwargs))


class Kernels(TorchDispatchMode):
    """Sees what is made on the card or brought to it."""

    def __torch_dispatch__(self, func, kinds, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func._schema.name == "aten::_pin_memory":
            return args[0].clone()
        flat, device = tree_flatten((args, kwargs))[0], kwargs.get("device")
        if (device is None or torch.device(device).type != "cuda") and not any(
                isinstance(x, (Card, torch._C.Generator)) or isinstance(x, torch.device) and x.type == "cuda" for x in flat):
            return func(*args, **kwargs)
        if composite(func):
            with self:
                out = func.decompose(*args, **kwargs)
            if out is not NotImplemented:
                return out
        return run(func, args, kwargs)


class Calls(TorchFunctionMode):
    """The few functions that choose one of CUDA's kernels before Kernels is asked."""

    def __torch_function__(self, func, kinds, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.nn.functional.scaled_dot_product_attention:
            return attention(*args, **kwargs)
        if func in WHOLE and any(isinstance(x, Card) for x in args):
            if any(isinstance(x, torch.Tensor) and not isinstance(x, Card) and x.dim() for x in args):
                raise Mixed(f"{func.__name__}: tensors on both devices")
            return Card(func(*(plain(x) for x in args), **{k: plain(v) for k, v in kwargs.items()}))
        return func(*args, **kwargs)


def attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    given = [x for x in (q, k, v, attn_mask) if x is not None]
    if len({isinstance(x, Card) for x in given}) > 1:
        raise Mixed("scaled_dot_product_attention: tensors on both devices")
    if torch.is_autocast_enabled("cuda") and isinstance(q, Card):
        q, k, v = (x.to(torch.get_autocast_dtype("cuda")) for x in (q, k, v))
    if not q.dtype == k.dtype == v.dtype:
        raise RuntimeError(f"Expected query, key, and value to have the same dtype, but got {q.dtype}, {k.dtype}, {v.dtype}")
    a = q @ k.transpose(-2, -1) * (scale or q.shape[-1] ** -0.5)
    if is_causal:
        a = a.masked_fill(~torch.ones(a.shape[-2:], dtype=torch.bool, device=a.device).tril(), float("-inf"))
    if attn_mask is not None:
        a = a.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else a + attn_mask
    return a.float().softmax(-1).to(v.dtype) @ v


def backward(loss, gradient=None, retain_graph=None, create_graph=False, inputs=None):
    """``loss.backward()``. PyTorch's engine has a thread for every real card; this goes through the same graph on its own."""
    root = loss.grad_fn
    waiting, seen, todo = Counter(), {root}, [root]
    while todo:
        for f, _ in todo.pop().next_functions:
            if f is not None:
                waiting[f] += 1
                if f not in seen:
                    seen.add(f)
                    todo.append(f)
    held, ready = {root: {loss.output_nr: torch.ones_like(loss) if gradient is None else gradient}}, [root]
    with torch.no_grad():
        while ready:
            f = ready.pop()
            got = held.pop(f, {})
            out = f(*[got.get(i) for i in range(len(f._input_metadata))]) if got else [None] * len(f.next_functions)
            for (g, i), x in zip(f.next_functions, out if isinstance(out, (tuple, list)) else (out,)):
                if g is None:
                    continue
                if x is not None:
                    want = g._input_metadata[i]
                    x = x if x.shape == want.shape else x.sum_to_size(want.shape)
                    if x.device.type != torch.device(want.device).type and x.dim():
                        raise Mixed(f"{f.name()} returned a gradient on {x.device}, expected {want.device}")
                    x, mine = x.to(want.dtype), held.setdefault(g, {})
                    mine[i] = mine[i] + x if i in mine else x
                waiting[g] -= 1
                if not waiting[g]:
                    ready.append(g)


class Compiled(torch.nn.Module):
    """A TorchScript module on the card: only what goes in and what comes out is seen."""

    def __init__(self, net):
        super().__init__()
        self.__dict__["net"] = net

    def forward(self, *args):
        if any(isinstance(x, torch.Tensor) and not isinstance(x, Card) for x in args):
            raise Mixed("a TorchScript module on the card got a tensor in RAM")
        return tree_map(lambda x: Card(x) if isinstance(x, torch.Tensor) else x, self.net(*(plain(x) for x in args)))


@contextlib.contextmanager
def modes():
    with Kernels(), Calls():
        yield


@contextlib.contextmanager
def card(total_gb=16.0, free_gb=15.0):
    """Inside, this computer has a graphics card."""
    import torch._dynamo  # noqa: F401 - the optimisers import it, and it reads names that are replaced below
    import torch.cuda.amp.common as amp

    total, free = int(total_gb * 2**30), int(free_gb * 2**30)
    about = types.SimpleNamespace(name="Imaginary card", total_memory=total, major=8, minor=9, multi_processor_count=76)
    own_generator, own_load, own_thread = torch.Generator, torch.jit.load, threading.Thread.run

    def generator(device="cpu"):
        there = torch.device(device).type == "cuda"
        g = own_generator("cpu" if there else device)
        if there:
            GENERATORS[g._cdata] = g
        return g

    def load(f, map_location=None, **kw):
        net = own_load(f, map_location="cpu", **kw)
        return Compiled(net) if map_location is not None and torch.device(map_location).type == "cuda" else net

    def run_thread(self):                                           # PyTorch's modes are of one thread
        with modes():
            own_thread(self)

    says = {"is_available": True, "is_initialized": True, "device_count": 1, "current_device": 0, "is_bf16_supported": True,
            "get_device_properties": about, "get_device_name": about.name, "mem_get_info": (free, total), "memory_allocated": 0,
            "max_memory_allocated": 0, "is_current_stream_capturing": False, "_lazy_init": None, "empty_cache": None, "synchronize": None,
            "reset_peak_memory_stats": None, "set_per_process_memory_fraction": None}
    new = {(torch.cuda, name): lambda *a, _value=value, **kw: _value for name, value in says.items()}
    new |= {(amp, "amp_definitely_not_available"): lambda: False, (torch, "Generator"): generator, (torch.jit, "load"): load,
            (torch.Tensor, "backward"): backward, (threading.Thread, "run"): run_thread,
            (torch, "inference_mode"): torch.no_grad}               # the views made in inference mode cannot be imitated
    old = {(where, name): getattr(where, name) for where, name in new}
    lift, overwrite = torch._C._only_lift_cpu_tensors(), torch.__future__.get_overwrite_module_params_on_conversion()
    torch._C._ensureCUDADeviceGuardSet()                            # PyTorch must not look for a real one
    torch._C._set_only_lift_cpu_tensors(True)
    torch.__future__.set_overwrite_module_params_on_conversion(True)
    for (where, name), f in new.items():
        setattr(where, name, f)
    try:
        with modes():
            yield HERE
    finally:
        for (where, name), f in old.items():
            setattr(where, name, f)
        torch.__future__.set_overwrite_module_params_on_conversion(overwrite)
        torch._C._set_only_lift_cpu_tensors(lift)
