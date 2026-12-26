"""Reads .safetensors files without mapping them into memory (and without the safetensors package)."""

import json


class TensorFile:
    """A .safetensors file read one tensor at a time. Mapping it into memory, as is usual, makes Windows set its whole
    size (12 GB) aside in the page file, and home computers run out of it."""

    TYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "F64": "float64", "I64": "int64", "I32": "int32",
             "U8": "uint8", "BOOL": "bool"}

    def __init__(self, path):
        self.file = open(path, "rb")
        size = int.from_bytes(self.file.read(8), "little")
        self.items = json.loads(self.file.read(size))
        self.notes = self.items.pop("__metadata__", None) or {}
        self.start = 8 + size

    def keys(self):
        return self.items.keys()

    def shape(self, name):
        return self.items[name]["shape"]

    def get(self, name):
        import torch

        item = self.items[name]
        dtype, (a, b) = getattr(torch, self.TYPES[item["dtype"]]), item["data_offsets"]
        if a == b:
            return torch.empty(item["shape"], dtype=dtype)
        data = bytearray(b - a)
        self.file.seek(self.start + a)
        if self.file.readinto(data) != b - a:
            raise OSError(f"{self.file.name} is cut short; download it again")
        return torch.frombuffer(data, dtype=dtype).view(item["shape"])
