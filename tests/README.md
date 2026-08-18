# Tests

Run from your ComfyUI portable root, with the Python that runs ComfyUI:

```bash
python custom_nodes/Comfy-WaveSpeed-Fixed/tests/test_routing.py
```

Each file is standalone, prints what it checked, and exits non-zero on failure. They import the
real `comfy` package rather than a mock: every bug they cover is a bug about disagreeing with
ComfyUI — block signatures, in-place block updates, `comfy.ops` `Linear` variants that do not
subclass `nn.Linear` — and a mock would agree with whatever the node already does. They run on
CPU and need no model weights.

| file | covers |
| - | - |
| `test_routing.py` | route selection across 18 architectures, using the real `comfy.ops` Linear classes |
| `test_catorder.py` | concatenation order in both branches |
| `test_tuple.py` | tuple hidden state (LTX-2.5 video+audio) |
| `test_branch.py` | per-conditioning-branch caching and the consecutive-hit limit |
| `test_kwargs.py` | `modulation_dims_*` stripping, STG bypass, `direction_threshold` |
| `test_clone.py` | the missing copy: with it the first residual is non-zero and the cache fires; without it the residual is exactly 0 and the cache can never fire |
