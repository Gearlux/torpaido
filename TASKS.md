# torpaido — backlog

Open work for this project. Cross-cutting / multi-project initiatives live in the
workspace root `TASKS.md`. Completed items are not archived here — git history is the record.

- [ ] **An item attribute stated on some records and unset on others** @low @bug — `NDArrayItemRule.split`
  (`torpaido/lowering/items.py`) puts a declared attribute holding a number among the PARTS and one holding `None`
  among the FACTS. recordstream's `Image.low` / `Image.high` are set on some pictures (a measured floor, by
  `SetRange`) and unset on others, so samples of one entry can split into different parts; the probe pass reads the
  first sample's split. It matters when a compiled graph's input pictures mix the two; pictures that all state the
  range, or none, compile as before. Done: a declared attribute is a part or a fact by its declared type, not by the
  value one sample holds, with a test over a stated and an unset sample.
- [ ] **`ConvertToImage`: the other colormaps and a 3-D array** @low @feature — `lower_convert_to_image`
  (`torpaido/lowering/recordstream.py`) renders the `gray` colormap of a 2-D map and refuses the rest by name. Done:
  a matplotlib colormap lowers as a 256-entry lookup table (a buffer indexed by the quantized map), a 3-D array
  through the op's channel coercion, each with a parity test in `tests/test_convert_to_image.py`.
- [ ] **A draw is refused by name** @medium @feature — a `RandomApply`, and a `Transform` whose `get_params` draws
  per record, reach the lowering lookup and are refused as "no lowering". Done: before lowering is attempted they
  are refused with "step 'x' draws a parameter per record; a compiled graph is deterministic — remove the step",
  pinned in `tests/test_lowering.py`.
- [ ] **The measurement's cost on a real package** @medium @performance — `dataflow.measure` reruns a step once per
  input entry per sample (a model step: one model call per entry), and the cost has not been measured on a package
  with a real model. Done: the measurement is in architecture §2; if it hurts, ablation runs on the first record and
  the pruned graph is verified against the full graph on the rest (the shortcut §2 allows).
- [ ] **Runtime branches** @low @feature — a `requires:` gate or a per-record condition has no compiled form and no
  refusal of its own in `torpaido/`. Done: such a step compiles through `torch.cond` (ONNX `If`), or, as a first
  step, is refused naming the step.
- [ ] **`varies` per dimension** @low @feature — `varies` frees every dimension of a data part
  (`torpaido/program.py`), and an unnamed part frees the dimensions the samples disagree on. Done:
  `image.data: [varies, varies, 3]` fixes a channel count beside free spatial dimensions (architecture §7 names the
  spelling).
- [ ] **Output dimensions on one sample** @low @feature — output dimensions are measured over the samples, so with
  one sample `varies` on an input cannot show on an output. Done: output dynamism is derived from the exported
  program's symbolic shapes.
- [ ] **More backends behind their extras** @low @feature — `torpaido/backends/` holds `TorchScript`, `TorchExport`
  and `Onnx`. Missing: AOTInductor (a `.so` for libtorch C++), ExecuTorch, TensorRT, CoreML, OpenVINO, each a
  `@configurable(category="compiler_backend")` class behind its own extra.
