# Torpaido Mandates

Rules only. The reasons and measurements are in the decision records of
[`docs/architecture.md`](docs/architecture.md), cited as §N. Usage is in the [README](README.md) and
[`docs/compiling.md`](docs/compiling.md), open work in [`TASKS.md`](TASKS.md). The workspace's rules (root
`AGENTS.md`) are not repeated here. A `tests/…` path is the pin that holds a rule; a bare `::name` is in the test
file named before it.

## What it is

The compiler of model packages (matrainer's `package.yaml`, graphs, weights and `class_names.json`): one package,
`torpaido`, on PyPI as a pre-release (`0.1.0aN`), released by tag from `Gearlux/torpaido`. It has no command of its
own: a compile is `runnable: !class:torpaido.CompilePackage` (`recordstream run compile.yaml`), which writes a
standalone compiled folder, and `!class:torpaido.CompiledPackage {path: <compiled folder>}` runs that folder as one
op. Dependencies: confluid, loggair, recordstream, matrainer, numpy, pyyaml; extras `torch`, `onnx`, `dev`.

## Structure

| module | holds |
|---|---|
| `frontend.py` | `graph_from_steps`: recordstream's parsed `FlowStep` list as the IR, subgraphs inlined |
| `ir.py` | `Graph`, `Node`, `Value`; `Graph.prune_sidecars` |
| `dataflow.py` | `measure`: each node's reads and writes, measured on the sample records |
| `lowering/registry.py` | `@lowers`, `@lowers_model`, `discover()`, `no_model_lowering` |
| `lowering/items.py` | `ItemRule`, `item_rule`, `@lowers_item`, `ItemValue`, `Watched` |
| `lowering/context.py` | `Context`: the modules, buffers and constants a lowering asks for |
| `lowering/recordstream.py` | the lowerings of recordstream's own ops |
| `program.py` | `build_program`, `LoweredGraph`, `Program`: the one `torch.export` program |
| `backends/` | `TorchScript`, `TorchExport`, `Onnx` (the `[onnx]` extra), `backend_named` |
| `parity.py` | `compare`: two records judged entry by entry |
| `compile.py`, `compiled.py`, `manifest.py` | `CompilePackage`; `CompiledPackage` and `check_parity`; `compiled.yaml` |
| `config/compile.example.yaml` | every setting of a compile |

A compile runs five passes: `matrainer.model_package.load_package_graph` → `frontend.graph_from_steps` →
`dataflow.measure` and `Graph.prune_sidecars` → `program.build_program` → a backend, then `parity.compare` with a
per-node bisect. A domain package ships its own lowerings behind a `[compile]` extra and the entry-point group
`torpaido.lowerings`. Docs: `docs/compiling.md` (the compile config, the envelope, writing a lowering, items,
parity, backends) and `docs/architecture.md`.

## Architecture decisions

Each is a numbered record of `docs/architecture.md`:

- §1 The front end consumes a graph, not a flattened op list.
- §2 Dataflow is measured by ablation on sample records, never read off declarations.
- §3 A subgraph step is inlined under the Tracer's names.
- §4 One lowering function per op class, by exact class, discovered by entry point.
- §5 An item splits into parts and facts by one rule that serves compile time and run time.
- §6 `torch.export` is the hub; a backend writes files and gives a runner from the folder alone (the TorchScript
  trace, the ONNX backend, complex ports, located refusals).
- §7 The interface is what the lowerings read; the envelope fixes or frees among it.
- §8 Parity on real records, bisected to the first disagreeing node; the compiled folder stands alone.

## Rules

### The graph (§1, §3; `tests/test_frontend.py`)

- **Compilation consumes the step GRAPH, never a flattened op list.** `graph_from_steps` reads recordstream's parsed
  `FlowStep` list; accept no op-list input, and a backend derives its own topological order over this IR.
  (`::TestPruning`)
- **The IR states every edge:** a step with no named producer gets the previous step as its input, and a producer
  reached through several slots is ONE input, in first-seen order.
  (`::TestLinear::test_the_implicit_previous_step_edge_is_made_explicit`,
  `::TestBranchy::test_step_inputs_strips_the_entry_and_output_suffixes_and_dedupes`)
- **A subgraph step is INLINED as `<step>/<inner>` nodes** — the Tracer's names, so a measurement and a refusal name
  the same node; the step itself stays an identity node over its inner result, and an inner node inherits its step's
  location, suffixed `(step <name>)`. (`::TestSubgraphs`)

### Dataflow and pruning (§2; `tests/test_dataflow.py`)

- **Dataflow is MEASURED, never declared.** `measure` runs every sample record on recordstream's `Tracer`: a node's
  writes are the Tracer's `changed` (+ `removed`), its reads are found by ABLATION (the op rerun with one entry left
  out), and an op that writes nothing reads nothing. Reads and writes must agree across the samples or the compile is
  refused naming the node and both records. `consumes` / `produces` are never consulted.
  (`::test_each_node_reads_what_its_op_used_and_writes_what_it_changed`,
  `::test_a_read_that_depends_on_the_record_is_refused_naming_the_node_and_both_records`)
- **A read resolves to the nearest ancestor over the STRUCTURAL edges** (the `from:` chain first) that wrote the
  entry; only after every read is resolved are `Node.inputs` narrowed to the producers.
  (`::test_a_branch_reads_its_own_producer_not_the_latest_write`)
- **Selective Pruning First:** every compilation path prunes through `Graph.prune_sidecars` (the nodes dropped are
  kept as `Graph.pruned` for the manifest). The outputs default to the entries the last WRITING node on the path to
  the yielded step wrote; `outputs:` chooses otherwise, and an entry nothing writes is refused listing what is
  written. `Graph.input_values` is DERIVED from the surviving nodes' reads.
  (`::test_pruning_drops_everything_the_outputs_never_need`, `::test_the_outputs_may_be_chosen`,
  `::test_an_output_nothing_writes_is_refused_naming_what_is_written`)

### Lowerings (§4; `tests/test_lowering.py`)

- **A lowering is ONE function per op class**, `(op, reads, ctx) -> writes`, registered with `@lowers(OpClass)` by
  EXACT class (a subclass inherits nothing) and found by `lowering_for`; a class has exactly one.
  (`::test_a_lowering_is_found_by_the_exact_op_class`, `::test_registering_a_second_lowering_for_a_class_is_refused`)
- **An object an op HOLDS lowers through its own registry:** `@lowers_model(Class)` / `model_lowering_for(obj)`,
  exact class, one per class. The OP's lowering states the tensor contract its held object must meet; torpaido knows
  no contract. (`::test_a_model_lowering_is_found_by_the_held_object_s_exact_class`)
- **`discover()` imports torpaido's own module, then the entry-point group `torpaido.lowerings`** (confluid's
  `load_configurables`), and keeps what the group gave (`DISCOVERED`: entry name → module, or the exception its
  import raised). A held object without a model lowering is refused through `no_model_lowering(held, where)` — the
  modules found, the entries that failed to import, the reinstall when none comes from the object's package. A
  domain's refusal calls it; never write the bare "has no model lowering" line.
  (`::test_discover_imports_the_entry_point_group_and_torpaido_s_own_lowerings`,
  `::test_a_missing_model_lowering_s_refusal_says_what_was_found_and_what_to_do`)
- **Refusals are located:** a surviving node without a lowering is refused at its `file:line:col`, naming what it
  writes and how to register one (a pruned node needs none); a lowering's writes must equal the op's measured
  writes; `ctx.constant` refuses a varying value naming the input it depends on.
  (`::test_a_surviving_node_without_a_lowering_is_refused_at_its_location`,
  `::test_a_pruned_node_without_a_lowering_is_not_refused`,
  `::test_a_lowering_that_writes_other_entries_than_its_op_is_refused`,
  `::test_a_varying_value_where_a_constant_is_needed_is_refused_naming_the_dependency`)
- **A lowering reads a size off a tensor, never from Python arithmetic on a shape**, so the eager run and the export
  agree. (`tests/test_convert_to_image.py::test_an_artifact_keeps_a_raster_following_height_dynamic`)
- **`lower_convert_to_image`** (`lowering/recordstream.py`) renders the `gray` colormap of a 2-D map only and refuses
  another colormap or a 3-D array by name. (`tests/test_convert_to_image.py`)

### Items (§5; `tests/test_items.py`)

- **Items split by ONE rule serving both faces.** `item_rule(type)` gives the registered `@lowers_item` rule or the
  introspected default (array → `data`; `NDArrayItem` → `data` + attributes; number → a `value` scalar part;
  string/None → a `value` fact; a dataclass field by field; `bool` is a fact). The compiler derives the interface
  from `split`; the compiled op feeds with `split` and writes back with `join`. Never a second conversion path.
  (`tests/test_compile_package.py::test_the_compiled_folder_runs_on_its_own_after_the_package_is_gone`)

### The program and its interface (§6, §7; `tests/test_program.py`)

- **`torch.export` is the hub.** `build_program` runs every lowering eagerly on the first sample (modules and
  buffers register, writes are checked, per-node outputs kept), then exports; a backend takes the `Program`, writes
  files and gives a runner from the folder alone — the port names travel INSIDE the artifact. Backends are
  `@configurable(category="compiler_backend")`; `backend_named` resolves a manifest's `backend:`.
  (`::test_a_backend_reproduces_the_python_graph_on_a_picture_of_another_size`)
- **The interface is what the lowerings READ, measured.** A probe forward on the first sample hands every input
  entry's parts and facts to the lowerings as `Watched` mappings (a read, a `get`, a walk or a `dict()` copy counts,
  `in` does not) and `_input_specs` keeps only what was seen. Never demand agreement on a field nobody reads, and
  never make an unread field an input. (`::test_an_input_field_no_step_reads_is_not_part_of_the_interface`)
- **The envelope decides what is fixed among the read parts:** `<entry>.<part>: varies` = every dimension dynamic (a
  data part) or a 0-d input tensor (a scalar); a value = fixed and `specialized`, every sample checked; unnamed =
  what the samples do (shared → fixed, disagreeing → dynamic). A read FACT must be shared. An envelope key naming no
  input part, or an unread one, is refused listing what there is. Output dimensions are measured over the samples;
  output facts and constant parts land under `constants`.
  (`::test_a_read_scalar_the_samples_disagree_on_varies_without_being_named`,
  `::test_a_read_scalar_the_samples_disagree_on_is_an_input_and_a_read_fact_is_refused`,
  `::test_an_envelope_value_still_refuses_a_sample_that_disagrees_with_it`,
  `::test_an_envelope_naming_a_field_no_step_reads_is_refused_listing_what_is_read`)

### Backends (§6; `tests/test_onnx.py`)

- **The TorchScript file is a trace of the LOWERED module** (`program.module`), never of the exported one; the
  exported program still validates the lowering under the envelope and is what `TorchExport` saves.
  (`tests/test_convert_to_image.py::test_an_artifact_keeps_a_raster_following_height_dynamic`)
- **The ONNX file's ports are the graph's own names:** `backends.Onnx` exports with
  `torch.onnx.export(dynamo=True)` — one `model.onnx`, the weights inline, `onnx.checker`'s full check before it is
  kept, onnxruntime's CPU session as the runner; no interface file. An `opset_version` below `ONNX_OPSET_FLOOR` is
  refused, never raised silently; the exporter's loggers are held to ERROR during the export.
- **The `[onnx]` extra's packages are checked with `find_spec` BEFORE any import**; a missing one is refused naming
  the extra. `dev` carries the extra; the ONNX tests skip without it (`conftest.needs_onnx`).
- **A complex port is REAL PAIRS in the file, complex in the manifest:** `Onnx.compile` re-exports the lowered
  module behind an adapter, names the ports in the model's metadata (`COMPLEX_PORTS_KEY`), and `_OnnxRunner` converts
  both ways (`_pairs` / `_complex`). A 0-d input is fed 0-d (`np.asarray(x, order="C")`, never
  `ascontiguousarray`). `aten.sort.stable` is written as ONNX's sort through the exporter's
  `custom_translation_table`. A lowering that must export to ONNX keeps its complex arithmetic to what the exporter
  translates — a domain's rule, pinned in its own suite.
  (`::test_a_complex_port_is_carried_as_real_pairs_and_comes_back_complex`,
  `::test_a_scalar_output_derived_from_a_scalar_input_keeps_its_shape`,
  `::test_a_stable_sort_exports_as_onnx_s_sort`)
- **An op the exporter cannot translate is refused naming the STEP:** `LoweredGraph.forward` runs every lowering
  under `fx_traceback.annotate({STEP_ANNOTATION: step})`, the ONNX backend exports under `preserve_node_meta()`, and
  `_untranslatable` turns the exporter's error into a refusal naming the op, the step, its op class and the
  lowering's `file:line`. Never locate by the export's stack trace: it stops at `forward`.
  (`::test_an_op_the_exporter_cannot_translate_is_refused_naming_the_step_and_the_lowering_s_line`)

### Parity (§8; `tests/test_parity.py`)

- **Parity decides the compile.** Every sample record goes through the Python graph (`run_steps_multi`) and the
  artifact; `parity.compare` judges each entry by its item rule — part by part (arrays within `atol`/`rtol`,
  integers by whole steps, facts exact; a per-entry tolerance wins), or the rule's own
  `ItemRule.compare(expected, actual, tolerances)` when it returns a list. A failure leaves `<name>.partial/` with
  `parity.yaml`, names the FIRST node whose eager torch outputs disagree with its op's and that node's gaps
  (`first_node_differences`), and the compiled folder is never moved into place.
  (`::test_a_wrong_lowering_fails_the_compile_and_names_the_first_disagreeing_node`,
  `::test_a_rule_s_own_comparison_wins_over_the_part_by_part_one`)
- **`check_parity` compares a compiled folder with the package it was compiled from** (`compiled.py`): each record
  through `ModelPackage(path, overrides=<the manifest's>)` and `CompiledPackage`, over the manifest's `produces`,
  with the compile's `parity.yaml` tolerances under the caller's. A package that is not there, or whose package
  file's digest is not the manifest's `package_sha256`, is refused. (`tests/test_check_parity.py`)

### The compiled folder (§8; `tests/test_compile_package.py`)

- **The compiled folder is STANDALONE:** `class_names.json` is copied in, the manifest names the package only as
  provenance (`source.package`, `source.package_sha256`), and `CompiledPackage(path=<compiled folder>)` runs it
  after the package is gone. Default location `<package>/compiled/<name>/`, `output_dir` elsewhere; a non-empty
  folder that is not a compiled package is never written into; a compile replaces its folder.
  (`::test_the_compiled_folder_runs_on_its_own_after_the_package_is_gone`,
  `::test_a_folder_that_is_not_a_compiled_package_is_never_written_into`)
- **The op refuses a record the artifact was not compiled for**, naming the part and both values; its `consumes` /
  `produces` are read off the manifest.
  (`::test_a_record_outside_the_envelope_is_refused_naming_the_part_and_both_values`,
  `::test_the_op_declares_what_it_consumes_and_produces_from_the_manifest`)
- **`compiled.yaml` is format 1 and carries the generator header;** a field a reader may ignore is added freely, a
  field that changes meaning bumps `COMPILED_FORMAT`; the op refuses another format.
  (`::test_the_manifest_carries_the_generator_header`, `::test_a_compiled_package_of_another_format_is_refused`)
- **`CompilePackage.overrides` are the package op's own dotted keys**, applied through `load_package_graph` and
  written in the manifest: what was compiled is the overridden graph.
  (`::test_overrides_reach_the_package_s_graph_and_are_written_in_the_manifest`)
- **A package is loaded ONLY through `matrainer.model_package.load_package_graph(..., owner="CompilePackage")`**;
  step locations come from a second, document-stage load of its `request`. Never a `confluid.load` of a package
  written here.

### Shape of the package

- **No new verb:** a compile is a `runnable:`, the compiled folder an `op:`. No fluent `.forge()` API, no
  `matrainer compile` subcommand.
- **`torch` is imported at module level only in `lowering/context.py`, `lowering/recordstream.py`, `program.py`
  and `backends/`**; `lowering/items.py` imports it inside `TensorRule.join` alone. `torpaido/__init__.py` reaches
  `CompilePackage` / `CompiledPackage` lazily (PEP 562); the IR, the front end and the dataflow pass import no
  framework. `pyproject.toml` declares torch under `[torch]`, offered to aisland's `framework` selection
  (`[tool.aisland.selection.framework]`).

### Packaging and release (`tests/test_packaging.py`)

- **Releases go through the hand-written `.github/workflows/release.yml`** (never generated): the tag must match
  `pyproject.toml`, the wheel is smoke-tested in a clean venv (no framework on `import torpaido`, the entry points
  listed, the configs shipped, `__version__` the tag's), every extra must resolve from PyPI, and PyPI Trusted
  Publishing uploads it. An extra names only a PyPI package.
- **Pinned by the test file:** the metadata a PyPI page needs, the `Development Status` classifier matching the
  version, the newest CHANGELOG entry being the version, `CHANGELOG.md` in the sdist (`MANIFEST.in`), and the
  README's links into the repository being absolute GitHub URLs.

## Standing user rulings

- torch is the lowering language, and a domain's lowerings live in the package that owns its ops (2026-10-13).
- The compiled folder is standalone (2026-10-13).
- The interface is the measured reads, and a read scalar the samples disagree on varies (2026-10-13).
- Each release raises every workspace floor, core and extras, to the newest release and runs the suite there; a
  dependent's next release raises its `torpaido>=` the same way (2026-11-26).

## Working on it

- Tests run from inside `torpaido/`; a Python snippet that imports workspace packages runs from a directory that is
  NOT the workspace root (the project folders shadow the packages there).
- The ONNX tests need the `[onnx]` extra (`dev` carries it); `tests/toy_graph.py` is the graph the suite compiles.
- torpaido reads no environment variable (`env.complete`).
