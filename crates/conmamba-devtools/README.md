# conmamba-devtools

Developer tools for this workspace; not published. Each is a separate binary.

| Binary | What it does |
|---|---|
| `op_profile` | Times every operation of the model on the CPU (`flex`) and prints where the time goes, by kind of operation and by statement |
| `backend_diff` | Runs the model on `flex` and on Metal and lists the first intermediate tensors that differ |
| `conv_repro` | Minimal repro of a Burn Metal convolution bug ([burn#7034](https://github.com/tracel-ai/burn/issues/7034)), at the model's shape |

## Profiling and backend comparison

`op_profile` and `backend_diff` run an *instrumented* copy of the generated model, with a `probe!(name);` after
every top-level statement of each `forward`. Generate it, point `CONMAMBA_PROBED_RS` at it, and enable the
`backend-diff` feature:

```sh
python3 crates/conmamba-devtools/instrument_probes.py \
  crates/conmamba/src/generated/conmamba.rs /tmp/conmamba_probed.rs

CONMAMBA_PROBED_RS=/tmp/conmamba_probed.rs cargo run --release -p conmamba-devtools \
  --features backend-diff --bin op_profile -- conmamba.bpk audio.wav [runs, default 2]

CONMAMBA_PROBED_RS=/tmp/conmamba_probed.rs cargo run --release -p conmamba-devtools \
  --features backend-diff --bin backend_diff -- conmamba.bpk audio.wav [relative threshold, default 1e-3]
```

- `op_profile` reports the runs after the first (a warm-up). `flex` runs operations eagerly, so the time between
  two probes is the time of the statements between them. Add `,apple-amx` to the features to profile with the AMX
  coprocessor. Set `RAYON_NUM_THREADS=1` for per-operation costs without thread scheduling noise.
- `backend_diff` records the `flex` run first (as f32), drops that model, then compares the Metal run with it
  tensor by tensor, so only one trace is in memory: about 0.65 GB for 2.5 s of audio and 1.8 GB for 5.4 s. It is
  how the Metal convolution bug was found.

## Metal convolution repro

```sh
cargo run --release -p conmamba-devtools --bin conv_repro -- none expanded
```

The arguments are the bias kinds to run, in order (`none`, `dense`, `expanded`; default `none expanded`); each run
is compared with `flex`.
On Burn 0.23.0-pre.4, `expanded` alone gives 608,902 of 609,024 wrong outputs; on Burn's `main` (696b17b52, which
this workspace uses) every order matches.
