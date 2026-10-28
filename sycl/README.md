# Intel Arc SYCL Port

Two launchers serve the SYCL-built engine, chosen by how the server runs:

## `sycl/serve/strata-sycl.sh` — container mode (default)

Runs the engine inside the `strata-sycl-dev` Docker container:

```json
"exe": "/path/to/strata-src/sycl/serve/strata-sycl.sh"
```

- Mounts the repo at `/work` inside the container
- Shares the host's `/dev/shm` so image embeddings reach the engine
- Sets `STRATA_VERIFY_DEVICE_PLAN=1`, `STRATA_VERIFY_NO_HOST=1`, `STRATA_STAGER_THREADS=12` unless overridden
- Forwards every `STRATA_`, `ONEAPI_`, `UR_`, `IGC_`, `SYCL_`, `ZES_` variable
- The engine binary is `build-sycl-aot/strata` (AOT build, Battlemage/XMX kernels)

## `sycl/serve/strata-sycl-direct.sh` — direct mode (no container)

Runs the engine binary directly, for when the server itself runs inside the container:

```json
"exe": "/path/to/strata-src/sycl/serve/strata-sycl-direct.sh"
```

- Sources `/opt/intel/oneapi/setvars.sh`
- Executes `./build-sycl-aot/strata "$@"` in the repo directory
- No Docker, no mount, no `/dev/shm` sharing

## Choosing a mode at setup time

`sycl/setup_intel.py` writes `strata-sycl.sh` (container mode) by default. To write
`strata-sycl-direct.sh` instead, either:

```sh
export STRATA_SYCL_DIRECT=1
./setup.sh --backend sycl
```

or pass the `--direct` flag:

```sh
./setup.sh --backend sycl --direct
```

Set `STRATA_SYCL_DIRECT=0` to force container mode. The `--direct` flag takes precedence
over the env var; any other env value (or unset) defaults to container mode.

The `serve/server.py` `engine_binary()` helper recognizes both wrapper names and resolves them
to `build-sycl-aot/strata` for feature detection (e.g. `--tail-role-token` in `effort_end_args`),
so the two launchers are interchangeable from the server's point of view.

## `STRATA_SYCL_BIN` security model

Both wrappers run `build-sycl-aot/strata` by default, overridable via `STRATA_SYCL_BIN`.

The `engine_binary()` helper (used by `effort_end_args` to check for `--tail-role-token`)
resolves `STRATA_SYCL_BIN` relative to the repository root and rejects any value that escapes
the repo (for example `../../etc/passwd` or an absolute path outside the repo). In that case
it falls back to treating the wrapper itself as the binary, so a malicious `STRATA_SYCL_BIN`
cannot cause `engine_binary()` to read a file outside the repository.

Build with: `ninja -C build-sycl-aot strata`
