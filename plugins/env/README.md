# PCCL Environment Plugin

An environment plugin provides configuration values to PCCL. It runs on the host and is shared by all communicators in a process. Each process in a distributed job loads and initializes its own provider.

## Select a provider

| `PCCL_ENV_PLUGIN` | Selection |
| --- | --- |
| Unset or empty | `libpccl-env.so` on the dynamic loader's library path |
| `example` | Try the supplied name, then `libpccl-env-example.so` |
| `libpccl-env-example.so` or `/path/to/libpccl-env-example.so` | Load the specified library |
| `none` (case-insensitive) | Use PCCL's built-in process-environment provider |

PCCL reads the configuration files before selecting the provider. `PCCL_CONF_FILE` (or `NCCL_CONF_FILE`) selects the user file and defaults to `~/.pccl.conf`. Process variables take priority over the user file, which takes priority over `/etc/pccl.conf`. This ordering applies to both spellings of a key, including with the plugin disabled. Within the same source, `PCCL_` takes priority over `NCCL_`. For example, an exported `NCCL_BUFFSIZE` now takes priority over `PCCL_BUFFSIZE` in a configuration file. Set `PCCL_ENV_PLUGIN` in the process or in one of these files. The selector uses the PCCL spelling so an independent NCCL installation can select its own plugin.

PCCL uses its built-in provider if the library is unavailable or lacks a supported interface. External provider discovery uses glibc ELF symbol metadata to validate the exported table. Builds without that metadata use the built-in provider. Set `PCCL_DEBUG=INFO` to see discovery diagnostics. Global debug setup uses the process environment because it is also needed during plugin discovery.

Once PCCL selects a valid interface, an error from its `init` fails environment initialization for this process. Configuration read errors and provider initialization errors propagate to communicator startup, `pcclGetUniqueId` and status-returning parameter reads. A failed read does not populate the parameter cache. Correct the configuration and start a fresh process to retry.

## Build and run the example

The v2 example logs the PCCL version at initialization and delegates each lookup to `getenv(name)`. Build PCCL first and source the SAIL SDK environment. From the PCCL source root, run the following commands.

```sh
make -C plugins/env/example
export PCCL_ENV_PLUGIN="$PWD/plugins/env/example/libpccl-env-example.so"
export PCCL_DEBUG=INFO
```

Launch your application with these variables on every rank. Look for `ENV/Plugin: Using pcclEnvExample (v2)` in the initialization log. For selection by suffix, add the plugin directory to `LD_LIBRARY_PATH` and set `PCCL_ENV_PLUGIN=example`. For a standalone build, set `PCCL_HOME` to a PCCL installation that includes `pccl_env.h` and `PPU_SDK` to the SDK root.

## Implement the interface

Include `pccl_env.h` and export the C symbol `pcclEnvPlugin_v2` with default visibility. PCCL tries v2 first and also accepts a library that exports `pcclEnvPlugin_v1`. Both versions supply a name and three callbacks. PCCL initializes only the first valid interface, once per process.

- `init` receives the PCCL version and runs synchronously before queries. In v2 it also receives PCCL's logging callback. For example, use `PCCL_LOG_INFO` and `PCCL_ENV` to send configuration diagnostics through the regular PCCL logger. A failing `init` must release any resources it allocated. PCCL treats `pcclInProgress` as `pcclInvalidUsage` because the interface has no asynchronous completion callback.
- `getEnv` returns a string or `NULL` for an absent key. PCCL queries `PCCL_` before the corresponding `NCCL_` alias and uses the first non-null result. To inherit process variables and file defaults, delegate unhandled keys to `getenv`. Keep returned strings valid until finalization and accept concurrent lookups. Typed and legacy parameter parsers use temporary copies. PCCL retains immutable copies for direct callers that borrow pointers. Keep callbacks fast and avoid calls back into PCCL from plugin callbacks or shared-library constructors and destructors.
- `finalize` runs once after successful initialization during normal process exit or when glibc unloads PCCL. PCCL switches new queries to `getenv` and drains active callbacks first. Finish collective work and destroy communicators before exiting. Keep the plugin name valid until finalization starts and keep callback state alive through finalization. For C++ state that requires destruction, own its lifetime explicitly and release it in `finalize`. Static or function-local static destructors registered after PCCL's exit hook may run first.

PCCL continues to parse and cache parameter values after lookup. `PCCL_NO_CACHE` retains its existing behavior for parameters that support it. Settings that PCCL consumes once during initialization, such as interface selection, still require a fresh process for changes to take effect. Supply compatible communication settings across ranks.

The host regression suite runs with `bash plugins/env/tests/check.sh` after building PCCL and sourcing the SDK environment. It also runs as part of `build.sh --enable_tests`.
