# PCCL environment plugin

A site can provide configuration through a shared library. Each process initializes one provider for all communicators. Only PCCL configuration queries use it.

## Select a provider

| `PCCL_ENV_PLUGIN` | Selection |
| --- | --- |
| Unset or empty | Try `libpccl-env.so` |
| `example` | Try the supplied name, then `libpccl-env-example.so` |
| Library name or path | Open the specified library |
| `none` (case-insensitive) | Use the built-in process environment |

PCCL reads the user file selected by `PCCL_CONF_FILE` (or `NCCL_CONF_FILE`), defaulting to `~/.pccl.conf`, then `/etc/pccl.conf`. Existing process settings win over the user file, which wins over the system file. This applies across both aliases even when the plugin is disabled. Within a source, `PCCL_` wins over `NCCL_`. For example, an exported `NCCL_BUFFSIZE` wins over `PCCL_BUFFSIZE` in a file. The plugin selectors are independent. Set `PCCL_ENV_PLUGIN` for PCCL.

If the library or a usable interface is missing, PCCL uses the built-in provider. An error from a selected plugin's synchronous initialization fails startup and parameter reads. Start a new process to retry. In a group, check the return value of each communicator initialization call. Provider initialization can fail before a job is queued, so checking only `pcclGroupEnd()` can miss this error.

Set global logging options such as `PCCL_DEBUG` and `PCCL_DEBUG_FILE` in the process or configuration files before startup. Global log initialization reads these settings directly from the process environment and file defaults to avoid calling an external provider under the logging lock. The v2 callback uses the same log level and subsystem filters as PCCL.

## Build the example

From the source root, build the self-contained C example and set these variables on each rank before launching the application.

```sh
make -C plugins/env/example
export PCCL_ENV_PLUGIN="$PWD/plugins/env/example/libpccl-env-example.so"
export PCCL_DEBUG=INFO
```

Look for `ENV/Plugin: Using pcclEnvExample (v2)`. The example logs its initialization and delegates each query to `getenv(name)`. To select it by suffix, add the example directory to `LD_LIBRARY_PATH` and set `PCCL_ENV_PLUGIN=example`.

## Implement a provider

The example's `pccl/env.h` is self-contained. It can be included before or after the matching public `pccl.h`, `pccl_common.h` or `pccl_net.h`. With older PCCL headers, include the public headers first.

Export the C symbol `pcclEnvPlugin_v2` with default visibility. PCCL prefers v2 and accepts `pcclEnvPlugin_v1` for older providers. Link only trusted libraries.

- `init` receives the PCCL version. v2 also receives the PCCL logger. Return success only when ready. Both versions reject `pcclInProgress` as invalid usage. On failure the plugin must release its own resources.
- `getEnv` calls may run concurrently, even for the same key. Synchronize access to shared mutable state.
- `getEnv` returns a borrowed string or `NULL`. PCCL queries the preferred spelling first and tries its alias only on `NULL`. An empty string counts as present. Delegate unhandled keys to `getenv` to inherit process and file settings. Keep each string valid and immutable until the next query for that key or `finalize`, and until all outstanding readers have finished. A second query can start while another thread is still parsing the first result. For concurrent use, keep immutable storage through `finalize`. A new value needs separate storage. When delegating to `getenv`, leave the corresponding environment entries unchanged.
- `finalize` releases plugin state after successful initialization. Finish all PCCL work and destroy communicators before exit or unloading PCCL. Keep callback state alive through finalization and avoid reentering PCCL from callbacks except through the supplied logger.

Report initialization errors by returning an error code. A library's constructors can register parameters before PCCL checks its ABI. PCCL therefore keeps the library loaded through shutdown even if discovery or initialization fails. Registered objects and their metadata must remain valid for all users, including parameter dumps.

If shutdown interrupts `init`, PCCL does not wait for or publish the unfinished provider. If a callback calls `exit()`, PCCL skips finalizing and unloading the interrupted library. Reentrant initialization on that thread returns `pcclInvalidUsage`. Finish all reads before shutdown, including use of any returned pointers.

PCCL parses and caches values as usual. `PCCL_NO_CACHE` applies only to parameters that support it. The runtime launch-blocking setting is taken from the process.
