# PCCL Inspector Plugin

The PCCL Inspector is a plugin for the PPU Collective Communication Library (PCCL) that provides detailed, per-communicator collective and P2P performance and metadata logging. It is designed to help users analyze and debug PCCL collective and point-to-point (Send/Recv) operations by generating structured JSON or Prometheus output.

## Related Documentation

- **[Performance Exporter](exporter/example/README.md)** - Tool for analyzing and visualizing PCCL performance data from inspector logs
- **[Grafana Dashboard Template](grafana/README.md)** - Grafana dashboard for visualizing PCCL Inspector job performance metrics via Prometheus

## Folder Location

The Inspector plugin source is located in:

```
plugins/profiler/inspector/
```

## Building the Inspector Plugin

To build the Inspector plugin into `build/lib/`, run from `plugins/profiler/inspector/`:

```bash
make BUILDDIR=../../../build/lib
```

Build PCCL first to generate `build/include/`, and set `PPU_SDK` to the installed SDK directory. When `BUILDDIR` is omitted, `make` writes `libpccl-profiler-inspector.so` to the current directory.

### Build Options

The Makefile supports the following build options:

- **BUILDDIR**: Output directory for `libpccl-profiler-inspector.so` (default: `.`)
- **DEBUG=1**: Enable debug build with additional debugging information
- **NCCL_INSPECTOR_ENABLE_WARN=1**: Emit inspector diagnostic messages at `WARN` level instead of `INFO` (default: `0`)

Example debug build:
```bash
make DEBUG=1 BUILDDIR=../../../build/lib
```

### Build Output

The build process creates:
- `libpccl-profiler-inspector.so`: The main inspector plugin library
- `version.cc`: Auto-generated version information from git

## Using PCCL Inspector

### Key Differences from Normal PCCL Usage

The main difference between running PCCL with the Inspector plugin versus running PCCL normally is the addition of environment variables that enable performance logging:

**Normal PCCL Run:**
```bash
# Standard PCCL execution
./your_pccl_application
```

**PCCL Inspector Run:**
```bash
# PCCL Inspector enabled execution
export PCCL_PROFILER_PLUGIN=/path/to/pccl/build/lib/libpccl-profiler-inspector.so
export PCCL_INSPECTOR_ENABLE=1
export PCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS=500
./your_pccl_application
```

### Required Environment Variables

- `PCCL_PROFILER_PLUGIN=/path/to/pccl/build/lib/libpccl-profiler-inspector.so`
  Loads the Inspector plugin into PCCL.
- `PCCL_INSPECTOR_ENABLE=1`
  Enables the Inspector plugin.

### Optional Environment Variables

- `PCCL_INSPECTOR_ENABLE_P2P=<0|1>` (default: `1`)
  Enables or disables Send/Recv P2P tracking.
- `PCCL_INSPECTOR_DUMP_THREAD_ENABLE=<0|1>` (default: `1`)
  Enables or disables the internal dump thread.
- `PCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS=<interval>` (default: `-1`)
  Sets the interval (in microseconds) for the internal dump thread to write output. A value of `-1` (default) disables starting the internal dump thread. A value of `0` enables continuous dumping (dumps as fast as possible). Set to a positive value to enable periodic dumps at the specified interval (e.g., `500` for every 500 µs). When Prometheus mode is enabled (`PCCL_INSPECTOR_PROM_DUMP=1`), a minimum of `30000000` (30 seconds) is enforced to match the node exporter polling interval.
- `PCCL_INSPECTOR_DUMP_DIR=<output_dir>`
  Sets the output directory for logs. If not set, defaults to `pccl-inspector-unknown-jobid` or `pccl-inspector-<slurm_job_id>` if running under SLURM.
- `PCCL_INSPECTOR_DUMP_VERBOSE=<0|1>` (default: `0`)
  Enables verbose output including event trace information.
- `PCCL_INSPECTOR_PROM_DUMP=<0|1>` (default: `0`)
  Enables Prometheus format for textfile node exporter output instead of JSON Lines.
- `PCCL_INSPECTOR_DUMP_MIN_SIZE_BYTES=<bytes>` (default: `8192`)
  Minimum message size (bytes) to be tracked by inspector.
- `PCCL_INSPECTOR_DUMP_COLL_RING_SIZE=<entries>` (default: `1024`)
  Per-communicator completed-collective ring buffer capacity.
- `PCCL_INSPECTOR_DUMP_P2P_RING_SIZE=<entries>` (default: `1024`)
  Per-communicator completed-P2P ring buffer capacity.
- `PCCL_INSPECTOR_COLL_POOL_SIZE=<entries>` (default: `256`)
  Collective event pool initial size and growth stride.
- `PCCL_INSPECTOR_P2P_POOL_SIZE=<entries>` (default: `256`)
  P2P event pool initial size and growth stride.
- `PCCL_INSPECTOR_COMM_POOL_SIZE=<entries>` (default: `256`)
  Communicator info pool initial size and growth stride.
- `PCCL_INSPECTOR_POOL_GROW=<0|1>` (default: `1`)
  Enables or disables dynamic growth of event pools beyond their initial size.
- `PCCL_INSPECTOR_REQUIRE_KERNEL_TIMING=<0|1>` (default: `1`)
  When enabled (default), only events with GPU-based kernel timing (`kernel_gpu`) are recorded. Events that fall back to CPU-measured timing (`kernel_cpu` or `collective_cpu`) are discarded. Set to `0` to retain all events regardless of timing source.

Note: All `PCCL_INSPECTOR_*` environment variables also accept the corresponding `NCCL_INSPECTOR_*` prefix for compatibility (`PCCL_*` takes precedence when both are set).

### Debugging

To see detailed Inspector plugin messages, use PCCL's debug subsystem filtering. The Inspector uses the `PROFILE` subsystem:

```bash
# Show only Inspector messages
export PCCL_DEBUG=INFO
export PCCL_DEBUG_SUBSYS=PROFILE

# Show Inspector messages along with other subsystems
export PCCL_DEBUG=INFO
export PCCL_DEBUG_SUBSYS=INIT,PROFILE

# Show all debug messages (including Inspector)
export PCCL_DEBUG=INFO
export PCCL_DEBUG_SUBSYS=ALL
```

Inspector messages will appear with your configured `PCCL_DEBUG` level and will show:
- Plugin initialization and configuration
- Dump thread status and intervals
- File creation and locations (with device UUIDs for Prometheus mode)
- Error conditions and warnings

### Example Usage

**Single Node:**
```bash
export PCCL_PROFILER_PLUGIN=/path/to/pccl/build/lib/libpccl-profiler-inspector.so
export PCCL_INSPECTOR_ENABLE=1
export PCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS=500
./pccl-tests/build/alltoallv_perf -b 64K -e 16M -f 2 -g 8
```

**Multi-Node (SLURM):**
```bash
# Add these environment variables to your SLURM script
export PCCL_PROFILER_PLUGIN=/path/to/pccl/build/lib/libpccl-profiler-inspector.so
export PCCL_INSPECTOR_ENABLE=1
export PCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS=500
export PCCL_INSPECTOR_DUMP_DIR=/path/to/logs/${SLURM_JOB_ID}/

# Then run your normal PCCL application
srun your_pccl_application
```

**Prometheus Output Mode (for node exporter)**

**Example Prometheus Setup:**
```bash
export PCCL_PROFILER_PLUGIN=/path/to/pccl/build/lib/libpccl-profiler-inspector.so
export PCCL_INSPECTOR_ENABLE=1
export PCCL_INSPECTOR_PROM_DUMP=1
export PCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS=30000000  # 30 seconds
export PCCL_INSPECTOR_DUMP_DIR=/var/lib/node_exporter/pccl_inspector/
```

Note: Prometheus mode enforces a minimum dump interval of 30 seconds (30,000,000 microseconds) to match the node exporter polling interval.

**Exported Metrics:**
- `pccl_bus_bandwidth_gbs` - PCCL bus bandwidth in GB/s (collectives)
- `pccl_collective_exec_time_microseconds` - Execution time in microseconds (collectives)
- `pccl_p2p_bus_bandwidth_gbs` - PCCL P2P bus bandwidth in GB/s
- `pccl_p2p_exec_time_microseconds` - P2P execution time in microseconds

When P2P tracking is enabled (`PCCL_INSPECTOR_ENABLE_P2P=1`), Prometheus output includes P2P metrics with a `p2p_operation` label (e.g., `Send`, `Recv`).

**Labels:**
- Collectives: `version`, `slurm_job_id`, `node`, `gpu`, `comm_name`, `n_nodes`, `nranks`, `collective`, `message_size`, `algo_proto`
- P2P: `version`, `slurm_job_id`, `node`, `gpu`, `comm_name`, `n_nodes`, `nranks`, `p2p_operation`, `message_size`

`message_size` is a bucketed range string (for example `4-5GB`).

**Current Metric Format Examples:**
```
pccl_bus_bandwidth_gbs{version="v5.1",slurm_job_id="unknown",node="example-node",gpu="GPU0",comm_name="DP Group 0",n_nodes="1",nranks="4",collective="AllReduce",message_size="4-5GB",algo_proto="Ring_Simple"} 678.263
pccl_collective_exec_time_microseconds{version="v5.1",slurm_job_id="unknown",node="example-node",gpu="GPU0",comm_name="DP Group 0",n_nodes="1",nranks="4",collective="AllReduce",message_size="4-5GB",algo_proto="Ring_Simple"} 9498.47
pccl_p2p_bus_bandwidth_gbs{version="v5.1",slurm_job_id="unknown",node="example-node",gpu="GPU0",comm_name="DP Group 0",n_nodes="1",nranks="4",p2p_operation="Send",message_size="512-513MB"} 464.9
pccl_p2p_exec_time_microseconds{version="v5.1",slurm_job_id="unknown",node="example-node",gpu="GPU0",comm_name="DP Group 0",n_nodes="1",nranks="4",p2p_operation="Send",message_size="512-513MB"} 1154.87
```

## Output Example

Each output file contains JSON objects with the following structure (one line per completed collective or P2P operation):

**Collective (`coll_perf`):**
```json
{
  "header": {
    "id": "0x7f8c496ae9f661",
    "comm_name": "unknown",
    "rank": 2,
    "n_ranks": 8,
    "nnodes": 1
  },
  "metadata": {
    "inspector_output_format_version": "v4.0",
    "git_rev": "",
    "rec_mechanism": "pccl_profiler_interface",
    "dump_timestamp_us": 1748030377748202,
    "hostname": "example-hostname",
    "pid": 1639453
  },
  "coll_perf": {
    "coll": "AllReduce",
    "coll_sn": 1407,
    "coll_msg_size_bytes": 17179869184,
    "coll_exec_time_us": 61974,
    "coll_timing_source": "kernel_gpu",
    "coll_algobw_gbs": 277.210914,
    "coll_busbw_gbs": 485.119099
  }
}
```

**P2P (`p2p_perf`):**
```json
{
  "header": {
    "id": "0x7f8c496ae9f661",
    "comm_name": "unknown",
    "rank": 0,
    "n_ranks": 8,
    "nnodes": 1
  },
  "metadata": {
    "inspector_output_format_version": "v4.0",
    "git_rev": "",
    "rec_mechanism": "pccl_profiler_interface",
    "dump_timestamp_us": 1748030377748300,
    "hostname": "example-hostname",
    "pid": 1639453
  },
  "p2p_perf": {
    "p2p": "Send",
    "p2p_sn": 405,
    "p2p_peer": 2,
    "p2p_msg_size_bytes": 2796192,
    "p2p_exec_time_us": 44,
    "p2p_timing_source": "kernel_gpu",
    "p2p_algobw_gbs": 63.549818,
    "p2p_busbw_gbs": 63.549818
  }
}
```

## Output Example Verbose

To enable verbose output with event trace information, set the `PCCL_INSPECTOR_DUMP_VERBOSE=1` environment variable:

```bash
export PCCL_INSPECTOR_DUMP_VERBOSE=1
```

This will include additional event trace information in the JSON output, showing the sequence of callbacks and timestamps for each individual event.

```json
{
  "header": {
    "id": "0xe62dedaa97644a",
    "comm_name": "unknown",
    "rank": 4,
    "n_ranks": 8,
    "nnodes": 1
  },
  "metadata": {
    "inspector_output_format_version": "v4.0",
    "git_rev": "9019a1912-dirty",
    "rec_mechanism": "pccl_profiler_interface",
    "dump_timestamp_us": 1752867229276385,
    "hostname": "example-hostname",
    "pid": 438776
  },
  "coll_perf": {
    "coll": "ReduceScatter",
    "coll_sn": 1231,
    "coll_msg_size_bytes": 2147483648,
    "coll_exec_time_us": 41057,
    "coll_timing_source": "kernel_gpu",
    "coll_algobw_gbs": 418.439467,
    "coll_busbw_gbs": 366.134533,
    "event_trace_sn": {
      "coll_start_sn": 1,
      "coll_stop_sn": 2,
      "kernel_events": [
        {
          "channel_id": 0,
          "kernel_start_sn": 3,
          "kernel_stop_sn": 48,
          "kernel_record_sn": 47
        }
      ]
    },
    "event_trace_ts": {
      "coll_start_ts": 1752867229235059,
      "coll_stop_ts": 1752867229235064,
      "kernel_events": [
        {
          "channel_id": 0,
          "kernel_start_ts": 1752867229235181,
          "kernel_stop_ts": 1752867229275811,
          "kernel_record_ts": 1752867229275811
        }
      ]
    }
  }
}
```

Multiple such JSON objects are written, one per completed collective or P2P operation per communicator.

## Output Directory

- By default, output directory is auto-generated based on:
  - `pccl-inspector-<jobid>` if `SLURM_JOBID` is set
  - `pccl-inspector-unknown-jobid` otherwise
- You can override this with the `PCCL_INSPECTOR_DUMP_DIR` environment variable.
- For Prometheus integration, set it to a directory where Prometheus exporter can scrape it from (e.g., `PCCL_INSPECTOR_DUMP_DIR=/var/lib/node_exporter/pccl_inspector`).

## Output File Size Estimates

The size of output files depends on the output format and usage patterns:

**JSON Mode** (`PCCL_INSPECTOR_PROM_DUMP=0`, default):
- File size **grows continuously** throughout the application lifetime
- Each completed collective or P2P operation adds a new JSON entry to the log file
- File size is proportional to:
  - Total number of collective and P2P operations executed
  - Number of parallel/overlapping communicators the process (PID) participates in
- Estimate: ~200-500 bytes per operation

**Prometheus Mode** (`PCCL_INSPECTOR_PROM_DUMP=1`):
- File size is **bounded** (does not grow indefinitely)
- Files are rewritten periodically (default: every 30 seconds based on `PCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS`)
- Each file contains only the most recent bucketed metrics snapshot per GPU device

## Additional Notes

- The plugin is compatible with standard PCCL workflows and can be used in both single-node and multi-node (SLURM) environments.
- For more details, see the source code and comments in `plugins/profiler/inspector/`.
