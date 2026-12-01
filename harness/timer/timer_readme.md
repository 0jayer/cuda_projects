# GPU timer

This folder contains a small, header-only CUDA-event timer. It measures work
queued on a CUDA stream and reports elapsed time in milliseconds. The API is in
namespace `harness`:

```cpp
#include <harness/check/check.cuh>
#include <harness/timer/gpu_timer.cuh>
```

## File and responsibilities

### `gpu_timer.cuh`

Defines the internal `harness::detail::Event` resource owner and the public
`harness::GpuTimer`.

`harness::GpuTimer::start(cudaStream_t stream = 0)`:

- Input: the stream on which to record the start event; defaults to stream `0`.
- Behavior: clears the prior stopped state, records the start event in that
  stream, and marks the timer started.
- Reuse: calling `start()` again begins a new measurement.

`harness::GpuTimer::stop(cudaStream_t stream = 0)`:

- Input: the stream on which to record the stop event; defaults to stream `0`.
- Behavior: records the stop event after work previously queued to that stream.
- Preconditions: `start()` must have been called, and the stream must match
  the stream passed to `start()`. Violations throw `std::logic_error`.

`harness::GpuTimer::elapsed_ms() const`:

- Input: none.
- Behavior: requires both `start()` and `stop()`, synchronizes the stop event,
  and returns the event-to-event duration as a `float` in milliseconds.
- Preconditions: calling before a completed `start()`/`stop()` pair throws
  `std::logic_error`.
- CUDA failures: event creation, recording, synchronization, or elapsed-time
  errors propagate as `harness::CudaError` through `CUDA_CHECK`.

The timer owns two CUDA events. Its internal `Event` type is non-copyable and
destroys its CUDA event when it goes out of scope. Event-destruction errors
are ignored because destruction is performed by a non-throwing destructor.

## SRP and OCP

The implementation follows SRP: `Event` owns one CUDA event, while
`GpuTimer` coordinates the start/stop markers and validates measurement state.
The stream parameter lets the same timer measure work on different streams
without changing its implementation.

The API is a focused concrete timer rather than a general timing framework.
New independent timing strategies or reporting features should be added in
separate headers, not folded into `GpuTimer`. No current design change is
needed for the timer's stated responsibility.

## Usage

Record both events on the same stream as the work being measured:

```cpp
cudaStream_t stream = 0;
harness::GpuTimer timer;
timer.start(stream);

kernel<<<grid, block, 0, stream>>>(args...);
CUDA_CHECK_LAST();

timer.stop(stream);
const float milliseconds = timer.elapsed_ms();
```

`elapsed_ms()` waits for the stop event, so it blocks the calling host thread
until the measured stream reaches that event. Only work ordered between the
two markers in the selected stream is measured; work submitted to another
stream is not included unless the streams are explicitly synchronized.

## Test coverage

`tests/timer/test_gpu_timer.cu` is built as `test_gpu_timer`; CTest registers
it as `gpu_timer_harness` from `tests/CMakeLists.txt`. It checks that elapsed
time is positive for GPU work, larger work takes longer, a timer can be reused,
the measurement reflects GPU rather than host launch time, and invalid
`elapsed_ms()` state throws.

The test uses a CUDA kernel and requires a configured CUDA Toolkit and a usable
NVIDIA GPU with compute capability 7.0 or newer (`__nanosleep` is used by the
test).

Run just this test with:

```sh
cmake -S . -B build
cmake --build build --target test_gpu_timer -j2
ctest --test-dir build -R '^gpu_timer_harness$' --output-on-failure
```
