#pragma once

#include <stdexcept>
#include <cuda_runtime.h>

#include <harness/check/check.cuh>

namespace harness {
    namespace detail {

    // Owns exactly one CUDA event: creates it, destroys it.
    class Event {
    public:
        Event() { CUDA_CHECK(cudaEventCreate(&event_)); }
        ~Event() { cudaEventDestroy(event_); }

        // An Event owns its handle, so copying it would destroy it twice.
        Event(const Event &) = delete;
        Event &operator=(const Event &) = delete;

        cudaEvent_t get() const { return event_; }

    private:
        cudaEvent_t event_{};
    };

    }  // namespace detail

    class GpuTimer {
        public:
            //cudaEventRecord drops the marker into the GPU's queue of work.  
            //The timestamp is taken when the GPU reaches the marker, not when the CPU makes the call.
            //The stream argument says which queue to put the marker in
            
            //0 is the default stream, where all the kernels will run for now. If you ever run a kernel on another stream, 
            //pass that same stream here. 
            //A marker in a different queue than the kernel measures the wrong thing.
            
            //start_.get() gets the raw event handle out of the Event helper, since CUDA functions need the raw handle.
            void start(cudaStream_t stream = 0)
            {
                started_ = stopped_ = false;
                CUDA_CHECK(cudaEventRecord(start_.get(), stream));
                start_stream_ = stream;
                started_ = true;
            }

            void stop(cudaStream_t stream = 0)
            {
                if (!started_) throw std::logic_error("GpuTimer::stop() called before start()");
                if (stream != start_stream_)
                    throw std::logic_error("GpuTimer::stop() called on a different stream than start()");
                stopped_ = false;
                CUDA_CHECK(cudaEventRecord(stop_.get(), stream));
                stopped_ = true;
            }
            // Waits until the GPU has reached the stop marker, then returns the
            // time between the two markers in milliseconds.
            //const after the parentheses promises the function doesn't change the timer
            
            //Calling elapsed_ms() without having called start() and stop() first should throw a CudaError
            float elapsed_ms() const
            {
                        if (!started_ || !stopped_) {
                            throw std::logic_error(
                                "GpuTimer::elapsed_ms() requires start() and stop() first");
                        }
                //cudaEventSynchronize(stop_) blocks the CPU until the GPU has reached the stop marker
                CUDA_CHECK(cudaEventSynchronize(stop_.get()));
                //cudaEventElapsedTime writes the time between the two markers, in milliseconds, into ms
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, start_.get(), stop_.get()));
                return ms;
            }
            // usage :
            // harness::GpuTimer timer;
            // timer.start();
            // my_kernel<<<grid, block>>>(...);
            // timer.stop();
            // float ms = timer.elapsed_ms();
        private:
            // start_ and stop_ are the two markers. 
            //Each Event creates its CUDA event
            // on construction and destroys it on destruction.
            detail::Event start_;
            detail::Event stop_;
            cudaStream_t start_stream_ = 0;
            bool started_ = false;
            bool stopped_ = false;
    };

}  // namespace harness