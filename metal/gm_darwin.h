// A thin C face over Metal: only scalars, bytes and opaque handles cross.
// All policy (what to dispatch, where to put barriers, what to keep resident)
// lives in goc.
#pragma once
#include <stddef.h>
#include <stdint.h>

// 0 when there is no usable GPU.
int32_t  gmInit(void);
int32_t  gmName(uint8_t* out, size_t cap);
uint64_t gmWorkingSet(void);
uint64_t gmMaxBuffer(void);

// Compiles MSL source. 0 on failure, with the compiler's message in err.
uint64_t gmLibrary(const uint8_t* src, size_t len, uint8_t* err, size_t errCap);
// consts are int32 function constants 0..n-1. *width gets the simd width.
uint64_t gmPipeline(uint64_t lib, const uint8_t* name, size_t nameLen, const int32_t* consts, size_t n, uint8_t* err, size_t errCap);

uint64_t gmBuffer(uint64_t bytes);                    // shared, zeroed
uint64_t gmBufferNoCopy(uint64_t addr, uint64_t bytes); // page aligned
uint64_t gmContents(uint64_t buf);
void     gmRelease(uint64_t h);
void     gmResident(const uint64_t* bufs, size_t n);  // keep these wired

uint64_t gmBegin(void);
// binds bufs[i]+offs[i] at index i, args at index nbuf, and dispatches
// groups (g) of threads (t). tgmem bytes of threadgroup memory at index 0.
void     gmDispatch(uint64_t cmd, uint64_t pipe, const uint64_t* bufs, size_t nbuf, const uint64_t* offs,
                    const uint8_t* args, size_t argLen, int32_t tgmem,
                    int32_t gx, int32_t gy, int32_t gz, int32_t tx);
void     gmBarrier(uint64_t cmd);
void     gmCommit(uint64_t cmd);
// Waits, frees the command and gives the GPU seconds it took; negative on error.
void     gmNoCache(int32_t fd);
double   gmWait(uint64_t cmd, uint8_t* err, size_t errCap);
double   gmNow(void);
