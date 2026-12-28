// The kernel that empties the channel, spec-02 section 6.
//
// It is compiled separately from everything else in this directory and reaches
// the tool as a fatbin embedded in the host object, because it is launched into
// the traced program's own context by nvbit_launch_kernel and therefore has to
// be a module the tool can load rather than a function the tool can call.
//
// One block of one thread. What it does is not work: the channel's remaining
// bytes are made visible to the receiving thread, and nothing else in this tool
// can do that, because the buffer's write pointers are device state.

#include "utils/channel.hpp"

extern "C" __global__ void flush_channel(ChannelDev* channel_dev) { channel_dev->flush(); }
