# Radxa Zero — Raw Camera Recorder Handoff

**Purpose:** Transfer the design and current C++ implementation to another engineer or a coding agent for hardware integration and validation.

**Status:** Linux C++17 source compiles with GCC and has passed basic CLI/error-path checks. The physical Radxa camera and SD card have not been tested. This is a working implementation candidate, not a verified hardware release.

## 1. Objective and scope

Record uncompressed camera frames continuously at 30 FPS to a microSD card on Radxa Zero, with minimal CPU overhead and measurable frame loss.

Initial target: **1280 × 720, NV12, 30 FPS**. NV12 is uncompressed YUV420 video, not original sensor Bayer RAW. If original Bayer data is required, select the actual sensor capture node and its native bit depth, packing and FourCC; revise throughput and playback accordingly.

The exact board revision (Zero vs Zero 3W/3E), camera model, USB/MIPI interface, kernel/BSP, available RAM and SD card model are not yet confirmed. Do not assume that NV12 or 30 FPS is available until the target device is queried.

### Requirements

- Capture native camera buffers through Linux V4L2 MMAP.
- Avoid OpenCV, image encoders, color conversion and saving one file per frame.
- Separate capture and storage threads using a bounded, preallocated RAM ring.
- Return camera buffers promptly; never wait for disk I/O in the capture thread.
- Preserve native frame bytes and driver-provided timestamps and sequence numbers.
- Segment recordings, report frame losses and handle Ctrl+C cleanly.
- Detect errors such as a full disk, failed writes and unsupported camera formats.
- Run without third-party C++ libraries and without network access after compilation.

## 2. Throughput and sizing

For tightly packed pixels, in decimal MB/s:

| Format | Bytes/pixel | 720p30 | 1080p30 |
|---|---:|---:|---:|
| Gray8 | 1 | 27.65 | 62.21 |
| NV12/YUV420 | 1.5 | 41.47 | 93.31 |
| YUYV/YUV422 | 2 | 55.30 | 124.42 |
| RGB888 | 3 | 82.94 | 186.62 |

At 720p30 NV12:

- Frame payload = 1280 × 720 × 1.5 = 1,382,400 bytes.
- Inter-frame interval = 33.33 ms.
- Approximately 2.49 GB per minute; 149.30 GB per hour.
- 96 tightly packed frames require 132.71 MB of RAM (126.56 MiB).
- An empty 96-slot ring covers up to 3.2 seconds of complete writer inactivity, excluding frames already pending.
- Actual memory allocation can be larger because the driver may pad rows, planes or MMAP buffers.

Aim for **at least 60 MB/s sustained** SD card writes at 720p NV12. Measure on the Radxa itself, not a PC card reader. V30 guarantees only 30 MB/s under its defined conditions and is insufficient as a guarantee for 41.47 MB/s raw recording. Faster advertised ratings do not guarantee the host can achieve them.

An SD card or interface that is slower than the incoming stream cannot be rescued by a finite RAM buffer. If necessary, use faster supported storage, lower resolution, lower frame rate or a smaller native pixel format. Do not silently introduce lossy compression.

## 3. Architecture

```text
 Camera / ISP
      |
      v
 V4L2 DMA + MMAP buffers (request 8)
      |
      v
 Capture thread (poll -> DQBUF)
      |
      | copy native payload into free preallocated slot
      | timestamp + sequence + flags + plane sizes
      | promptly QBUF the driver buffer
      v
 Bounded SPSC ring (default 96 slots)
      |
      v
 Writer thread (write bytes + CSV record)
      |
      v
 Sequential .raw and .csv files on SD card
```

### Capture thread

1. Configure the correct V4L2 capture device and negotiate resolution/FourCC.
2. Request MMAP buffers, map them and enqueue all buffers.
3. Start streaming.
4. Poll, dequeue a completed frame, validate its payload and inspect sequence/flags.
5. If the application ring is full, discard the new frame and increment the overrun counter.
6. Otherwise copy the bytes into the reserved slot, immediately requeue the driver buffer, publish the slot and signal the writer.
7. Repeat until shutdown or a capture/writer error.

This deliberately uses one explicit copy per accepted frame. Merely passing pointers to V4L2 buffers would require keeping those driver buffers owned by the application until the writer finishes, potentially starving capture during SD delays. Ordinary file writes can involve additional kernel copies.

### Writer thread

1. Wait for a published frame.
2. Open a new segment if needed.
3. Append the native frame bytes to its RAW file.
4. Append frame metadata to its associated CSV.
5. Release the ring slot only after these writes succeed.
6. Close and fdatasync both files after the configured number of written frames.
7. On shutdown, drain queued frames and finish the current segment. On write/sync error, report the failure and stop capture.

### Default configuration

| Parameter | Default |
|---|---|
| Language | C++17 |
| Camera | User-selected /dev/videoN |
| Resolution | 1280 × 720 |
| Pixel format | NV12 |
| Requested rate | 30 FPS |
| Driver buffers | 8 requested |
| Ring capacity | 96 frames |
| Frames per segment | 1800 accepted/written frames |
| Filesystem | ext4 recommended |
| Overload policy | Drop newest frame; count and report |
| Normal shutdown | Ctrl+C / SIGTERM; drain ring, sync files |

Segment length is measured in frames, not wall-clock seconds. 1800 saved frames span approximately 60 seconds at 30 FPS with no drops.

## 4. Build and run on the target

Install dependencies if needed (prepare packages in advance for an offline target):

```bash
sudo apt install g++ v4l-utils fio
```

Inspect the camera and storage:

```bash
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --all
v4l2-ctl -d /dev/video0 --list-formats-ext
lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS
findmnt -T /mnt/sdcard
df -h /mnt/sdcard
```

Replace /dev/video0 and /mnt/sdcard with the actual capture node and mounted SD path. Confirm that the mount really is the SD card before writing. A MIPI camera might first require board-specific ISP/media-controller configuration.

Baseline camera capture without writing a file:

```bash
v4l2-ctl -d /dev/video0 \
  --set-fmt-video=width=1280,height=720,pixelformat=NV12 \
  --set-parm=30 --stream-mmap=8 --stream-count=300
```

Inspect the negotiated format and measured FPS; not every V4L2 node supports frame-rate setting.

### Baseline SD performance

Check that at least 4 GiB of free space is available. Use a newly created test file, never the block device or an existing recording.

```bash
TEST_FILE=$(mktemp /mnt/sdcard/recorder-fio-XXXXXX) && \
fio --name=sd_write --filename="$TEST_FILE" --size=4G \
    --rw=write --bs=1M --direct=1 --ioengine=sync --end_fsync=1
# Remove only this disposable benchmark file after inspection:
rm -- "$TEST_FILE"
```

Repeat on a representative, partially full card and with expected background workloads. Check sustained speed and latency spikes, not just peak throughput. A direct-I/O benchmark measures storage behavior differently from the recorder's buffered writes; follow it with real camera recording.

### Compile the recorder

The existing standalone source is available as [radxa_raw_recorder.cpp](https://chatgpt.com/library?file_id=libfile_fde3_f-e955f32a424081919ca1c8d8a51aecba_ffdaec38a23c81918691bfed226f0fb4&account_id=personal). An exact copy is embedded in Appendix A so this handoff is self-contained. Save that code block as radxa_raw_recorder.cpp if the standalone file is unavailable.

```bash
g++ -O3 -std=c++17 -Wall -Wextra -pthread \
    radxa_raw_recorder.cpp -o raw_recorder
./raw_recorder --help
```

The full CLI is:

```text
raw_recorder DEVICE NEW_DIRECTORY [WIDTH HEIGHT FPS SLOTS SEGMENT_FRAMES FOURCC]
```

Example (output directory must not already exist; its parent must exist):

```bash
./raw_recorder /dev/video0 /mnt/sdcard/recording_001 \
    1280 720 30 96 1800 NV12
```

Stop with Ctrl+C. Allow the program to finish draining and syncing before removing power or media. An example run for another format must use the device's actual supported FourCC (e.g., NM12 for V4L2 NV12M). The current implementation supports both single-plane and multi-planar capture APIs and preserves native plane payloads.

## 5. Output contract

```text
recording_001/
├── format.txt
├── segment_00000.raw
├── segment_00000.csv
├── segment_00001.raw
├── segment_00001.csv
└── ...
```

**format.txt:** negotiated width, height, FourCC, number of memory planes, per-plane strides, requested FPS, native-layout and timestamp description.

**RAW files:** concatenated byte payloads, uncompressed, no file header. For multiple memory planes, each frame stores its planes consecutively. Native padding is preserved; V4L2 per-plane data offsets are respected.

**CSV fields:**

| Field | Meaning |
|---|---|
| sequence | V4L2 driver sequence number |
| timestamp_us | Driver-provided timestamp in microseconds |
| flags | V4L2 buffer flags; identify timestamp clock/source |
| offset | Starting byte offset in this segment's RAW file |
| bytes | Total recorded frame payload size |
| planeN_bytes | Recorded byte count for plane N |

Do not assume driver timestamps are UTC or use the same clock as an IMU. Inspect timestamp flags and synchronize clock domains if using multi-sensor recordings.

### Preview a segment

On a separate computer with FFmpeg, for verified tightly packed NV12 frames only:

```bash
ffplay -f rawvideo -pixel_format nv12 \
    -video_size 1280x720 -framerate 30 segment_00000.raw
```

For NV12M, padded rows, variable payloads, or other formats, parse the CSV and negotiated layout and repack/decode on the PC. FFplay's simple fixed-size input does not handle arbitrary native padding.

### Read one recorded frame on a PC (Python)

Example for tightly packed 720p NV12 (requires NumPy only for the array conversion):

```python
import csv
import numpy as np

width, height = 1280, 720
with open("segment_00000.csv", newline="") as metadata:
    row = next(csv.DictReader(metadata))

with open("segment_00000.raw", "rb") as raw:
    raw.seek(int(row["offset"]))
    payload = raw.read(int(row["bytes"]))

assert len(payload) == width * height * 3 // 2
nv12 = np.frombuffer(payload, dtype=np.uint8).reshape(height * 3 // 2, width)
y = nv12[:height]
uv = nv12[height:]
print(row["sequence"], row["timestamp_us"], y.shape, uv.shape)
```

## 6. Validation checklist and acceptance criteria

The following are proposed engineering targets, not measured results.

| Test | Procedure | Proposed pass condition |
|---|---|---|
| Camera | Capture to memory/no file for 300 frames | Approximately 30 FPS, correct format |
| Storage | Sequential benchmark and sustained recording | ≥60 MB/s target for HD NV12; stable latency |
| Short capture | Run for 60 seconds | No queue overruns, driver sequence gaps or flagged errors; measured rate consistent with negotiated 30 FPS |
| Longer capture | Record for at least 10 minutes, if space allows (~25 GB) | Zero reported frame losses; queue not persistently rising |
| Data integrity | Compare CSV offsets/lengths against RAW byte size | No missing/truncated payloads; contiguous byte offsets |
| Visual inspection | Decode frames offline | Correct geometry, color and no corrupted frames |
| Shutdown | Ctrl+C during a recording | Ring drains, files synchronize, normal exit |
| Overload | Deliberately use a slow test destination with enough free space | Queue drops counted, no silent overwrites or deadlock |
| Full disk | Use isolated disposable test filesystem with limited capacity | Write error reported; capture stops, nonzero exit |
| Resource load | Monitor CPU, resident memory, I/O, temperature and throttling | Within application budgets; no OOM |
| Timestamp | Check flags, sequence and timestamp deltas | Expected ~33.33 ms intervals; investigate gaps and monotonicity |
| Restart | Stop then restart with a new directory | New output does not overwrite previous recording |

The recorder reports capture FPS, queue occupancy, driver sequence gaps, overrun drops, flagged bad frames, written frames and peak queue occupancy. It returns nonzero for observed losses or an error. It cannot necessarily detect every loss invisible to a driver's sequence counter; compare timestamps and expected rates as well.

## 7. Known limitations and follow-up tasks

- Hardware performance and stable 30 FPS are **unverified**. Compile/CLI tests ran on a Linux development host, not the actual Radxa.
- Current code prefers the multi-planar API if advertised; if a device advertises both but the desired format is single-plane-only, select/fallback to that API.
- Camera rate setting through VIDIOC_S_PARM is best effort. Some ISP pipelines require sensor/subdevice controls.
- No special real-time scheduling or CPU affinity is used; profile first.
- The default write path uses Linux buffered I/O; the kernel page cache can hide temporary SD delays and adds memory pressure. Monitor dirty-page writeback and queue occupancy during long recordings.
- Per-segment fdatasync improves durability, but abrupt power loss may lose the current segment or directory metadata. Directory fsync, explicit crash recovery and atomic finalized-segment names are future hardening tasks.
- The writer can block inside write/fdatasync during a storage fault. Robust timeout/watchdog/supervision and free-space policy should be added for unattended use.
- No automatic camera restart, disk rotation/deletion, maximum duration, service unit or structured metrics export yet.
- Native layout is preserved rather than normalized. Validate row/plane padding, colorspace and bit depth for the selected camera; add richer format metadata or an offline unpacker if needed.
- If the measured sustained data rate exceeds actual SD throughput, optimize the storage choice or negotiate a smaller native format before considering other changes.

### Instructions to the receiving coding agent

1. Read this document and use Appendix A as the baseline.
2. Confirm the exact board, Linux version, camera connection, V4L2 formats, available RAM and actual SD mount.
3. Build and run the baseline camera and storage benchmarks before modifying the recorder.
4. Run the recorder and collect concrete statistics from all validation tests.
5. Fix hardware-specific negotiation/layout issues and any reliability issues exposed by those tests.
6. Preserve the native recording contract, timestamps and drop counters unless a change is explicitly agreed.
7. Return source, build command, reproducible test steps, measured performance and unresolved risks. Do not claim hardware validation without a real target test.

## 8. Technical references

- [Linux V4L2 buffer API](https://www.kernel.org/doc/html/latest/userspace-api/media/v4l/buffer.html)
- [v4l2-ctl manual](https://manpages.debian.org/experimental/v4l-utils/v4l2-ctl.1.en.html)
- [Example camera capture on Radxa boards](https://wiki.veye.cc/index.php/VEYE_CS_Camera_on_Radxa_Boards)
- [SD Association speed classes](https://www.sdcard.org/consumers/about-sd-memory-card-choices/speed-class-standards-for-video-recording/)

## Appendix A — Complete C++ source

The following is the exact previously compiled baseline, included for portability.

```cpp
// Linux V4L2 raw video recorder, C++17. No OpenCV or codec dependencies.
// Usage: raw_recorder DEVICE NEW_DIRECTORY [WIDTH HEIGHT FPS SLOTS SEGMENT_FRAMES FOURCC]
// Default: 1280 720 30 96 1800 NV12. Use NM12 for V4L2 NV12M.
// The RAW files preserve the native plane payload, including any stride padding.
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>
#include <signal.h>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <algorithm>
#include <cerrno>
#include <iomanip>
namespace fs = std::filesystem;

volatile sig_atomic_t stop_requested = 0;
void on_signal(int) { stop_requested = 1; }
[[noreturn]] void fail(const std::string& what) {
    const int e = errno;
    throw std::runtime_error(what + ": " + std::strerror(e));
}
int xioctl(int fd, unsigned long request, void* arg) {
    int r;
    do { r = ioctl(fd, request, arg); } while (r < 0 && errno == EINTR);
    return r;
}
void checked_ioctl(int fd, unsigned long request, void* arg, const char* name) {
    if (xioctl(fd, request, arg) < 0) fail(name);
}
struct File {
    int fd = -1;
    File() = default;
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() { if (fd != -1) close(fd); }
    void open_new(const fs::path& p) {
        fd = open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (fd < 0) fail("open " + p.string());
    }
    void write_all(const void* src, size_t bytes) {
        const auto* p = static_cast<const uint8_t*>(src);
        while (bytes) {
            ssize_t n = write(fd, p, bytes);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) fail("write");
            if (n == 0) throw std::runtime_error("zero-length write");
            p += n; bytes -= static_cast<size_t>(n);
        }
    }
    void write_text(const std::string& s) { write_all(s.data(), s.size()); }
    void finish() {
        if (fd == -1) return;
        int r;
        do { r = fdatasync(fd); } while (r < 0 && errno == EINTR);
        if (r < 0) fail("fdatasync");
        const int old = fd; fd = -1;
        if (close(old) < 0) fail("close file");
    }
};
struct Mapping { void* ptr = MAP_FAILED; size_t len = 0; };
struct Frame {
    std::vector<uint8_t> data;
    std::array<size_t, VIDEO_MAX_PLANES> sizes{};
    size_t bytes = 0;
    uint32_t sequence = 0, flags = 0;
    int64_t timestamp_us = 0;
};
struct Camera {
    int fd = -1;
    bool multi = false, streaming = false;
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    unsigned width = 0, height = 0, planes = 0, fourcc = 0;
    std::array<size_t, VIDEO_MAX_PLANES> strides{}, capacity{};
    std::vector<std::array<Mapping, VIDEO_MAX_PLANES>> maps;
    ~Camera() {
        if (streaming) xioctl(fd, VIDIOC_STREAMOFF, &type);
        for (auto& buf : maps)
            for (auto& m : buf)
                if (m.ptr != MAP_FAILED) munmap(m.ptr, m.len);
        if (fd >= 0) close(fd);
    }
    void init(const std::string& device, unsigned w, unsigned h, unsigned fps,
              unsigned fmt_code) {
        fd = open(device.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0) fail("open camera");
        v4l2_capability cap{};
        checked_ioctl(fd, VIDIOC_QUERYCAP, &cap, "VIDIOC_QUERYCAP");
        uint32_t caps = cap.capabilities & V4L2_CAP_DEVICE_CAPS
                          ? cap.device_caps : cap.capabilities;
        if (!(caps & V4L2_CAP_STREAMING))
            throw std::runtime_error("device does not support streaming");
        // Prefer the multi-planar API when present (common on ISP nodes).
        multi = (caps & V4L2_CAP_VIDEO_CAPTURE_MPLANE) != 0;
        if (multi) type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        else if (!(caps & V4L2_CAP_VIDEO_CAPTURE))
            throw std::runtime_error("not a V4L2 capture device");

        v4l2_format fmt{}; fmt.type = type;
        if (multi) {
            auto& p = fmt.fmt.pix_mp;
            p.width = w; p.height = h; p.pixelformat = fmt_code; p.field = V4L2_FIELD_NONE;
        } else {
            auto& p = fmt.fmt.pix;
            p.width = w; p.height = h; p.pixelformat = fmt_code; p.field = V4L2_FIELD_NONE;
        }
        checked_ioctl(fd, VIDIOC_S_FMT, &fmt, "VIDIOC_S_FMT");
        if (multi) {
            const auto& p = fmt.fmt.pix_mp;
            width = p.width; height = p.height; fourcc = p.pixelformat; planes = p.num_planes;
            if (!planes || planes > VIDEO_MAX_PLANES) throw std::runtime_error("invalid plane count");
            for (unsigned i = 0; i < planes; ++i) {
                strides[i] = p.plane_fmt[i].bytesperline;
                capacity[i] = p.plane_fmt[i].sizeimage;
            }
        } else {
            const auto& p = fmt.fmt.pix;
            width = p.width; height = p.height; fourcc = p.pixelformat; planes = 1;
            strides[0] = p.bytesperline; capacity[0] = p.sizeimage;
        }
        if (width != w || height != h || fourcc != fmt_code)
            throw std::runtime_error("driver changed requested resolution/FourCC; inspect v4l2-ctl --list-formats-ext");

        v4l2_streamparm sp{}; sp.type = type;
        sp.parm.capture.timeperframe.numerator = 1;
        sp.parm.capture.timeperframe.denominator = fps;
        if (xioctl(fd, VIDIOC_S_PARM, &sp) < 0)
            std::cerr << "Warning: frame rate could not be set via this node; configure sensor and check measured FPS.\n";
        if (xioctl(fd, VIDIOC_G_PARM, &sp) == 0) {
            auto t = sp.parm.capture.timeperframe;
            if (t.numerator && t.denominator)
                std::cerr << "Driver reports " << double(t.denominator)/t.numerator << " FPS\n";
        }
        v4l2_requestbuffers req{};
        req.type = type; req.memory = V4L2_MEMORY_MMAP; req.count = 8;
        checked_ioctl(fd, VIDIOC_REQBUFS, &req, "VIDIOC_REQBUFS");
        if (req.count < 2) throw std::runtime_error("too few V4L2 buffers");
        maps.resize(req.count);
        for (unsigned i = 0; i < req.count; ++i) {
            v4l2_buffer b{}; std::array<v4l2_plane, VIDEO_MAX_PLANES> p{};
            setup(b, p); b.index = i;
            checked_ioctl(fd, VIDIOC_QUERYBUF, &b, "VIDIOC_QUERYBUF");
            if (multi && b.length != planes) throw std::runtime_error("unexpected plane count");
            for (unsigned j = 0; j < planes; ++j) {
                auto& m = maps[i][j];
                m.len = multi ? p[j].length : b.length;
                const auto offset = multi ? p[j].m.mem_offset : b.m.offset;
                m.ptr = mmap(nullptr, m.len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, offset);
                if (m.ptr == MAP_FAILED) fail("mmap");
                capacity[j] = std::max(capacity[j], m.len);
            }
        }
        for (unsigned i = 0; i < req.count; ++i) requeue(i);
    }
    void setup(v4l2_buffer& b, std::array<v4l2_plane, VIDEO_MAX_PLANES>& p) const {
        b.type = type; b.memory = V4L2_MEMORY_MMAP;
        if (multi) { b.length = planes; b.m.planes = p.data(); }
    }
    void requeue(unsigned i) {
        v4l2_buffer b{}; std::array<v4l2_plane, VIDEO_MAX_PLANES> p{};
        setup(b,p); b.index = i;
        if (multi)
            for (unsigned j = 0; j < planes; ++j)
                p[j].length = maps[i][j].len;
        checked_ioctl(fd, VIDIOC_QBUF, &b, "VIDIOC_QBUF");
    }
    void start() {
        checked_ioctl(fd, VIDIOC_STREAMON, &type, "VIDIOC_STREAMON");
        streaming = true;
    }
    size_t frame_capacity() const {
        size_t n = 0;
        for (unsigned i = 0; i < planes; ++i) n += capacity[i];
        return n;
    }
    void copy_frame(Frame& f, const v4l2_buffer& b,
                    const std::array<v4l2_plane, VIDEO_MAX_PLANES>& p) {
        f.bytes = 0; f.sequence = b.sequence; f.flags = b.flags;
        f.timestamp_us = int64_t(b.timestamp.tv_sec)*1000000 + b.timestamp.tv_usec;
        if (b.index >= maps.size() || (multi && b.length != planes))
            throw std::runtime_error("invalid camera buffer");
        for (unsigned j = 0; j < planes; ++j) {
            const auto& m = maps[b.index][j];
            const size_t used = multi ? p[j].bytesused : b.bytesused;
            const size_t offset = multi ? p[j].data_offset : 0;
            if (offset >= used || used > m.len || used-offset > f.data.size()-f.bytes)
                throw std::runtime_error("invalid V4L2 payload size");
            const size_t n = used-offset;
            std::memcpy(f.data.data()+f.bytes, static_cast<const uint8_t*>(m.ptr)+offset, n);
            f.sizes[j] = n; f.bytes += n;
        }
    }
};
unsigned positive(const char* s) {
    std::string str(s); size_t pos = 0;
    auto n = std::stoul(str, &pos);
    if (pos != str.size() || n == 0 || n > 1000000 || str[0] == '-')
        throw std::runtime_error("invalid numeric argument: " + str);
    return static_cast<unsigned>(n);
}
std::string segment_name(size_t n) {
    std::ostringstream s;
    s << "segment_" << std::setw(5) << std::setfill('0') << n;
    return s.str();
}
int main(int argc, char** argv) try {
    if (argc < 3 || argc > 9 || std::string(argv[1]) == "--help") {
        std::cerr << "Usage: " << argv[0] << " DEVICE NEW_DIRECTORY [WIDTH HEIGHT FPS SLOTS SEGMENT_FRAMES FOURCC]\n"
                  << "Defaults: 1280 720 30 96 1800 NV12 (NV12M FourCC = NM12)\n";
        return argc >= 2 && std::string(argv[1]) == "--help" ? 0 : 2;
    }
    unsigned w = argc > 3 ? positive(argv[3]) : 1280;
    unsigned h = argc > 4 ? positive(argv[4]) : 720;
    unsigned fps = argc > 5 ? positive(argv[5]) : 30;
    unsigned slots = argc > 6 ? positive(argv[6]) : 96;
    unsigned segment_frames = argc > 7 ? positive(argv[7]) : 1800;
    std::string fourcc = argc > 8 ? argv[8] : "NV12";
    if (fourcc.size() != 4 || slots < 2 || slots > 4096)
        throw std::runtime_error("FourCC must have four characters; slots must be 2..4096");
    unsigned code = v4l2_fourcc(fourcc[0],fourcc[1],fourcc[2],fourcc[3]);
    fs::path dir = argv[2];
    Camera cam;
    cam.init(argv[1],w,h,fps,code);
    if (cam.frame_capacity() == 0) throw std::runtime_error("zero frame capacity");

    // Fixed-size, preallocated SPSC ring. 'used' includes the frame currently
    // being written, so the producer cannot overwrite an in-flight frame.
    std::vector<Frame> ring(slots);
    for (auto& f : ring) f.data.resize(cam.frame_capacity());
    std::cerr << "RAM ring: " << double(cam.frame_capacity())*slots/1000000 << " MB\n";
    size_t head = 0, tail = 0, used = 0, high_water = 0;
    std::mutex mutex;
    std::condition_variable ready;
    bool done = false;
    std::atomic<bool> writer_failed{false};
    uint64_t dequeued = 0, missing = 0, overrun = 0, bad = 0, written = 0;
    uint32_t previous = 0; bool have_previous = false;

    if (!fs::create_directory(dir))
        throw std::runtime_error("output directory already exists; choose a new directory");
    {
        File info; info.open_new(dir/"format.txt");
        std::ostringstream s;
        s << "width=" << cam.width << "\nheight=" << cam.height
          << "\nfourcc=" << fourcc << "\nrequested_fps=" << fps
          << "\nplanes=" << cam.planes << "\n";
        for (unsigned j = 0; j < cam.planes; ++j)
            s << "plane" << j << "_stride=" << cam.strides[j] << "\n";
        s << "layout=native payloads, planes concatenated, no repacking\n"
          << "timestamps=V4L2 driver microseconds; see flags for clock/source\n";
        info.write_text(s.str()); info.finish();
    }
    struct sigaction sa{}; sa.sa_handler = on_signal; sigemptyset(&sa.sa_mask);
    sigaction(SIGINT,&sa,nullptr); sigaction(SIGTERM,&sa,nullptr);
    cam.start();
    const auto start = std::chrono::steady_clock::now();
    std::thread writer([&] {
        try {
            size_t seg = 0, count = 0;
            uint64_t offset = 0;
            File raw, csv;
            for (;;) {
                Frame* f;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    ready.wait(lock,[&]{ return used != 0 || done; });
                    if (!used) break;
                    f = &ring[tail];
                }
                if (!count) {
                    auto name = segment_name(seg);
                    raw.open_new(dir/(name+".raw"));
                    csv.open_new(dir/(name+".csv"));
                    std::string header = "sequence,timestamp_us,flags,offset,bytes";
                    for (unsigned j = 0; j < cam.planes; ++j)
                        header += ",plane"+std::to_string(j)+"_bytes";
                    csv.write_text(header+"\n");
                }
                raw.write_all(f->data.data(),f->bytes);
                std::ostringstream line;
                line << f->sequence << ',' << f->timestamp_us << ',' << f->flags
                     << ',' << offset << ',' << f->bytes;
                for (unsigned j = 0; j < cam.planes; ++j) line << ',' << f->sizes[j];
                line << '\n'; csv.write_text(line.str());
                offset += f->bytes; ++written; ++count;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    tail = (tail+1)%slots; --used;
                }
                if (count == segment_frames) {
                    raw.finish(); csv.finish();
                    ++seg; count = 0; offset = 0;
                }
            }
            raw.finish(); csv.finish();
        } catch (const std::exception& e) {
            std::cerr << "Writer failed: " << e.what() << '\n';
            writer_failed = true;
        }
    });
    bool capture_failed = false;
    try {
        auto last_report = start;
        while (!stop_requested && !writer_failed) {
            pollfd pfd{cam.fd,POLLIN,0};
            int r = poll(&pfd,1,500);
            if (r < 0 && errno == EINTR) continue;
            if (r < 0) fail("poll");
            if (!r) continue;
            if (!(pfd.revents & POLLIN)) {
                if (pfd.revents & (POLLERR|POLLHUP|POLLNVAL))
                    throw std::runtime_error("camera poll error");
                continue;
            }
            v4l2_buffer b{}; std::array<v4l2_plane,VIDEO_MAX_PLANES> p{};
            cam.setup(b,p);
            if (xioctl(cam.fd,VIDIOC_DQBUF,&b) < 0) {
                if (errno == EAGAIN) continue;
                fail("VIDIOC_DQBUF");
            }
            ++dequeued;
            if (have_previous) {
                uint32_t delta = b.sequence - previous;
                if (delta > 1 && delta < 0x80000000u) missing += delta-1;
            }
            previous = b.sequence; have_previous = true;
            if (b.flags & V4L2_BUF_FLAG_ERROR) {
                ++bad; cam.requeue(b.index); continue;
            }
            bool room;
            {
                std::lock_guard<std::mutex> lock(mutex);
                room = used < slots;
            }
            if (!room) {
                ++overrun; cam.requeue(b.index);
            } else {
                // Only producer touches head. It is invisible to consumer until published.
                cam.copy_frame(ring[head],b,p);
                cam.requeue(b.index);
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    head = (head+1)%slots; ++used;
                    high_water = std::max(high_water,used);
                }
                ready.notify_one();
            }
            auto now = std::chrono::steady_clock::now();
            if (now-last_report >= std::chrono::seconds(2)) {
                size_t pending;
                { std::lock_guard<std::mutex> lock(mutex); pending = used; }
                double elapsed = std::chrono::duration<double>(now-start).count();
                std::cerr << "Capture=" << dequeued/elapsed << " FPS, queue=" << pending
                          << '/' << slots << ", driver gaps=" << missing
                          << ", queue drops=" << overrun << ", bad=" << bad << '\n';
                last_report = now;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Capture failed: " << e.what() << '\n'; capture_failed = true;
    }
    const auto capture_end = std::chrono::steady_clock::now();
    if (xioctl(cam.fd,VIDIOC_STREAMOFF,&cam.type) < 0) {
        std::cerr << "STREAMOFF failed\n"; capture_failed = true;
    } else cam.streaming = false;
    { std::lock_guard<std::mutex> lock(mutex); done = true; }
    ready.notify_one(); writer.join();
    double seconds = std::chrono::duration<double>(capture_end-start).count();
    std::cout << "Dequeued=" << dequeued << ", written=" << written
              << ", driver sequence gaps=" << missing << ", queue drops=" << overrun
              << ", bad frames=" << bad << ", peak queue=" << high_water << '/' << slots
              << ", mean capture FPS=" << dequeued/std::max(seconds,1e-9) << '\n';
    // Nonzero exit also flags observed dropped frames.
    return capture_failed || writer_failed || missing || overrun || bad ? 1 : 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n'; return 1;
}

```
