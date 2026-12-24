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
