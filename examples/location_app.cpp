// location_app: browse a photo folder, read GPS EXIF, clean the dataset, then
// train a small image-statistics -> location-grid classifier and watch it live.
//
// The UI is a single HTML page served on localhost; train runs in a background
// thread and the page polls /api/status.
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <vktrain/layers.h>
#include <vktrain/vktrain.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace vt;
namespace fs = std::filesystem;

namespace {

constexpr int kFeatures = 22;

struct Config {
    std::string path = "sample_data";
    int gridN = 3;
    int minPerCell = 2;
    double valSplit = 0.2;
    double dedupe = 0.0005;  // degrees, 0 disables
    bool autoBounds = true;
    double latMin = -90, latMax = 90, lonMin = -180, lonMax = 180;

    std::string hidden = "32,32";
    std::string activation = "relu";
    int epochs = 40;
    int batch = 32;
    float lr = 3e-3f;
    bool fp16 = false;
    int seed = 7;
};

struct RawPhoto {
    std::string path;
    double lat = 0, lon = 0;
    std::vector<float> feat;
};

struct Point {
    float lat = 0, lon = 0;
    int cls = 0;
    int split = 0;  // 0 train, 1 val
};

struct Dataset {
    std::vector<std::vector<float>> x;
    std::vector<int> y;
    std::vector<int> split;
    std::vector<Point> points;
    std::vector<float> mean, stdv;
    int features = 0;
    int classes = 0;
    int trainCount = 0;
    int valCount = 0;
};

struct EpochPoint {
    int epoch = 0;
    float train = 0, val = 0, acc = 0;
};

struct Status {
    bool running = false;
    int epoch = 0, epochs = 0;
    float trainLoss = 0, valLoss = 0, valAcc = 0;
    float progress = 0;
    double msStep = 0, imgPerSec = 0, peakMB = 0;
    std::string backend = "-";
    std::string device = "-";
    int images = 0, withGps = 0, dropped = 0, classes = 0, trainN = 0, valN = 0;
    std::vector<std::string> log;
    std::vector<EpochPoint> history;
};

std::mutex g_mu;
Config g_cfg;
std::vector<RawPhoto> g_raw;
Dataset g_ds;
Status g_status;
std::atomic<bool> g_stop{false};
std::atomic<bool> g_running{false};
std::string g_uiPath = "examples/location_app.html";

// ---------------------------------------------------------------------------
// JSON helpers
// ---------------------------------------------------------------------------
std::string jsonEscape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    o += buf;
                } else {
                    o += static_cast<char>(c);
                }
        }
    }
    return o;
}

void logLine(const std::string& s) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_status.log.push_back(s);
    if (g_status.log.size() > 200) g_status.log.erase(g_status.log.begin());
}

// ---------------------------------------------------------------------------
// EXIF GPS (JPEG APP1 / TIFF), minimal parser
// ---------------------------------------------------------------------------
uint16_t rd16(const uint8_t* p, bool le) {
    return le ? static_cast<uint16_t>(p[0] | (p[1] << 8))
              : static_cast<uint16_t>((p[0] << 8) | p[1]);
}
uint32_t rd32(const uint8_t* p, bool le) {
    if (le) {
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    }
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

bool parseGpsTiff(const uint8_t* t, size_t n, double& lat, double& lon) {
    if (n < 8) return false;
    bool le = false;
    if (t[0] == 'I' && t[1] == 'I') le = true;
    else if (t[0] == 'M' && t[1] == 'M') le = false;
    else return false;
    if (rd16(t + 2, le) != 42) return false;
    const uint32_t ifd0 = rd32(t + 4, le);
    if (static_cast<size_t>(ifd0) + 2 > n) return false;
    const uint16_t cnt = rd16(t + ifd0, le);
    if (static_cast<size_t>(ifd0) + 2 + static_cast<size_t>(cnt) * 12 > n) return false;

    uint32_t gpsOff = 0;
    for (uint16_t i = 0; i < cnt; ++i) {
        const uint8_t* e = t + ifd0 + 2 + i * 12;
        if (rd16(e, le) == 0x8825) {
            gpsOff = rd32(e + 8, le);
            break;
        }
    }
    if (gpsOff == 0 || static_cast<size_t>(gpsOff) + 2 > n) return false;
    const uint16_t gcnt = rd16(t + gpsOff, le);
    if (static_cast<size_t>(gpsOff) + 2 + static_cast<size_t>(gcnt) * 12 > n) return false;

    char latRef = 'N', lonRef = 'E';
    bool hasLat = false, hasLon = false;
    double latv = 0, lonv = 0;

    auto readRationals = [&](uint32_t off, double& out) -> bool {
        if (static_cast<size_t>(off) + 24 > n) return false;
        const uint8_t* p = t + off;
        double v = 0;
        for (int k = 0; k < 3; ++k) {
            const uint32_t num = rd32(p + k * 8, le);
            const uint32_t den = rd32(p + k * 8 + 4, le);
            if (den == 0) return false;
            v += (static_cast<double>(num) / den) / std::pow(60.0, k);
        }
        out = v;
        return true;
    };

    for (uint16_t i = 0; i < gcnt; ++i) {
        const uint8_t* e = t + gpsOff + 2 + i * 12;
        const uint16_t tag = rd16(e, le);
        const uint16_t type = rd16(e + 2, le);
        const uint32_t count = rd32(e + 4, le);
        if (tag == 1 && type == 2) {
            latRef = static_cast<char>(e[8]);
        } else if (tag == 3 && type == 2) {
            lonRef = static_cast<char>(e[8]);
        } else if (tag == 2 && type == 5 && count == 3) {
            hasLat = readRationals(rd32(e + 8, le), latv);
        } else if (tag == 4 && type == 5 && count == 3) {
            hasLon = readRationals(rd32(e + 8, le), lonv);
        }
    }
    if (!hasLat || !hasLon) return false;
    if (latRef == 'S') latv = -latv;
    if (lonRef == 'W') lonv = -lonv;
    if (std::fabs(latv) > 90.0 || std::fabs(lonv) > 180.0) return false;
    lat = latv;
    lon = lonv;
    return true;
}

bool parseJpegGps(const std::vector<uint8_t>& b, double& lat, double& lon) {
    if (b.size() < 4 || b[0] != 0xFF || b[1] != 0xD8) return false;
    size_t i = 2;
    while (i + 4 <= b.size()) {
        if (b[i] != 0xFF) {
            ++i;
            continue;
        }
        const uint8_t marker = b[i + 1];
        if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) {
            i += 2;
            continue;
        }
        if (marker == 0xDA || marker == 0xD9) break;
        const uint16_t len = static_cast<uint16_t>((b[i + 2] << 8) | b[i + 3]);
        if (len < 2 || i + 2 + len > b.size()) break;
        const uint8_t* seg = b.data() + i + 4;
        const size_t segLen = len - 2;
        if (marker == 0xE1 && segLen >= 6 && std::memcmp(seg, "Exif\0\0", 6) == 0) {
            return parseGpsTiff(seg + 6, segLen - 6, lat, lon);
        }
        i += 2 + len;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Image features: 3 mean + 3 std + 12 histogram + 2 luminance + aspect + size
// ---------------------------------------------------------------------------
bool extractFeatures(const std::vector<uint8_t>& bytes, std::vector<float>& out) {
    if (bytes.size() > static_cast<size_t>(1) << 30) return false;
    int w = 0, h = 0, comp = 0;
    unsigned char* px = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h,
                                              &comp, 3);
    if (!px || w < 2 || h < 2) {
        if (px) stbi_image_free(px);
        return false;
    }
    double sum[3] = {0, 0, 0}, sq[3] = {0, 0, 0};
    double lumSum = 0, lumSq = 0;
    int hist[3][4] = {{0}};
    long count = 0;
    const int step = std::max(1, std::min(w, h) / 64);
    for (int y = 0; y < h; y += step) {
        for (int x = 0; x < w; x += step) {
            const unsigned char* p = px + (static_cast<size_t>(y) * w + x) * 3;
            for (int c = 0; c < 3; ++c) {
                sum[c] += p[c];
                sq[c] += static_cast<double>(p[c]) * p[c];
                hist[c][p[c] >> 6]++;
            }
            const double lum = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
            lumSum += lum;
            lumSq += lum * lum;
            ++count;
        }
    }
    stbi_image_free(px);
    out.assign(kFeatures, 0.f);
    int k = 0;
    for (int c = 0; c < 3; ++c) out[k++] = static_cast<float>(sum[c] / count / 255.0);
    for (int c = 0; c < 3; ++c) {
        const double m = sum[c] / count, v = std::max(0.0, sq[c] / count - m * m);
        out[k++] = static_cast<float>(std::sqrt(v) / 255.0);
    }
    for (int c = 0; c < 3; ++c)
        for (int b = 0; b < 4; ++b) out[k++] = static_cast<float>(hist[c][b] / count);
    const double lm = lumSum / count, lv = std::max(0.0, lumSq / count - lm * lm);
    out[k++] = static_cast<float>(lm / 255.0);
    out[k++] = static_cast<float>(std::sqrt(lv) / 255.0);
    out[k++] = std::log(static_cast<float>(w) / static_cast<float>(h));
    out[k++] = std::log(static_cast<float>(bytes.size()) + 1.f) / 20.f;
    return true;
}

bool readFile(const fs::path& p, std::vector<uint8_t>& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    if (n <= 0 || n > (static_cast<std::streamoff>(1) << 30)) return false;
    f.seekg(0);
    out.resize(static_cast<size_t>(n));
    f.read(reinterpret_cast<char*>(out.data()), n);
    return f.good() || f.eof();
}

std::map<std::string, std::pair<double, double>> loadManifest(const fs::path& dir) {
    std::map<std::string, std::pair<double, double>> m;
    std::ifstream f(dir / "manifest.csv");
    if (!f) return m;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> parts;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, ',')) parts.push_back(cell);
        if (parts.size() < 3) continue;
        if (parts[0] == "file" || parts[0] == "filename") continue;
        try {
            m[parts[0]] = {std::stod(parts[1]), std::stod(parts[2])};
        } catch (...) {
        }
    }
    return m;
}

// ---------------------------------------------------------------------------
// Dataset scan + cleaning
// ---------------------------------------------------------------------------
struct ScanSummary {
    int images = 0, withGps = 0, decoded = 0;
};

ScanSummary scanFolder(const std::string& folder) {
    ScanSummary s;
    g_raw.clear();
    std::error_code ec;
    if (!fs::exists(folder, ec) || !fs::is_directory(folder, ec)) return s;

    const auto manifest = loadManifest(folder);
    fs::recursive_directory_iterator it(folder, fs::directory_options::skip_permission_denied, ec);
    if (ec) return s;
    for (const auto& entry : it) {
        if (!entry.is_regular_file(ec)) continue;
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ext != ".jpg" && ext != ".jpeg" && ext != ".png") continue;
        ++s.images;

        std::vector<uint8_t> bytes;
        if (!readFile(entry.path(), bytes)) continue;
        double lat = 0, lon = 0;
        bool hasGps = parseJpegGps(bytes, lat, lon);
        if (!hasGps) {
            auto itm = manifest.find(entry.path().filename().string());
            if (itm != manifest.end()) {
                lat = itm->second.first;
                lon = itm->second.second;
                hasGps = true;
            }
        }
        if (!hasGps) continue;
        ++s.withGps;

        std::vector<float> feat;
        if (!extractFeatures(bytes, feat)) continue;
        ++s.decoded;
        RawPhoto p;
        p.path = entry.path().string();
        p.lat = lat;
        p.lon = lon;
        p.feat = std::move(feat);
        g_raw.push_back(std::move(p));
    }
    return s;
}

std::string rebuildDataset() {
    Dataset ds;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_raw.empty()) return "scan found no photos with GPS + decodable image";

    double latMin = g_cfg.latMin, latMax = g_cfg.latMax;
    double lonMin = g_cfg.lonMin, lonMax = g_cfg.lonMax;
    if (g_cfg.autoBounds) {
        latMin = lonMin = 1e9;
        latMax = lonMax = -1e9;
        for (const auto& p : g_raw) {
            latMin = std::min(latMin, p.lat);
            latMax = std::max(latMax, p.lat);
            lonMin = std::min(lonMin, p.lon);
            lonMax = std::max(lonMax, p.lon);
        }
    }
    if (latMax - latMin < 1e-6) {
        latMin -= 5e-5;
        latMax += 5e-5;
    }
    if (lonMax - lonMin < 1e-6) {
        lonMin -= 5e-5;
        lonMax += 5e-5;
    }

    struct Kept {
        size_t idx;
        double lat, lon;
    };
    std::vector<Kept> kept;
    std::set<std::pair<long long, long long>> seen;
    int dropped = 0;
    for (size_t i = 0; i < g_raw.size(); ++i) {
        const auto& p = g_raw[i];
        if (p.lat < latMin || p.lat > latMax || p.lon < lonMin || p.lon > lonMax) {
            ++dropped;
            continue;
        }
        if (g_cfg.dedupe > 0) {
            const auto key = std::make_pair(
                static_cast<long long>(std::llround(p.lat / g_cfg.dedupe)),
                static_cast<long long>(std::llround(p.lon / g_cfg.dedupe)));
            if (!seen.insert(key).second) {
                ++dropped;
                continue;
            }
        }
        kept.push_back({i, p.lat, p.lon});
    }
    if (kept.size() < 8) return "not enough photos after cleaning (" + std::to_string(kept.size()) + ")";

    const int N = std::max(2, std::min(8, g_cfg.gridN));
    const double spanLat = std::max(1e-9, latMax - latMin);
    const double spanLon = std::max(1e-9, lonMax - lonMin);
    std::vector<int> cell(kept.size(), 0);
    std::vector<int> counts(static_cast<size_t>(N) * N, 0);
    for (size_t i = 0; i < kept.size(); ++i) {
        int ci = static_cast<int>((kept[i].lat - latMin) / spanLat * N);
        int cj = static_cast<int>((kept[i].lon - lonMin) / spanLon * N);
        ci = std::max(0, std::min(N - 1, ci));
        cj = std::max(0, std::min(N - 1, cj));
        cell[i] = ci * N + cj;
        counts[static_cast<size_t>(cell[i])]++;
    }
    std::map<int, int> labelOf;
    for (int c = 0; c < N * N; ++c) {
        if (counts[static_cast<size_t>(c)] >= std::max(1, g_cfg.minPerCell)) {
            labelOf[c] = static_cast<int>(labelOf.size());
        }
    }
    if (labelOf.size() < 2) return "need at least two populated grid cells (lower minPerCell or increase gridN)";

    std::vector<size_t> keep;
    for (size_t i = 0; i < kept.size(); ++i) {
        if (labelOf.count(cell[i])) keep.push_back(i);
    }
    if (keep.size() < 8) return "not enough samples in populated cells";

    std::mt19937 rng(static_cast<uint32_t>(g_cfg.seed));
    std::shuffle(keep.begin(), keep.end(), rng);

    const int classes = static_cast<int>(labelOf.size());
    const int n = static_cast<int>(keep.size());
    int valN = static_cast<int>(std::llround(n * std::max(0.0, std::min(0.5, g_cfg.valSplit))));
    if (g_cfg.valSplit > 0) valN = std::max(1, valN);
    valN = std::min(valN, n - 4);
    const int trainN = n - valN;

    ds.features = kFeatures;
    ds.classes = classes;
    ds.x.resize(static_cast<size_t>(n), std::vector<float>(kFeatures, 0.f));
    ds.y.resize(static_cast<size_t>(n));
    ds.split.resize(static_cast<size_t>(n));
    ds.points.resize(static_cast<size_t>(n));

    for (int i = 0; i < n; ++i) {
        const auto& k = kept[keep[static_cast<size_t>(i)]];
        const auto& p = g_raw[k.idx];
        ds.x[static_cast<size_t>(i)] = p.feat;
        ds.y[static_cast<size_t>(i)] = labelOf[cell[keep[static_cast<size_t>(i)]]];
        ds.split[static_cast<size_t>(i)] = (i < valN) ? 1 : 0;
        ds.points[static_cast<size_t>(i)] = {static_cast<float>(p.lat), static_cast<float>(p.lon),
                                             ds.y[static_cast<size_t>(i)],
                                             ds.split[static_cast<size_t>(i)]};
    }

    ds.mean.assign(kFeatures, 0.f);
    ds.stdv.assign(kFeatures, 1.f);
    for (int f = 0; f < kFeatures; ++f) {
        double s = 0, ss = 0;
        for (int i = 0; i < trainN; ++i) {
            s += ds.x[static_cast<size_t>(i)][static_cast<size_t>(f)];
            ss += ds.x[static_cast<size_t>(i)][static_cast<size_t>(f)] *
                  ds.x[static_cast<size_t>(i)][static_cast<size_t>(f)];
        }
        const double m = s / std::max(1, trainN);
        const double v = std::max(1e-8, ss / std::max(1, trainN) - m * m);
        ds.mean[static_cast<size_t>(f)] = static_cast<float>(m);
        ds.stdv[static_cast<size_t>(f)] = static_cast<float>(std::sqrt(v));
    }
    for (auto& row : ds.x)
        for (int f = 0; f < kFeatures; ++f)
            row[static_cast<size_t>(f)] =
                (row[static_cast<size_t>(f)] - ds.mean[static_cast<size_t>(f)]) /
                ds.stdv[static_cast<size_t>(f)];

    ds.trainCount = trainN;
    ds.valCount = valN;
    g_ds = std::move(ds);
    g_status.dropped = dropped;
    g_status.classes = g_ds.classes;
    g_status.trainN = g_ds.trainCount;
    g_status.valN = g_ds.valCount;
    return {};
}

std::string datasetSummaryJson() {
    std::lock_guard<std::mutex> lk(g_mu);
    std::ostringstream o;
    o << "{\"images\":" << g_status.images << ",\"withGps\":" << g_status.withGps
      << ",\"dropped\":" << g_status.dropped << ",\"classes\":" << g_ds.classes
      << ",\"train\":" << g_ds.trainCount << ",\"val\":" << g_ds.valCount
      << ",\"latMin\":" << (g_ds.points.empty() ? 0 : [&] { double m = 1e9; for (auto& p : g_ds.points) m = std::min(m, (double)p.lat); return m; }())
      << ",\"latMax\":" << (g_ds.points.empty() ? 1 : [&] { double m = -1e9; for (auto& p : g_ds.points) m = std::max(m, (double)p.lat); return m; }())
      << ",\"lonMin\":" << (g_ds.points.empty() ? 0 : [&] { double m = 1e9; for (auto& p : g_ds.points) m = std::min(m, (double)p.lon); return m; }())
      << ",\"lonMax\":" << (g_ds.points.empty() ? 1 : [&] { double m = -1e9; for (auto& p : g_ds.points) m = std::max(m, (double)p.lon); return m; }())
      << "}";
    return o.str();
}

std::string pointsJson() {
    std::lock_guard<std::mutex> lk(g_mu);
    std::ostringstream o;
    o << "[";
    for (size_t i = 0; i < g_ds.points.size(); ++i) {
        const auto& p = g_ds.points[i];
        if (i) o << ",";
        o << "[" << p.lat << "," << p.lon << "," << p.cls << "," << p.split << "]";
    }
    o << "]";
    return o.str();
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------
std::vector<int> parseHidden(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',') && out.size() < 4) {
        try {
            int v = std::stoi(tok);
            if (v >= 4 && v <= 256) out.push_back(v);
        } catch (...) {
        }
    }
    return out;
}

void trainThread(Config cfg, Dataset ds) {
    Status st;
    st.epochs = cfg.epochs;
    st.classes = ds.classes;
    st.trainN = ds.trainCount;
    st.valN = ds.valCount;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        const int images = g_status.images, withGps = g_status.withGps, dropped = g_status.dropped;
        g_status = st;
        g_status.images = images;
        g_status.withGps = withGps;
        g_status.dropped = dropped;
        g_status.running = true;
    }
    auto setLog = [](const std::string& s) {
        std::lock_guard<std::mutex> lk(g_mu);
        g_status.log.push_back(s);
        if (g_status.log.size() > 200) g_status.log.erase(g_status.log.begin());
    };

    try {
        std::unique_ptr<Context> ctx;
        std::string backend = "CPU";
        try {
            VulkanOptions vo;
            vo.verbose = false;
            ctx = Context::createVulkan(vo);
            backend = "Vulkan";
        } catch (const std::exception& e) {
            setLog(std::string("Vulkan unavailable: ") + e.what());
            ctx = Context::createCPU();
        }
        const std::string device = ctx->info();
        {
            std::lock_guard<std::mutex> lk(g_mu);
            g_status.backend = backend;
            g_status.device = device;
        }
        setLog("backend " + backend + " | " + device);

        const DType dt = cfg.fp16 ? DType::F16 : DType::F32;
        const int F = ds.features;
        const int C = ds.classes;
        const int trN = ds.trainCount;
        const int vaN = ds.valCount;
        const int B = std::max(1, std::min(cfg.batch, trN));

        std::vector<Linear> body;
        std::vector<NodePtr> params;
        int prev = F;
        int seed = cfg.seed + 1;
        for (int h : parseHidden(cfg.hidden)) {
            body.push_back(Linear::create(*ctx, prev, h, dt, static_cast<uint32_t>(seed++)));
            for (const auto& p : body.back().params()) params.push_back(p);
            prev = h;
        }
        Linear head = Linear::create(*ctx, prev, C, dt, static_cast<uint32_t>(seed++));
        for (const auto& p : head.params()) params.push_back(p);

        AdamW opt;
        opt.cfg.lr = cfg.lr;
        opt.cfg.wd = 1e-4f;
        opt.init(*ctx, params);

        std::vector<int> order(static_cast<size_t>(trN));
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(static_cast<uint32_t>(cfg.seed));
        std::vector<float> xbuf;
        std::vector<int32_t> ybuf;
        Tensor xT, yT;

        auto forward = [&](Tensor& xb, Tensor& yb, NodePtr& logits32, NodePtr& loss) {
            NodePtr h = make_input(*ctx, xb);
            for (auto& l : body) {
                h = l.forward(*ctx, h);
                h = (cfg.activation == "gelu") ? gelu(*ctx, h) : relu(*ctx, h);
            }
            auto logits = head.forward(*ctx, h);
            logits32 = cfg.fp16 ? cast(*ctx, logits, DType::F32) : logits;
            loss = cross_entropy(*ctx, logits32, yb);
        };

        const auto trainStart = std::chrono::steady_clock::now();
        for (int epoch = 1; epoch <= cfg.epochs && !g_stop; ++epoch) {
            std::shuffle(order.begin(), order.end(), rng);
            float epochLoss = 0.f;
            int batches = 0;
            double msTotal = 0;
            for (int start = 0; start < trN && !g_stop; start += B) {
                const int n = std::min(B, trN - start);
                xbuf.resize(static_cast<size_t>(n) * F);
                ybuf.resize(static_cast<size_t>(n));
                for (int i = 0; i < n; ++i) {
                    const int src = order[static_cast<size_t>(start + i)];
                    std::memcpy(&xbuf[static_cast<size_t>(i) * F],
                                ds.x[static_cast<size_t>(src)].data(), sizeof(float) * F);
                    ybuf[static_cast<size_t>(i)] = ds.y[static_cast<size_t>(src)];
                }
                xT = ctx->alloc({n, F}, dt);
                yT = ctx->alloc({n}, DType::I32);
                if (dt == DType::F16) {
                    for (size_t i = 0; i < xbuf.size(); ++i) xT.f16()[i] = f32_to_f16(xbuf[i]);
                } else {
                    std::memcpy(xT.f32(), xbuf.data(), xbuf.size() * sizeof(float));
                }
                std::memcpy(yT.i32(), ybuf.data(), ybuf.size() * sizeof(int32_t));

                const auto t0 = std::chrono::steady_clock::now();
                zero_grads(params);
                NodePtr logits32, loss;
                forward(xT, yT, logits32, loss);
                backward(loss);
                opt.update(*ctx, params);
                ctx->end();
                const auto t1 = std::chrono::steady_clock::now();
                msTotal += std::chrono::duration<double, std::milli>(t1 - t0).count();
                epochLoss += loss->value.f32()[0];
                ++batches;

                std::lock_guard<std::mutex> lk(g_mu);
                g_status.msStep = msTotal / batches;
                g_status.imgPerSec =
                    g_status.msStep > 0 ? (1000.0 / g_status.msStep) * n : 0;
                g_status.progress =
                    (static_cast<float>(epoch - 1) + static_cast<float>(start + n) / trN) /
                    std::max(1, cfg.epochs);
            }
            if (g_stop) break;

            float valLoss = 0.f, valAcc = 0.f;
            if (vaN > 0) {
                xbuf.resize(static_cast<size_t>(vaN) * F);
                ybuf.resize(static_cast<size_t>(vaN));
                for (int i = 0; i < vaN; ++i) {
                    const int src = trN + i;
                    std::memcpy(&xbuf[static_cast<size_t>(i) * F],
                                ds.x[static_cast<size_t>(src)].data(), sizeof(float) * F);
                    ybuf[static_cast<size_t>(i)] = ds.y[static_cast<size_t>(src)];
                }
                xT = ctx->alloc({vaN, F}, dt);
                yT = ctx->alloc({vaN}, DType::I32);
                if (dt == DType::F16) {
                    for (size_t i = 0; i < xbuf.size(); ++i) xT.f16()[i] = f32_to_f16(xbuf[i]);
                } else {
                    std::memcpy(xT.f32(), xbuf.data(), xbuf.size() * sizeof(float));
                }
                std::memcpy(yT.i32(), ybuf.data(), ybuf.size() * sizeof(int32_t));
                NodePtr logits32, loss;
                forward(xT, yT, logits32, loss);
                ctx->end();
                valLoss = loss->value.f32()[0];
                const float* lg = logits32->value.f32();
                int correct = 0;
                for (int i = 0; i < vaN; ++i) {
                    int best = 0;
                    for (int c = 1; c < C; ++c) {
                        if (lg[static_cast<size_t>(i) * C + c] > lg[static_cast<size_t>(i) * C + best])
                            best = c;
                    }
                    if (best == ybuf[static_cast<size_t>(i)]) ++correct;
                }
                valAcc = static_cast<float>(correct) / vaN;
            }

            const float avgLoss = epochLoss / std::max(1, batches);
            {
                std::lock_guard<std::mutex> lk(g_mu);
                g_status.epoch = epoch;
                g_status.trainLoss = avgLoss;
                g_status.valLoss = valLoss;
                g_status.valAcc = valAcc;
                g_status.peakMB = ctx->peakBytes() / 1048576.0;
                g_status.history.push_back({epoch, avgLoss, valLoss, valAcc});
                char buf[256];
                std::snprintf(buf, sizeof(buf), "epoch %d/%d  train %.4f  val %.4f  acc %.1f%%",
                              epoch, cfg.epochs, avgLoss, valLoss, valAcc * 100.f);
                g_status.log.push_back(buf);
                if (g_status.log.size() > 200) g_status.log.erase(g_status.log.begin());
            }
        }
        setLog(g_stop ? "stopped by user" : "training done");
        std::lock_guard<std::mutex> lk(g_mu);
        g_status.running = false;
        g_status.progress = 1.f;
        (void)trainStart;
    } catch (const std::exception& e) {
        setLog(std::string("training failed: ") + e.what());
        std::lock_guard<std::mutex> lk(g_mu);
        g_status.running = false;
    }
    g_running = false;
}

// ---------------------------------------------------------------------------
// HTTP
// ---------------------------------------------------------------------------
std::string urlDecode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '+') {
            o += ' ';
        } else if (s[i] == '%' && i + 2 < s.size()) {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            const int a = hex(s[i + 1]), b = hex(s[i + 2]);
            if (a >= 0 && b >= 0) {
                o += static_cast<char>((a << 4) | b);
                i += 2;
            } else {
                o += s[i];
            }
        } else {
            o += s[i];
        }
    }
    return o;
}

std::map<std::string, std::string> parseForm(const std::string& body) {
    std::map<std::string, std::string> m;
    std::stringstream ss(body);
    std::string pair;
    while (std::getline(ss, pair, '&')) {
        const auto eq = pair.find('=');
        if (eq == std::string::npos) {
            m[urlDecode(pair)] = "";
        } else {
            m[urlDecode(pair.substr(0, eq))] = urlDecode(pair.substr(eq + 1));
        }
    }
    return m;
}

std::string readWholeFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void sendHttp(int fd, int code, const std::string& type, const std::string& body) {
    std::ostringstream h;
    h << "HTTP/1.1 " << code << (code == 200 ? " OK" : " Error") << "\r\n";
    h << "Content-Type: " << type << "\r\n";
    h << "Content-Length: " << body.size() << "\r\n";
    h << "Cache-Control: no-store\r\n";
    h << "Connection: close\r\n\r\n";
    const std::string head = h.str();
    ::send(fd, head.data(), head.size(), 0);
    size_t off = 0;
    while (off < body.size()) {
        const ssize_t n = ::send(fd, body.data() + off, body.size() - off, 0);
        if (n <= 0) break;
        off += static_cast<size_t>(n);
    }
}

std::string statusJson() {
    std::lock_guard<std::mutex> lk(g_mu);
    std::ostringstream o;
    o << "{\"running\":" << (g_status.running ? "true" : "false")
      << ",\"epoch\":" << g_status.epoch << ",\"epochs\":" << g_status.epochs
      << ",\"progress\":" << g_status.progress << ",\"trainLoss\":" << g_status.trainLoss
      << ",\"valLoss\":" << g_status.valLoss << ",\"valAcc\":" << g_status.valAcc
      << ",\"msStep\":" << g_status.msStep << ",\"imgPerSec\":" << g_status.imgPerSec
      << ",\"peakMB\":" << g_status.peakMB << ",\"backend\":\"" << jsonEscape(g_status.backend)
      << "\",\"device\":\"" << jsonEscape(g_status.device) << "\""
      << ",\"images\":" << g_status.images << ",\"withGps\":" << g_status.withGps
      << ",\"dropped\":" << g_status.dropped << ",\"classes\":" << g_status.classes
      << ",\"trainN\":" << g_status.trainN << ",\"valN\":" << g_status.valN
      << ",\"history\":[";
    for (size_t i = 0; i < g_status.history.size(); ++i) {
        const auto& h = g_status.history[i];
        if (i) o << ",";
        o << "{\"epoch\":" << h.epoch << ",\"train\":" << h.train << ",\"val\":" << h.val
          << ",\"acc\":" << h.acc << "}";
    }
    o << "],\"log\":[";
    for (size_t i = 0; i < g_status.log.size(); ++i) {
        if (i) o << ",";
        o << "\"" << jsonEscape(g_status.log[i]) << "\"";
    }
    o << "]}";
    return o.str();
}

void applyParams(const std::map<std::string, std::string>& p) {
    auto has = [&](const char* k) { return p.find(k) != p.end(); };
    auto get = [&](const char* k, const std::string& def) {
        auto it = p.find(k);
        return it == p.end() ? def : it->second;
    };
    if (has("path")) g_cfg.path = get("path", g_cfg.path);
    if (has("gridN")) g_cfg.gridN = std::max(2, std::min(8, std::stoi(get("gridN", "3"))));
    if (has("minPerCell")) g_cfg.minPerCell = std::max(1, std::min(100, std::stoi(get("minPerCell", "2"))));
    if (has("valSplit")) g_cfg.valSplit = std::max(0.0, std::min(0.5, std::stod(get("valSplit", "0.2"))));
    if (has("dedupe")) g_cfg.dedupe = std::max(0.0, std::stod(get("dedupe", "0")));
    if (has("autoBounds")) g_cfg.autoBounds = get("autoBounds", "1") == "1";
    if (has("latMin")) g_cfg.latMin = std::stod(get("latMin", "-90"));
    if (has("latMax")) g_cfg.latMax = std::stod(get("latMax", "90"));
    if (has("lonMin")) g_cfg.lonMin = std::stod(get("lonMin", "-180"));
    if (has("lonMax")) g_cfg.lonMax = std::stod(get("lonMax", "180"));
    if (has("hidden")) {
        const std::string h = get("hidden", "");
        if (h.empty() || h.find_first_not_of("0123456789, ") == std::string::npos) g_cfg.hidden = h;
    }
    if (has("activation")) g_cfg.activation = get("activation", "relu") == "gelu" ? "gelu" : "relu";
    if (has("epochs")) g_cfg.epochs = std::max(1, std::min(500, std::stoi(get("epochs", "40"))));
    if (has("batch")) g_cfg.batch = std::max(1, std::min(512, std::stoi(get("batch", "32"))));
    if (has("lr")) g_cfg.lr = static_cast<float>(std::max(1e-6, std::min(1.0, std::stod(get("lr", "0.003")))));
    if (has("fp16")) g_cfg.fp16 = get("fp16", "0") == "1";
    if (has("seed")) g_cfg.seed = std::stoi(get("seed", "7"));
}

std::string handleRequest(const std::string& method, const std::string& path,
                          const std::map<std::string, std::string>& form) {
    if (path == "/api/scan") {
        const auto pit = form.find("path");
        if (pit != form.end() && !pit->second.empty()) g_cfg.path = pit->second;
        ScanSummary s = scanFolder(g_cfg.path);
        {
            std::lock_guard<std::mutex> lk(g_mu);
            g_status.images = s.images;
            g_status.withGps = s.withGps;
        }
        if (s.decoded == 0) {
            std::lock_guard<std::mutex> lk(g_mu);
            g_ds = Dataset();
            g_status.classes = 0;
            g_status.trainN = 0;
            g_status.valN = 0;
            g_status.dropped = 0;
        }
        const std::string err = rebuildDataset();
        std::ostringstream o;
        o << "{\"ok\":" << (err.empty() ? "true" : "false")
          << ",\"error\":\"" << jsonEscape(err) << "\""
          << ",\"scanned\":" << s.images << ",\"gps\":" << s.withGps
          << ",\"decoded\":" << s.decoded << ",\"summary\":" << datasetSummaryJson()
          << ",\"points\":" << pointsJson() << "}";
        return o.str();
    }
    if (path == "/api/apply") {
        try {
            applyParams(form);
        } catch (const std::exception& e) {
            return std::string("{\"ok\":false,\"error\":\"bad parameter: ") + jsonEscape(e.what()) +
                   "\"}";
        }
        const std::string err = rebuildDataset();
        std::ostringstream o;
        o << "{\"ok\":" << (err.empty() ? "true" : "false")
          << ",\"error\":\"" << jsonEscape(err) << "\""
          << ",\"summary\":" << datasetSummaryJson()
          << ",\"points\":" << pointsJson() << "}";
        return o.str();
    }
    if (path == "/api/train") {
        if (g_running) return "{\"ok\":false,\"error\":\"already running\"}";
        try {
            applyParams(form);
        } catch (const std::exception& e) {
            return std::string("{\"ok\":false,\"error\":\"bad parameter: ") + jsonEscape(e.what()) +
                   "\"}";
        }
        if (g_ds.x.empty()) {
            const std::string err = rebuildDataset();
            if (!err.empty()) return "{\"ok\":false,\"error\":\"" + jsonEscape(err) + "\"}";
        }
        Dataset copy = g_ds;
        if (copy.x.empty()) return "{\"ok\":false,\"error\":\"empty dataset\"}";
        g_stop = false;
        g_running = true;
        std::thread(trainThread, g_cfg, std::move(copy)).detach();
        return "{\"ok\":true}";
    }
    if (path == "/api/stop") {
        g_stop = true;
        return "{\"ok\":true}";
    }
    if (path == "/api/status") return statusJson();
    if (path == "/api/points") return pointsJson();
    return "{\"ok\":false,\"error\":\"unknown endpoint\"}";
}

std::string contentTypeFor(const std::string& p) {
    if (p.size() > 5 && p.substr(p.size() - 5) == ".html") return "text/html; charset=utf-8";
    return "application/json";
}

void serveForever(int port, const std::string& host) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        std::perror("socket");
        return;
    }
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (host == "0.0.0.0" || host == "any") addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        return;
    }
    ::listen(fd, 16);
    std::printf("UI: http://%s:%d  (open in the phone browser)\n",
                host == "0.0.0.0" ? "127.0.0.1" : host.c_str(), port);
    std::fflush(stdout);

    while (true) {
        const int client = ::accept(fd, nullptr, nullptr);
        if (client < 0) continue;
        std::string req;
        char buf[8192];
        size_t headerEnd = std::string::npos;
        while (true) {
            const ssize_t n = ::recv(client, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, static_cast<size_t>(n));
            headerEnd = req.find("\r\n\r\n");
            if (headerEnd != std::string::npos) break;
            if (req.size() > (1u << 20)) break;
        }
        if (headerEnd == std::string::npos) {
            ::close(client);
            continue;
        }
        size_t contentLen = 0;
        {
            std::string headerLower = req.substr(0, headerEnd);
            std::transform(headerLower.begin(), headerLower.end(), headerLower.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            const size_t pos = headerLower.find("content-length:");
            if (pos != std::string::npos) {
                contentLen = static_cast<size_t>(std::strtoul(req.c_str() + pos + 15, nullptr, 10));
            }
        }
        const size_t need = headerEnd + 4 + contentLen;
        while (req.size() < need) {
            const ssize_t n = ::recv(client, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, static_cast<size_t>(n));
        }
        const std::string head = req.substr(0, headerEnd);
        const std::string body = req.size() > headerEnd + 4 ? req.substr(headerEnd + 4, contentLen) : "";

        std::istringstream hs(head);
        std::string method, target;
        hs >> method >> target;
        std::string path = target;
        std::map<std::string, std::string> query;
        const auto qpos = target.find('?');
        if (qpos != std::string::npos) {
            path = target.substr(0, qpos);
            query = parseForm(target.substr(qpos + 1));
        }
        auto form = parseForm(body);
        for (const auto& kv : query) form[kv.first] = kv.second;

        if (method == "GET" && (path == "/" || path == "/index.html")) {
            const std::string html = readWholeFile(g_uiPath);
            if (html.empty()) {
                sendHttp(client, 500, "text/plain", "UI file missing: " + g_uiPath);
            } else {
                sendHttp(client, 200, "text/html; charset=utf-8", html);
            }
        } else if (path.rfind("/api/", 0) == 0) {
            sendHttp(client, 200, "application/json", handleRequest(method, path, form));
        } else {
            sendHttp(client, 404, "text/plain", "not found");
        }
        ::close(client);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int port = 8090;
    std::string host = "127.0.0.1";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--ui" && i + 1 < argc) g_uiPath = argv[++i];
        else if (a == "--data" && i + 1 < argc) g_cfg.path = argv[++i];
        else if (a == "--help" || a == "-h") {
            std::printf("usage: %s [--port N] [--host 127.0.0.1|0.0.0.0] [--ui path] [--data folder]\n",
                        argv[0]);
            return 0;
        }
    }
    std::printf("vktrain location demo | data: %s | ui: %s\n", g_cfg.path.c_str(),
                g_uiPath.c_str());
    serveForever(port, host);
    return 0;
}
