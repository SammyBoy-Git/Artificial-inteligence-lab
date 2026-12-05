// stats.cpp: system and training sampling for the Artificial Intelligence Lab window.
// The Metrics and TrainStatus structs must match main.cpp exactly.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

const std::string METRICS_PATH = "logs/metrics.jsonl";

struct Metrics {
    double cpu = 0;
    double ram_pct = 0, ram_used_gb = 0, ram_total_gb = 0;
    bool gpu_ok = false;
    std::string gpu_name;
    double gpu_pct = 0, vram_pct = 0, vram_used_gb = 0, vram_total_gb = 0;
    double gpu_temp = 0, gpu_power = 0;
};

struct TrainStatus {
    bool running = false;
    long step = 0;
    bool has_eval = false;
    long last_eval_step = 0, steps_total = 0;
    double train_loss = 0, val_loss = 0, tokens_per_sec = 0;
};

namespace {

CRITICAL_SECTION g_spawn_lock;

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

double num(const std::string& s) {
    try { return std::stod(s); } catch (...) { return 0.0; }
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string last_line(const std::string& path) {
    std::ifstream f(path);
    std::string line, last;
    while (std::getline(f, line))
        if (!line.empty()) last = line;
    return last;
}

double json_num(const std::string& line, const std::string& key) {
    std::string pat = "\"" + key + "\":";
    size_t p = line.find(pat);
    if (p == std::string::npos) return 0;
    return std::strtod(line.c_str() + p + pat.size(), nullptr);
}

unsigned long long ft_u64(const FILETIME& f) {
    return (static_cast<unsigned long long>(f.dwHighDateTime) << 32) | f.dwLowDateTime;
}

// CPU usage since the previous call.
double cpu_percent_now() {
    static unsigned long long pi = 0, pk = 0, pu = 0;
    FILETIME idle, kernel, user;
    GetSystemTimes(&idle, &kernel, &user);
    unsigned long long i = ft_u64(idle), k = ft_u64(kernel), u = ft_u64(user);
    unsigned long long di = i - pi, dt = (k - pk) + (u - pu);
    pi = i; pk = k; pu = u;
    if (dt == 0) return 0;
    return 100.0 * (1.0 - static_cast<double>(di) / static_cast<double>(dt));
}

}  // namespace

void init_stats() {
    InitializeCriticalSection(&g_spawn_lock);
}

// Runs a command through cmd.exe with no window. If out is set, captures its output.
bool run_hidden(const std::string& cmdline, std::string* out, DWORD timeout_ms) {
    std::string full = "cmd.exe /c " + cmdline;
    std::vector<char> buf(full.begin(), full.end());
    buf.push_back('\0');

    STARTUPINFOA si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi{};

    if (out) {
        HANDLE rd = nullptr, wr = nullptr;
        bool ok = false;
        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof sa;
        sa.bInheritHandle = TRUE;

        // Keep pipe creation and process start under one lock, so no other
        // process inherits the write end by accident.
        EnterCriticalSection(&g_spawn_lock);
        if (CreatePipe(&rd, &wr, &sa, 0)) {
            SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
            si.dwFlags |= STARTF_USESTDHANDLES;
            si.hStdOutput = wr;
            si.hStdError = wr;
            ok = CreateProcessA(nullptr, buf.data(), nullptr, nullptr, TRUE,
                                CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi) != 0;
            CloseHandle(wr);
        }
        LeaveCriticalSection(&g_spawn_lock);

        if (!ok) {
            if (rd) CloseHandle(rd);
            return false;
        }
        char chunk[4096];
        DWORD n = 0;
        while (ReadFile(rd, chunk, sizeof chunk, &n, nullptr) && n > 0)
            out->append(chunk, n);
        CloseHandle(rd);
    } else {
        if (!CreateProcessA(nullptr, buf.data(), nullptr, nullptr, FALSE,
                            CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi))
            return false;
    }

    WaitForSingleObject(pi.hProcess, timeout_ms);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return true;
}

// Starts a command through cmd.exe with no window and does not wait for it.
bool spawn_hidden(const std::string& cmdline) {
    std::string full = "cmd.exe /c " + cmdline;
    std::vector<char> buf(full.begin(), full.end());
    buf.push_back('\0');

    STARTUPINFOA si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(nullptr, buf.data(), nullptr, nullptr, FALSE,
                        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi))
        return false;
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return true;
}

void sample_system(Metrics& m) {
    m.cpu = cpu_percent_now();

    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    GlobalMemoryStatusEx(&ms);
    m.ram_total_gb = ms.ullTotalPhys / 1073741824.0;
    m.ram_used_gb = (ms.ullTotalPhys - ms.ullAvailPhys) / 1073741824.0;
    m.ram_pct = m.ram_total_gb > 0 ? 100.0 * m.ram_used_gb / m.ram_total_gb : 0;

    std::string out;
    run_hidden("nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,"
               "temperature.gpu,power.draw --format=csv,noheader,nounits", &out, 5000);
    out = out.substr(0, out.find('\n'));

    std::vector<std::string> f;
    std::stringstream ss(out);
    std::string tok;
    while (std::getline(ss, tok, ',')) f.push_back(trim(tok));

    m.gpu_ok = f.size() >= 6;
    if (m.gpu_ok) {
        m.gpu_name = f[0];
        m.gpu_pct = num(f[1]);
        m.vram_used_gb = num(f[2]) / 1024.0;
        m.vram_total_gb = num(f[3]) / 1024.0;
        m.vram_pct = m.vram_total_gb > 0 ? 100.0 * m.vram_used_gb / m.vram_total_gb : 0;
        m.gpu_temp = num(f[4]);
        m.gpu_power = num(f[5]);
    } else {
        m.gpu_name.clear();
    }
}

TrainStatus read_training() {
    TrainStatus t;
    std::istringstream hb(read_file("logs/heartbeat.txt"));
    long step = 0;
    double hb_time = 0;
    hb >> step >> hb_time;
    t.step = step;
    t.running = !hb.fail() && std::time(nullptr) - static_cast<std::time_t>(hb_time) < 30;

    std::string last = last_line(METRICS_PATH);
    if (!last.empty()) {
        t.has_eval = true;
        t.last_eval_step = static_cast<long>(json_num(last, "step"));
        t.steps_total = static_cast<long>(json_num(last, "steps_total"));
        t.train_loss = json_num(last, "train_loss");
        t.val_loss = json_num(last, "val_loss");
        t.tokens_per_sec = json_num(last, "tokens_per_sec");
    }
    return t;
}
