// main.cpp: Artificial Intelligence Lab window (live graphs, chat, token view, training controls).
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <shellapi.h>
#include <ctime>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <new>
#include <stdexcept>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

// ---- From stats.cpp. These structs must match stats.cpp exactly. ----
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

void init_stats();
void sample_system(Metrics& m);
TrainStatus read_training();
bool run_hidden(const std::string& cmdline, std::string* out, DWORD timeout_ms);
bool spawn_hidden(const std::string& cmdline);

// True if training is running (its heartbeat is recent). Also returns the current step.
bool training_running(long& step) {
    TrainStatus t = read_training();
    step = t.step;
    return t.running;
}

// ---------- Settings ----------
const std::string TRAIN_ARGS  = "--preset medium --steps 0 --batch 0 --passes 1.0";  // 0 = automatic
const std::string CKPT        = "checkpoints/latest.pt";
const std::string STOP_FILE   = "checkpoints/STOP";
const std::string METRICS     = "logs/metrics.jsonl";
const std::string MODEL_FILE  = "model_info.txt";
const std::string SYS_FILE    = "system_prompt.txt";
const std::string CHAT_PROMPT = "logs/chat_prompt.txt";
const std::string CHAT_OUT    = "logs/chat_out.txt";
const std::string DATA_TXT    = "data/input.txt";
const std::string DATA_BIN    = "data/train.bin";
const std::string PLAN        = "logs/plan.txt";       // steps/batch chosen by the engine
const std::string ESTIMATE    = "logs/estimate.txt";   // hardware measurement from the plan command
const std::string RUN_FILE    = "checkpoints/run.txt"; // step/steps/batch of the last saved run
const int HISTORY   = 120;   // seconds of graph history
const int INFO_H    = 88;
const int BTN_W     = 96, BTN_H = 32;
const int GRAPH_PCT = 55;    // percent of window width given to the graph
const int MARGIN    = 10;
const int STRIP_H   = 150;   // token panel height
const int INPUT_H   = 34;

// ---- Colors ----
const COLORREF C_BG     = RGB(11, 13, 19);
const COLORREF C_PANEL  = RGB(21, 24, 33);
const COLORREF C_PANEL2 = RGB(31, 35, 48);
const COLORREF C_TEXT   = RGB(232, 236, 245);
const COLORREF C_MUTED  = RGB(128, 136, 156);
const COLORREF C_ACCENT = RGB(102, 126, 255);   // indigo
const COLORREF C_TEAL   = RGB(56, 206, 178);
const COLORREF C_RED    = RGB(235, 96, 116);
const COLORREF C_CPU    = RGB(72, 226, 150);
const COLORREF C_RAM    = RGB(92, 168, 255);
const COLORREF C_GPU    = RGB(255, 152, 84);
const COLORREF C_GRID   = RGB(44, 49, 63);

enum {
    ID_LOG = 100, ID_INPUT, ID_SEND, ID_TRAIN, ID_STOP, ID_PREP, ID_NAME,
    ID_FULLSCREEN, ID_EXIT_FULL, ID_RESUME, ID_VOICE
};
enum { WM_APP_REPLY = WM_APP + 1, WM_APP_PREP_DONE = WM_APP + 2, WM_APP_PLAN_DONE = WM_APP + 3,
       WM_TRAY = WM_APP + 10, WM_APP_DIAG = WM_APP + 4 };
enum { ID_TRAY_SHOW = 500, ID_TRAY_VOICE, ID_TRAY_RL, ID_TRAY_AUTO_OFF, ID_TRAY_AUTO_6H,
       ID_TRAY_AUTO_24H, ID_TRAY_EXIT, ID_TRAY_EXIT_STOP, ID_TRAY_EXPORT };

// Data prep: how much RAM it may use, and the live progress shown in the top bar.
const double PREP_RAM_GB = 6.5;
std::atomic<double> g_prep_progress{0.0};
std::atomic<double> g_prep_ram_mb{0.0};     // RAM the prep is using right now, in MB
std::atomic<bool> g_prep_busy{false};
bool g_plan_busy = false;             // UI thread only: the hardware measurement is running
double g_rate = 0;                    // training speed in steps per second (smoothed)
long g_rate_step = -1;                // step seen at the last speed sample
ULONGLONG g_rate_tick = 0;            // time of the last speed sample (ms)

// Background and tray state
NOTIFYICONDATAA g_nid{};              // the tray icon
bool g_quitting = false;              // true when the app is really closing (not just hiding)
bool g_auto_plan = false;             // a plan was started for regular training (no dialog)
int g_auto_hours = 0;                 // regular training interval in hours (0 = off)
std::time_t g_auto_next = 0;          // when regular training is next due
bool g_prev_rl = false;               // was reinforcement learning running at the last tick
HANDLE g_instance_mutex = nullptr;    // makes sure only one copy of the app runs

// ---------- Helpers ----------
std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::vector<std::string> split_words(const std::string& s) {
    std::istringstream ss(s);
    std::vector<std::string> v;
    std::string w;
    while (ss >> w) v.push_back(w);
    return v;
}

double num(const std::string& s) {
    try { return std::stod(s); } catch (...) { return 0.0; }
}

std::string fmt(double v, int digits = 1) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(digits) << v;
    return s.str();
}

HMENU mid(int id) { return reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)); }

// Converts \n to \r\n for the edit control.
std::string crlf(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (char c : text) {
        if (c == '\r') continue;
        if (c == '\n') out += "\r\n";
        else out += c;
    }
    return out;
}

// ---------- System prompt (system_prompt.txt) ----------
struct SystemPrompt {
    std::string ai_name = "SYSTEM";
    std::string human_name = "HUMAN";
    std::string speak = "a robot";
    std::string act = "a robot";
};

SystemPrompt load_system() {
    SystemPrompt s;
    std::ifstream f(SYS_FILE);
    std::string line;
    while (std::getline(f, line)) {
        line = trim(line);
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = trim(line.substr(0, eq));
        std::string val = trim(line.substr(eq + 1));
        if (val.empty()) continue;
        if (key == "ai_name")         s.ai_name = val;
        else if (key == "human_name") s.human_name = val;
        else if (key == "speak")      s.speak = val;
        else if (key == "act")        s.act = val;
    }
    return s;
}

void save_system(const SystemPrompt& s) {
    std::ofstream f(SYS_FILE);
    f << "ai_name=" << s.ai_name << "\n"
      << "human_name=" << s.human_name << "\n"
      << "speak=" << s.speak << "\n"
      << "act=" << s.act << "\n";
}

std::string render_system(const SystemPrompt& s) {
    return "Your name is \"" + s.ai_name + "\".\n"
         + "My name is \"" + s.human_name + "\".\n"
         + "Speak like you are " + s.speak + ".\n"
         + "Act like you are " + s.act + ".";
}

std::string clean_reply(const std::string& raw, const SystemPrompt& sp) {
    std::string r = raw;
    size_t cut = r.find("\n" + sp.human_name + ":");
    if (cut != std::string::npos) r = r.substr(0, cut);
    r = trim(r);
    std::string echo = sp.ai_name + ":";
    if (r.rfind(echo, 0) == 0) r = trim(r.substr(echo.size()));
    if (r.empty()) return std::string("[no reply, see logs\\engine.log]");
    return r;
}

// ---------- Model name (model_info.txt) ----------
struct ModelInfo {
    std::string name, version, purpose;
};

ModelInfo load_model() {
    ModelInfo m;
    std::ifstream f(MODEL_FILE);
    std::string line;
    while (std::getline(f, line)) {
        line = trim(line);
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = trim(line.substr(0, eq));
        std::string v = trim(line.substr(eq + 1));
        if (k == "name")         m.name = v;
        else if (k == "version") m.version = v;
        else if (k == "purpose") m.purpose = v;
    }
    return m;
}

void save_model(const ModelInfo& m) {
    std::ofstream f(MODEL_FILE);
    f << "name=" << m.name << "\n"
      << "version=" << m.version << "\n"
      << "purpose=" << m.purpose << "\n";
}

// "ONYX-1.0-General"
std::string model_title(const ModelInfo& m) {
    if (m.name.empty()) return "(not named)";
    std::string t = m.name;
    if (!m.version.empty()) t += "-" + m.version;
    if (!m.purpose.empty()) t += "-" + m.purpose;
    for (char& c : t)
        if (c == ' ') c = '-';
    return t;
}

// ---------- Global UI state ----------
HINSTANCE g_inst = nullptr;
HWND g_main = nullptr, g_info = nullptr, g_graph = nullptr, g_tokens = nullptr, g_activity = nullptr;
HWND g_log = nullptr, g_input = nullptr, g_send = nullptr;
HWND g_train = nullptr, g_stop = nullptr, g_prep = nullptr, g_name = nullptr, g_resume = nullptr;
WNDPROC g_old_input = nullptr, g_old_log = nullptr;
HFONT g_font_big = nullptr, g_font_mid = nullptr, g_font_small = nullptr;
HFONT g_font_ui = nullptr, g_font_tiny = nullptr;
HBRUSH g_brush_bg = nullptr, g_brush_panel = nullptr;

CRITICAL_SECTION g_lock;
std::vector<Metrics> g_history;   // guarded by g_lock
Metrics g_latest;                 // guarded by g_lock
TrainStatus g_train_status;       // guarded by g_lock

// UI thread only:
std::string g_chat_text;          // committed chat log (CRLF)
std::string g_status = "Ready.";
ModelInfo g_model;
SystemPrompt g_pending_sp;
bool g_chat_busy = false;         // waiting for the engine
bool g_was_running = false;
long g_target_steps = 5000;
bool g_fullscreen = false;
LONG g_prev_style = 0;
WINDOWPLACEMENT g_prev_place{};

// Typing effect state
bool g_typing = false;
std::string g_type_prefix;        // e.g. "SYSTEM: "
std::string g_type_full;          // the cleaned reply
size_t g_type_pos = 0;            // bytes revealed so far
double g_type_acc = 0;            // fractional characters carried between ticks
int g_prompt_tokens = 0;          // size of the last prompt (byte-level)

HFONT make_font(int height, int weight) {
    return CreateFontA(-height, 0, 0, 0, weight, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                       OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                       DEFAULT_PITCH | FF_DONTCARE, "Segoe UI");
}

// Draws text and returns the x position after it.
int draw_text(HDC dc, int x, int y, const std::string& s, COLORREF color) {
    SetTextColor(dc, color);
    TextOutA(dc, x, y, s.c_str(), static_cast<int>(s.size()));
    SIZE sz{};
    GetTextExtentPoint32A(dc, s.c_str(), static_cast<int>(s.size()), &sz);
    return x + sz.cx;
}

void fill_rect_color(HDC dc, const RECT& r, COLORREF c) {
    HBRUSH b = CreateSolidBrush(c);
    FillRect(dc, &r, b);
    DeleteObject(b);
}

void fill_round(HDC dc, const RECT& r, COLORREF c, int rad) {
    HBRUSH b = CreateSolidBrush(c);
    HGDIOBJ ob = SelectObject(dc, b);
    HGDIOBJ op = SelectObject(dc, GetStockObject(NULL_PEN));
    RoundRect(dc, r.left, r.top, r.right, r.bottom, rad, rad);
    SelectObject(dc, ob);
    SelectObject(dc, op);
    DeleteObject(b);
}

// Clips a window to a rounded rectangle, so its corners look rounded.
void round_window(HWND hw, int rad) {
    RECT rc;
    GetClientRect(hw, &rc);
    HRGN rgn = CreateRoundRectRgn(0, 0, rc.right + 1, rc.bottom + 1, rad, rad);
    SetWindowRgn(hw, rgn, TRUE);   // the system owns rgn after this call
}

// ---------- Graph painting ----------
template <typename Getter>
void draw_series(HDC dc, const std::vector<Metrics>& hist, int L, int T, int gw, int gh,
                 Getter get, COLORREF color) {
    if (hist.size() < 2) return;
    HPEN pen = CreatePen(PS_SOLID, 2, color);
    HPEN old = (HPEN)SelectObject(dc, pen);
    int n = static_cast<int>(hist.size());
    for (int i = 0; i < n; ++i) {
        double v = std::min(100.0, std::max(0.0, get(hist[i])));
        int x = L + gw * (HISTORY - n + i) / (HISTORY - 1);
        int y = T + gh - static_cast<int>(gh * v / 100.0);
        if (i == 0) MoveToEx(dc, x, y, nullptr);
        else LineTo(dc, x, y);
    }
    SelectObject(dc, old);
    DeleteObject(pen);
}

void paint_graph(HDC dc, const RECT& rc) {
    int W = rc.right, H = rc.bottom;
    if (W < 120 || H < 120) return;

    std::vector<Metrics> hist;
    Metrics cur;
    EnterCriticalSection(&g_lock);
    hist = g_history;
    cur = g_latest;
    LeaveCriticalSection(&g_lock);

    // Off-screen bitmap, copied over at the end, so the graph doesn't flicker.
    HDC mem = CreateCompatibleDC(dc);
    HBITMAP bmp = CreateCompatibleBitmap(dc, W, H);
    HBITMAP oldBmp = (HBITMAP)SelectObject(mem, bmp);
    SelectObject(mem, g_font_small);
    SetBkMode(mem, TRANSPARENT);

    RECT all = {0, 0, W, H};
    fill_rect_color(mem, all, C_PANEL);

    const int L = 44, R = 16, T = 62, B = 26;
    int gw = W - L - R, gh = H - T - B;

    HPEN gridPen = CreatePen(PS_SOLID, 1, C_GRID);
    HPEN oldPen = (HPEN)SelectObject(mem, gridPen);
    for (int i = 0; i <= 4; ++i) {
        int y = T + gh * i / 4;
        MoveToEx(mem, L, y, nullptr);
        LineTo(mem, L + gw, y);
        draw_text(mem, 6, y - 8, std::to_string(100 - 25 * i) + "%", C_MUTED);
    }
    SelectObject(mem, oldPen);
    DeleteObject(gridPen);

    draw_series(mem, hist, L, T, gw, gh, [](const Metrics& m) { return m.cpu; }, C_CPU);
    draw_series(mem, hist, L, T, gw, gh, [](const Metrics& m) { return m.ram_pct; }, C_RAM);
    draw_series(mem, hist, L, T, gw, gh, [](const Metrics& m) { return m.gpu_pct; }, C_GPU);

    // Legend with current values, each in its line's color.
    int x = draw_text(mem, L, 10, "CPU " + fmt(cur.cpu, 0) + "%", C_CPU);
    x = draw_text(mem, x + 16, 10, "RAM " + fmt(cur.ram_pct, 0) + "%", C_RAM);
    draw_text(mem, x + 16, 10, "GPU " + fmt(cur.gpu_pct, 0) + "%", C_GPU);
    draw_text(mem, W - 136, 10, "last 2 minutes", C_MUTED);

    std::string detail = "RAM " + fmt(cur.ram_used_gb) + " / " + fmt(cur.ram_total_gb) + " GB";
    if (cur.gpu_ok) {
        detail += "    VRAM " + fmt(cur.vram_used_gb) + " / " + fmt(cur.vram_total_gb) + " GB";
        detail += "    " + fmt(cur.gpu_temp, 0) + " C    " + fmt(cur.gpu_power, 1) + " W";
        detail += "    " + cur.gpu_name;
    } else {
        detail += "    GPU not detected (nvidia-smi)";
    }
    draw_text(mem, L, 34, detail, C_MUTED);

    BitBlt(dc, 0, 0, W, H, mem, 0, 0, SRCCOPY);
    SelectObject(mem, oldBmp);
    DeleteObject(bmp);
    DeleteDC(mem);
}

// ---------- Info bar painting ----------
void paint_info(HDC dc, const RECT& rc) {
    fill_rect_color(dc, rc, C_PANEL);
    SetBkMode(dc, TRANSPARENT);

    static const char* DAYS[] = {"Sunday", "Monday", "Tuesday", "Wednesday",
                                 "Thursday", "Friday", "Saturday"};
    static const char* MONTHS[] = {"January", "February", "March", "April", "May", "June",
                                   "July", "August", "September", "October", "November", "December"};
    SYSTEMTIME st;
    GetLocalTime(&st);
    char tbuf[16], dbuf[64];
    int hour12 = st.wHour % 12;
    if (hour12 == 0) hour12 = 12;
    snprintf(tbuf, sizeof tbuf, "%d:%02d:%02d %s", hour12, st.wMinute, st.wSecond,
             st.wHour < 12 ? "AM" : "PM");
    snprintf(dbuf, sizeof dbuf, "%s, %s %d, %d",
             DAYS[st.wDayOfWeek], MONTHS[st.wMonth - 1], st.wDay, st.wYear);

    TrainStatus ts;
    EnterCriticalSection(&g_lock);
    ts = g_train_status;
    LeaveCriticalSection(&g_lock);

    SelectObject(dc, g_font_big);
    draw_text(dc, 16, 6, tbuf, C_TEXT);
    SelectObject(dc, g_font_small);
    draw_text(dc, 18, 54, dbuf, C_MUTED);

    const int X = 230;
    SelectObject(dc, g_font_mid);
    draw_text(dc, X, 8, "Model: " + model_title(g_model), C_ACCENT);

    double frac = 0;
    std::string line;
    SelectObject(dc, g_font_small);
    if (ts.running) {
        long total = g_target_steps > 0 ? g_target_steps
                   : (ts.steps_total > 0 ? ts.steps_total : 1);
        frac = static_cast<double>(ts.step) / static_cast<double>(total);
        line = "Training  step " + std::to_string(ts.step) + " / " + std::to_string(total)
             + "  (" + fmt(frac * 100, 0) + "%)";
        if (ts.has_eval)
            line += "    train " + fmt(ts.train_loss, 3) + "   val " + fmt(ts.val_loss, 3)
                  + "   " + fmt(ts.tokens_per_sec, 0) + " tok/s";
    } else {
        line = g_status;
        if (ts.steps_total > 0)
            frac = static_cast<double>(ts.last_eval_step) / static_cast<double>(ts.steps_total);
    }
    draw_text(dc, X, 34, line, RGB(206, 212, 224));

    RECT bar = {X, 64, rc.right - 18, 76};
    if (bar.right > bar.left + 20) {
        fill_round(dc, bar, C_PANEL2, 6);
        frac = std::min(1.0, std::max(0.0, frac));
        RECT fill = bar;
        fill.right = bar.left + static_cast<int>((bar.right - bar.left) * frac);
        if (fill.right > fill.left + 2)
            fill_round(dc, fill, ts.running ? C_TEAL : C_ACCENT, 6);
    }
}

// ---------- Token panel ----------
std::string chip_label(unsigned char b) {
    if (b == '\n') return "\\n";
    if (b == '\r') return "\\r";
    if (b == '\t') return "\\t";
    if (b == ' ') return "_";
    if (b >= 33 && b <= 126) return std::string(1, static_cast<char>(b));
    return "?";
}

COLORREF chip_color(unsigned char b) {
    if (b == '\n' || b == '\r') return RGB(150, 104, 36);   // line breaks
    if (b == ' ' || b == '\t')  return RGB(52, 58, 74);     // spaces
    if (std::isalpha(b))        return RGB(44, 76, 150);    // letters
    if (std::isdigit(b))        return RGB(28, 116, 104);   // digits
    if (b >= 128)               return RGB(120, 62, 150);   // UTF-8 bytes
    if (std::ispunct(b))        return RGB(104, 70, 170);   // punctuation
    return RGB(120, 50, 60);                                // control characters
}

struct ChipPos {
    int x, y;
    unsigned char b;
};

void paint_tokens(HDC dc, const RECT& rc) {
    fill_rect_color(dc, rc, C_PANEL);
    SetBkMode(dc, TRANSPARENT);

    SelectObject(dc, g_font_small);
    std::string head;
    if (g_type_full.empty() && !g_typing) {
        head = "Tokens appear here after you send a message.";
    } else {
        head = "Prompt: " + std::to_string(g_prompt_tokens) + " tokens     Reply: "
             + std::to_string(g_type_pos) + " / " + std::to_string(g_type_full.size())
             + " tokens     (byte-level: 1 token = 1 byte, number under each = token ID)";
    }
    draw_text(dc, 14, 8, head, C_MUTED);

    const int CW = 40, CH = 38, GAP = 5, ROW = CH + GAP;
    const int X0 = 14, Y0 = 34;
    int maxX = rc.right - 14;

    std::vector<ChipPos> pos;
    pos.reserve(g_type_pos);
    int x = X0, row = 0;
    for (size_t i = 0; i < g_type_pos && i < g_type_full.size(); ++i) {
        if (x + CW > maxX) { x = X0; ++row; }
        pos.push_back({x, row, static_cast<unsigned char>(g_type_full[i])});
        x += CW + GAP;
    }

    // Show the newest rows that fit, so the panel scrolls with the typing.
    int visible = std::max(1, static_cast<int>((rc.bottom - Y0 - 4) / ROW));
    int first_row = std::max(0, row - visible + 1);

    for (const auto& p : pos) {
        int r = p.y - first_row;
        if (r < 0) continue;
        int top = Y0 + r * ROW;
        RECT cr = {p.x, top, p.x + CW, top + CH};

        fill_round(dc, cr, chip_color(p.b), 10);

        SelectObject(dc, g_font_small);
        RECT t1 = {cr.left, cr.top + 2, cr.right, cr.top + 21};
        std::string lab = chip_label(p.b);
        SetTextColor(dc, C_TEXT);
        DrawTextA(dc, lab.c_str(), -1, &t1, DT_CENTER | DT_SINGLELINE | DT_VCENTER);

        SelectObject(dc, g_font_tiny);
        RECT t2 = {cr.left, cr.top + 21, cr.right, cr.bottom};
        std::string id = std::to_string(p.b);
        SetTextColor(dc, RGB(205, 210, 224));
        DrawTextA(dc, id.c_str(), -1, &t2, DT_CENTER | DT_SINGLELINE | DT_VCENTER);
    }
}

// ---------- Naming dialog (a small popup window, no resource file needed) ----------
struct NameDlg {
    HWND ed[3] = {nullptr, nullptr, nullptr};
    std::string vals[3];
    bool ok = false;
    bool done = false;
};

LRESULT CALLBACK NameDlgProc(HWND h, UINT m, WPARAM w, LPARAM l) {
    NameDlg* st = reinterpret_cast<NameDlg*>(GetWindowLongPtrA(h, GWLP_USERDATA));
    switch (m) {
    case WM_CREATE: {
        auto* cs = reinterpret_cast<CREATESTRUCTA*>(l);
        st = static_cast<NameDlg*>(cs->lpCreateParams);
        SetWindowLongPtrA(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(st));
        const char* labels[3] = {"Model name:", "Version:", "Purpose:"};
        for (int i = 0; i < 3; ++i) {
            CreateWindowA("STATIC", labels[i], WS_CHILD | WS_VISIBLE,
                          16, 18 + i * 36, 90, 20, h, nullptr, g_inst, nullptr);
            st->ed[i] = CreateWindowA("EDIT", "", WS_CHILD | WS_VISIBLE | WS_BORDER |
                                      WS_TABSTOP | ES_AUTOHSCROLL,
                                      110, 14 + i * 36, 230, 24, h, mid(200 + i), g_inst, nullptr);
            SetWindowTextA(st->ed[i], st->vals[i].c_str());
        }
        CreateWindowA("BUTTON", "OK", WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_DEFPUSHBUTTON,
                      170, 130, 80, 28, h, mid(IDOK), g_inst, nullptr);
        CreateWindowA("BUTTON", "Cancel", WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                      260, 130, 80, 28, h, mid(IDCANCEL), g_inst, nullptr);
        SetFocus(st->ed[0]);
        return 0;
    }
    case WM_COMMAND:
        if (LOWORD(w) == IDOK) {
            for (int i = 0; i < 3; ++i) {
                char buf[128] = {0};
                GetWindowTextA(st->ed[i], buf, sizeof buf);
                st->vals[i] = trim(buf);
            }
            if (st->vals[0].empty()) {
                MessageBoxA(h, "Enter a model name.", "Name model", MB_OK | MB_ICONWARNING);
                SetFocus(st->ed[0]);
                return 0;
            }
            st->ok = true;
            DestroyWindow(h);
            return 0;
        }
        if (LOWORD(w) == IDCANCEL) {
            DestroyWindow(h);
            return 0;
        }
        break;
    case WM_CLOSE:
        DestroyWindow(h);
        return 0;
    case WM_DESTROY:
        if (st) st->done = true;
        return 0;
    }
    return DefWindowProcA(h, m, w, l);
}

// Shows the dialog and waits for it. Returns true and saves the info if the user pressed OK.
bool ask_model_info(ModelInfo& info) {
    static bool registered = false;
    if (!registered) {
        WNDCLASSA wc{};
        wc.lpfnWndProc = NameDlgProc;
        wc.hInstance = g_inst;
        wc.lpszClassName = "AILNameDlg";
        wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_BTNFACE + 1);
        wc.hCursor = LoadCursorA(nullptr, IDC_ARROW);
        RegisterClassA(&wc);
        registered = true;
    }

    NameDlg st;
    st.vals[0] = info.name;
    st.vals[1] = info.version.empty() ? "1.0" : info.version;
    st.vals[2] = info.purpose.empty() ? "General" : info.purpose;

    RECT r;
    GetWindowRect(g_main, &r);
    EnableWindow(g_main, FALSE);
    HWND dlg = CreateWindowExA(WS_EX_DLGMODALFRAME, "AILNameDlg", "Name your model",
                               WS_POPUP | WS_CAPTION | WS_SYSMENU,
                               r.left + 120, r.top + 120, 370, 210,
                               g_main, nullptr, g_inst, &st);
    if (dlg) ShowWindow(dlg, SW_SHOW);

    MSG msg;
    while (!st.done && GetMessageA(&msg, nullptr, 0, 0) > 0) {
        if (!IsDialogMessageA(dlg, &msg)) {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
    }

    EnableWindow(g_main, TRUE);
    SetForegroundWindow(g_main);
    if (!st.ok) return false;

    info.name = st.vals[0];
    info.version = st.vals[1];
    info.purpose = st.vals[2];
    save_model(info);
    return true;
}

// ---------- Chat and typing effect ----------
void refresh_log() {
    std::string shown = g_chat_text;
    if (g_typing) shown += g_type_prefix + crlf(g_type_full.substr(0, g_type_pos));
    SetWindowTextA(g_log, shown.c_str());
    int end = static_cast<int>(shown.size());
    SendMessageA(g_log, EM_SETSEL, end, end);
    SendMessageA(g_log, EM_SCROLLCARET, 0, 0);
    InvalidateRect(g_tokens, nullptr, FALSE);
}

void append_chat(const std::string& text) {
    g_chat_text += crlf(text) + "\r\n\r\n";
    refresh_log();
}

void begin_typing(const std::string& prefix, const std::string& text) {
    g_type_prefix = prefix;
    g_type_full = text;
    g_type_pos = 0;
    g_type_acc = 0;
    g_typing = true;
    refresh_log();
}

void finish_typing() {
    if (!g_typing) return;
    g_chat_text += g_type_prefix + crlf(g_type_full) + "\r\n\r\n";
    g_type_pos = g_type_full.size();
    g_typing = false;
    refresh_log();
}

// Reveals more of the reply each tick. Longer replies type faster:
// about 30 characters per second at the start, rising with the reply length, capped at 600.
void typing_tick() {
    if (!g_typing) return;
    double len = static_cast<double>(g_type_full.size());
    double rate = std::min(600.0, 30.0 + 0.15 * len);
    g_type_acc += rate * 0.03;
    size_t step = static_cast<size_t>(g_type_acc);
    g_type_acc -= static_cast<double>(step);
    if (step == 0) return;

    g_type_pos = std::min(g_type_full.size(), g_type_pos + step);
    // Never stop in the middle of a UTF-8 character.
    while (g_type_pos < g_type_full.size() &&
           (static_cast<unsigned char>(g_type_full[g_type_pos]) & 0xC0) == 0x80)
        ++g_type_pos;

    if (g_type_pos >= g_type_full.size()) finish_typing();
    else refresh_log();
}

void enable_chat(bool on) {
    EnableWindow(g_send, on);
    EnableWindow(g_input, on);
}

// Runs the engine's chat command in the background, then posts the reply to the window.
// Temperature for the next reply, chosen from the message: lower for questions and short
// messages (stay precise), higher for creative requests (more variety).
double g_reply_temp = 0.7;

double pick_temperature(const std::string& msg) {
    std::string low;
    for (char c : msg) low += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low.find('?') != std::string::npos) return 0.5;
    const char* creative[] = {"story", "tell me", "write", "once upon", "imagine", "poem", "pretend"};
    for (const char* w : creative)
        if (low.find(w) != std::string::npos) return 0.95;
    if (msg.size() < 12) return 0.6;
    return 0.7;
}

// Manual or automatic temperature, set with /temp. Saved in logs/temp.txt.
bool g_temp_auto = true;       // true: chosen per message; false: always g_temp_manual
double g_temp_manual = 0.7;
const std::string TEMP_FILE = "logs/temp.txt";

void save_temp() {
    std::ofstream f(TEMP_FILE, std::ios::binary | std::ios::trunc);
    f << (g_temp_auto ? std::string("auto") : fmt(g_temp_manual, 2));
}

void load_temp() {
    std::string t = trim(read_file(TEMP_FILE));
    if (t.empty() || t == "auto") { g_temp_auto = true; return; }
    double v = num(t);
    if (v >= 0.1 && v <= 1.5) {
        g_temp_auto = false;
        g_temp_manual = v;
    }
}

bool handle_temp_command(const std::string& line) {
    std::string low;
    for (char c : line) low += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    auto words = split_words(low);
    if (words.empty() || words[0] != "/temp") return false;

    if (words.size() == 1) {
        append_chat(g_temp_auto
            ? std::string("[Temperature is automatic: questions 0.5, stories 0.95, other messages 0.6 to 0.7. "
                          "Use /temp 0.8 to set it yourself.]")
            : std::string("[Temperature is set to ") + fmt(g_temp_manual, 2)
              + " for every reply. Use /temp auto to change it per message.]");
        return true;
    }
    if (words[1] == "auto") {
        g_temp_auto = true;
        save_temp();
        append_chat("[Temperature is automatic again.]");
        return true;
    }

    char* end = nullptr;
    double v = std::strtod(words[1].c_str(), &end);
    bool numeric = end != words[1].c_str() && end && *end == '\0';
    if (!numeric || v < 0.1 || v > 1.5) {
        append_chat("[Usage: /temp auto, or /temp 0.1 to 1.5 (lower is more precise, higher is more varied)]");
        return true;
    }
    g_temp_auto = false;
    g_temp_manual = v;
    save_temp();
    append_chat("[Temperature set to " + fmt(v, 2) + " for every reply. Use /temp auto to change it per message.]");
    return true;
}

bool g_judge_this = false;   // this message is being checked for learning

DWORD WINAPI chat_thread(LPVOID) {
    if (g_judge_this) {
        run_hidden("python engine.pyw judge --text-file logs/judge_in.txt --out logs/judge_out.json --queue",
                   nullptr, 120000);
    }
    run_hidden("python engine.pyw chat --prompt-file " + CHAT_PROMPT
               + " --out " + CHAT_OUT + " --tokens 200 --temp " + fmt(g_reply_temp, 2) + " --top-k 40",
               nullptr, 180000);
    std::string* reply = new std::string(read_file(CHAT_OUT));
    PostMessageA(g_main, WM_APP_REPLY, 0, reinterpret_cast<LPARAM>(reply));
    return 0;
}

// ---------- Reinforcement learning: /activate reinforcement learning -- T / F ----------
// The engine writes RL_FILE while the loop runs, and removes it when the loop stops.
const std::string RL_FILE = "logs/rl.txt";
const long RL_ROUND_STEPS = 300;

bool rl_active() { return std::filesystem::exists(RL_FILE); }

// "round 4   kept 2   best validation 1.732" for the activity panel.
std::string rl_headline() {
    std::istringstream ss(read_file(RL_FILE));
    std::string line, round = "0", kept = "0", best = "-", mode;
    while (std::getline(ss, line)) {
        line = trim(line);
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = trim(line.substr(0, eq));
        std::string v = trim(line.substr(eq + 1));
        if (k == "round") round = v;
        else if (k == "accepted") kept = v;
        else if (k == "best_val") best = v;
        else if (k == "mode") mode = v;
    }
    std::string title = mode == "max" ? "Reinforcement learning (MAX POWER)" : "Reinforcement learning";
    return title + "   round " + round + "   kept " + kept + "   best validation " + best;
}

// Handles "/activate reinforcement learning -- T" (on) and "... -- F" (off).
// Returns true if the line was this command, so it is not sent to the model.
bool handle_rl_command(const std::string& line) {
    std::string low;
    for (char c : line) low += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const std::string cmd = "/activate reinforcement learning";
    if (low.rfind(cmd, 0) != 0) return false;

    // The flag is the last word, ignoring punctuation, so "-- T" and "-- F" both work.
    std::string flag;
    auto words = split_words(low.substr(cmd.size()));
    if (!words.empty())
        for (char c : words.back())
            if (std::isalpha(static_cast<unsigned char>(c))) flag += c;

    bool on;
    if (flag == "t" || flag == "true" || flag == "on") {
        on = true;
    } else if (flag == "f" || flag == "false" || flag == "off") {
        on = false;
    } else {
        append_chat("[Usage: /activate reinforcement learning -- T   (use F to turn it off)]");
        return true;
    }

    if (on) {
        long step = 0;
        if (rl_active()) { append_chat("[Reinforcement learning is already on.]"); return true; }
        if (training_running(step)) { append_chat("[Training is running. Wait for it to finish first.]"); return true; }
        if (!std::filesystem::exists(CKPT)) { append_chat("[No trained model yet. Train one first.]"); return true; }

        std::filesystem::remove(STOP_FILE);
        g_target_steps = RL_ROUND_STEPS;
        if (spawn_hidden("pythonw engine.pyw improve --block 256 --round-steps "
                         + std::to_string(RL_ROUND_STEPS))) {
            append_chat("[Reinforcement learning on. Each round trains on your data starting from the best "
                        "model so far, and keeps the new model only if its validation loss improves. "
                        "Type /activate reinforcement learning -- F to stop.]");
        } else {
            append_chat("[Could not start reinforcement learning. Check that pythonw is on your PATH.]");
        }
        return true;
    }

    if (!rl_active()) { append_chat("[Reinforcement learning is already off.]"); return true; }
    {
        std::ofstream f(STOP_FILE);
        f << "stop";
    }
    append_chat("[Reinforcement learning will stop after the current round.]");
    return true;
}

// "/export model": writes exports\<name>\ with a model file and a standalone chat script.
// True for an address like 192.168.1.20 (four numbers from 0 to 255).
bool valid_ipv4(const std::string& ip) {
    std::istringstream ss(ip);
    std::string part;
    int count = 0;
    while (std::getline(ss, part, '.')) {
        if (part.empty() || part.size() > 3) return false;
        for (char c : part) if (!std::isdigit(static_cast<unsigned char>(c))) return false;
        if (std::stoi(part) > 255) return false;
        ++count;
    }
    return count == 4 && ip.back() != '.';
}

bool handle_export_command(const std::string& line) {
    std::string low;
    for (char c : line) low += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low.rfind("/export model", 0) != 0) return false;

    // Optional: "/export model = 192.168.1.20" also writes a local network chat server.
    std::string ip;
    size_t eq = low.find('=');
    if (eq != std::string::npos) {
        // Any name or address after the = starts the Wi-Fi server. A real IPv4 address is used as
        // given; anything else (such as local.ip.server) means: detect this computer's address.
        std::string typed = trim(low.substr(eq + 1));
        ip = valid_ipv4(typed) ? typed : std::string("auto");
    } else if (trim(low) != "/export model") {
        return false;
    }

    long step = 0;
    if (training_running(step) || rl_active()) {
        append_chat("[Stop training or reinforcement learning before exporting.]");
        return true;
    }
    if (!std::filesystem::exists(CKPT)) { append_chat("[No trained model to export yet.]"); return true; }
    if (g_model.name.empty()) { append_chat("[Name the model first (Name model button).]"); return true; }

    std::string title = model_title(g_model);
    std::string cmd = "pythonw engine.pyw export --name " + title + (ip.empty() ? "" : " --ip " + ip);
    if (spawn_hidden(cmd)) {
        std::string msg = "[Exporting " + title + " to Exports\\" + title + ": a model file, your system prompt, "
                          "and a standalone chat script you can run with Python without the lab.";
        if (!ip.empty()) {
            msg += " A Wi-Fi chat server is included too. Run it with python " + title
                 + "_server.py, then anyone on your Wi-Fi can open the address it prints. "
                 + "Limits: one person at a time, 5 messages per minute.";
        }
        append_chat(msg + "]");
    } else {
        append_chat("[Could not start the export. Check that pythonw is on your PATH.]");
    }
    return true;
}

// ---------- Learning from prompts: /learning on|off and /learn now ----------
// Off by default. When on, each message is checked by the engine; good ones join a queue.
bool g_prompt_learning = false;

bool handle_learning_command(const std::string& line) {
    std::string low;
    for (char c : line) low += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    if (low == "/learning on") {
        g_prompt_learning = true;
        append_chat("[Prompt learning is on. Each message is checked; good ones join the learning queue. "
                    "Type /learning off to stop, or /learn now to learn from the queue.]");
        return true;
    }
    if (low == "/learning off") {
        g_prompt_learning = false;
        append_chat("[Prompt learning is off. Messages are no longer checked or queued.]");
        return true;
    }
    if (low == "/learn now") {
        long step = 0;
        if (training_running(step) || rl_active()) { append_chat("[Stop training or reinforcement learning first.]"); return true; }
        if (!std::filesystem::exists(CKPT)) { append_chat("[No trained model yet. Train one first.]"); return true; }
        if (read_file("logs/learn_queue.txt").empty()) { append_chat("[The learning queue is empty.]"); return true; }
        if (spawn_hidden("pythonw engine.pyw learn --block 256 --steps 200")) {
            append_chat("[Learning from the queue. The model is kept only if its validation loss stays about the same.]");
        } else {
            append_chat("[Could not start learning. Check that pythonw is on your PATH.]");
        }
        return true;
    }
    return false;
}

// ---------- Model size: /preset tiny | small | medium ----------
// The size is saved in logs/preset.txt, so it's remembered between runs.
std::string g_preset = "medium";
const std::string PRESET_FILE = "logs/preset.txt";

bool valid_preset(const std::string& p) {
    return p == "tiny" || p == "small" || p == "medium" || p == "high" || p == "higher"
        || p == "heavy" || p == "extreme";
}

// Asks the engine which sizes fit this card, shows the list in the chat,
// and returns the largest size that fits.
std::string recommend_preset() {
    std::filesystem::remove("logs/recommend.txt");
    run_hidden("python engine.pyw recommend --out logs/recommend.txt", nullptr, 60000);
    std::string text = read_file("logs/recommend.txt");
    if (text.empty()) {
        append_chat("[Could not check what fits this card. Is the engine set up?]");
        return g_preset;
    }
    std::string rec = g_preset;
    std::string list;
    std::istringstream ss(text);
    std::string line;
    while (std::getline(ss, line)) {
        line = trim(line);
        if (line.rfind("recommended=", 0) == 0) rec = trim(line.substr(12));
        else if (!line.empty()) list += line + "\n";
    }
    append_chat("[What fits this card:\n" + list + "Recommended: " + rec + "]");
    return rec;
}

void load_preset() {
    std::string p = trim(read_file(PRESET_FILE));
    if (valid_preset(p)) g_preset = p;
}

bool handle_preset_command(const std::string& line) {
    std::string low;
    for (char c : line) low += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    auto words = split_words(low);
    if (words.empty() || words[0] != "/preset") return false;

    if (words.size() == 1) {
        append_chat("[Model size is " + g_preset + ". Use /preset tiny, /preset small, or /preset medium to change it.]");
        return true;
    }
    std::string want = words[1];
    if (want == "auto") {
        long step2 = 0;
        if (training_running(step2) || rl_active()) {
            append_chat("[Stop training or reinforcement learning before changing the model size.]");
            return true;
        }
        want = recommend_preset();
    }
    if (!valid_preset(want)) {
        append_chat("[Usage: /preset tiny | small | medium | high | higher | heavy | extreme | auto]");
        return true;
    }
    if (want == "heavy" || want == "extreme") {
        append_chat("[" + want + " is too big to train on this card, so Train will refuse it. "
                    "Use /preset auto to see what fits.]");
    }
    long step = 0;
    if (training_running(step) || rl_active()) {
        append_chat("[Stop training or reinforcement learning before changing the model size.]");
        return true;
    }
    if (want == g_preset) {
        append_chat("[Model size is already " + want + ".]");
        return true;
    }

    g_preset = want;
    {
        std::ofstream f(PRESET_FILE, std::ios::binary | std::ios::trunc);
        f << want;
    }
    std::filesystem::remove(ESTIMATE);   // the hardware is measured again for the new size

    std::string msg = "[Model size set to " + want + ".";
    if (std::filesystem::exists(CKPT))
        msg += " Your saved model is a different size, so Resume, reinforcement learning and "
               "regular training will not load it. Export it first to keep it. The next Train starts a new model.";
    else
        msg += " The next Train uses this size.";
    append_chat(msg + "]");
    return true;
}

// ---------- Diagnostics: /run -- diagnostics ----------
// Runs the engine's diagnose command in the background, then posts the report to the chat.
bool g_diag_busy = false;

DWORD WINAPI diag_thread(LPVOID) {
    std::filesystem::remove("logs/diagnostics.txt");
    run_hidden("python engine.pyw diagnose --block 256", nullptr, 300000);
    std::string report = read_file("logs/diagnostics.txt");
    if (report.empty()) report = "[Diagnostics could not run. See logs\\engine.log.]";
    PostMessageA(g_main, WM_APP_DIAG, 0, reinterpret_cast<LPARAM>(new std::string(report)));
    return 0;
}

bool handle_diagnostics_command(const std::string& line) {
    std::string low;
    for (char c : line) low += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low.rfind("/run", 0) != 0 || low.find("diagnostic") == std::string::npos) return false;

    long step = 0;
    if (training_running(step) || rl_active()) {
        append_chat("[Stop training or reinforcement learning before running diagnostics.]");
        return true;
    }
    if (!std::filesystem::exists(CKPT)) {
        append_chat("[No trained model to diagnose yet. Train a model first.]");
        return true;
    }
    if (g_diag_busy) {
        append_chat("[Diagnostics are already running.]");
        return true;
    }
    g_diag_busy = true;
    append_chat("[Running diagnostics on the model. This takes about a minute.]");
    HANDLE th = CreateThread(nullptr, 0, diag_thread, nullptr, 0, nullptr);
    if (th) {
        CloseHandle(th);
    } else {
        g_diag_busy = false;
        append_chat("[Could not start diagnostics.]");
    }
    return true;
}

// ---------- Calculator: exact math on the CPU, no GPU memory ----------
// Handles arithmetic with + - * / ^ and brackets, sqrt(), abs(), pi, percentages ("15% of 240"),
// and linear equations with one unknown x (for example "2x + 3 = 7").
std::string fmt_num(double v) {
    if (std::fabs(v - std::round(v)) < 1e-9 && std::fabs(v) < 1e15) {
        return std::to_string(static_cast<long long>(std::llround(v)));
    }
    std::ostringstream s;
    s << std::setprecision(10) << v;
    return s.str();
}

struct MathParser {
    std::string s;
    size_t p = 0;
    bool ok = true;
    double xval = 0;

    MathParser(std::string str, double x) : s(std::move(str)), xval(x) {}

    void ws() { while (p < s.size() && s[p] == ' ') ++p; }
    bool eat(char c) {
        ws();
        if (p < s.size() && s[p] == c) { ++p; return true; }
        return false;
    }
    bool at_end() { ws(); return p == s.size(); }

    double expr() {
        double v = term();
        for (;;) {
            if (eat('+')) v += term();
            else if (eat('-')) v -= term();
            else return v;
        }
    }
    double term() {
        double v = power();
        for (;;) {
            ws();
            if (eat('*')) {
                v *= power();
            } else if (eat('/')) {
                double d = power();
                if (d == 0) { ok = false; return 0; }
                v /= d;
            } else if (p < s.size() && (std::isalpha(static_cast<unsigned char>(s[p])) || s[p] == '(')) {
                v *= power();   // implicit multiplication, as in 2x or 3(4+1)
            } else {
                return v;
            }
        }
    }
    double power() {
        double b = unary();
        if (eat('^')) return std::pow(b, power());
        return b;
    }
    double unary() {
        if (eat('-')) return -unary();
        if (eat('+')) return unary();
        return primary();
    }
    double primary() {
        ws();
        if (eat('(')) {
            double v = expr();
            if (!eat(')')) ok = false;
            return v;
        }
        if (p < s.size() && (std::isdigit(static_cast<unsigned char>(s[p])) || s[p] == '.')) {
            size_t st = p;
            while (p < s.size() && (std::isdigit(static_cast<unsigned char>(s[p])) || s[p] == '.')) ++p;
            return std::strtod(s.substr(st, p - st).c_str(), nullptr);
        }
        if (p < s.size() && std::isalpha(static_cast<unsigned char>(s[p]))) {
            size_t st = p;
            while (p < s.size() && std::isalpha(static_cast<unsigned char>(s[p]))) ++p;
            std::string w = s.substr(st, p - st);
            if (w == "x") return xval;
            if (w == "pi") return 3.14159265358979323846;
            if (w == "sqrt" || w == "abs") {
                if (!eat('(')) { ok = false; return 0; }
                double v = expr();
                if (!eat(')')) ok = false;
                if (w == "sqrt") {
                    if (v < 0) { ok = false; return 0; }
                    return std::sqrt(v);
                }
                return std::fabs(v);
            }
        }
        ok = false;
        return 0;
    }
};

// Evaluates one side of an equation with x set to the given value.
bool eval_side(const std::string& side, double x, double& out) {
    MathParser mp(side, x);
    out = mp.expr();
    return mp.ok && mp.at_end();
}

// Tries to solve the message as a math problem. Returns true and the answer if it can.
bool try_math(const std::string& msg, std::string& out) {
    std::string s;
    for (char c : msg) s += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    s = trim(s);

    const char* leads[] = {"what is ", "what's ", "whats ", "calculate ", "compute ",
                           "solve ", "evaluate ", "how much is "};
    for (const char* l : leads) {
        if (s.rfind(l, 0) == 0) { s = trim(s.substr(std::strlen(l))); break; }
    }
    while (!s.empty() && (s.back() == '?' || s.back() == '.' || s.back() == '=')) s.pop_back();
    s = trim(s);
    if (s.empty()) return false;

    bool has_digit = std::any_of(s.begin(), s.end(),
                                 [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; });
    if (!has_digit) return false;

    // Percentages: "15% of 240"
    size_t pct = s.find("% of ");
    if (pct != std::string::npos) {
        MathParser pa(s.substr(0, pct), 0), pb(s.substr(pct + 5), 0);
        double a = pa.expr(), b = pb.expr();
        if (pa.ok && pa.at_end() && pb.ok && pb.at_end()) {
            out = fmt_num(a) + "% of " + fmt_num(b) + " = " + fmt_num(a / 100.0 * b);
            return true;
        }
        return false;
    }

    bool is_math = s.find_first_of("+-*/^()=") != std::string::npos
                || s.find("sqrt") != std::string::npos || s.find("abs") != std::string::npos;
    if (!is_math) return false;

    // Equations: "2x + 3 = 7" solves for x, "2 + 2 = 4" checks the statement.
    size_t eq = s.find('=');
    if (eq != std::string::npos) {
        std::string L = trim(s.substr(0, eq));
        std::string R = trim(s.substr(eq + 1));
        bool has_x = L.find('x') != std::string::npos || R.find('x') != std::string::npos;
        if (!has_x) {
            double lv = 0, rv = 0;
            if (!eval_side(L, 0, lv) || !eval_side(R, 0, rv)) return false;
            out = fmt_num(lv) + " = " + fmt_num(rv) + " is " + (std::fabs(lv - rv) < 1e-9 ? "true" : "false");
            return true;
        }
        double f0 = 0, f1 = 0, g0 = 0, g1 = 0;
        if (!eval_side(L, 0, f0) || !eval_side(R, 0, g0) || !eval_side(L, 1, f1) || !eval_side(R, 1, g1))
            return false;
        // L - R is a straight line a*x + b, so its root is -b/a.
        double a = (f1 - g1) - (f0 - g0);
        double b = f0 - g0;
        if (std::fabs(a) < 1e-12) { out = "this equation has no single solution"; return true; }
        out = "x = " + fmt_num(-b / a);
        return true;
    }

    MathParser mp(s, 0);
    double v = mp.expr();
    if (!mp.ok || !mp.at_end() || s.find('x') != std::string::npos) return false;
    out = s + " = " + fmt_num(v);
    return true;
}

// "/run -- overtraining": reinforcement learning with nearly all VRAM and all CPU threads.
// Leaves about 0.2 GB of VRAM free. The same validation and grammar checks decide what is kept.
bool handle_overtrain_command(const std::string& line) {
    std::string low;
    for (char c : line) low += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low.rfind("/run", 0) != 0 || low.find("overtrain") == std::string::npos) return false;

    long step = 0;
    if (training_running(step) || rl_active()) {
        append_chat("[Stop training or reinforcement learning before starting overtraining.]");
        return true;
    }
    if (!std::filesystem::exists(CKPT)) {
        append_chat("[No trained model yet. Train one first.]");
        return true;
    }

    std::filesystem::remove(STOP_FILE);
    g_target_steps = 600;
    // The cmd prefix sets an allocator option that reduces fragmentation, so more of the VRAM is usable.
    if (spawn_hidden("set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && pythonw engine.pyw improve "
                     "--max --round-steps 600 --block 256")) {
        append_chat("[Overtraining started. It uses nearly all VRAM, leaves about 0.2 GB free, and runs "
                    "every CPU thread. Expect the laptop to get hot and fans to run loud. Rounds are kept "
                    "only if validation and grammar improve. Stop with /activate reinforcement learning -- F.]");
        g_status = "Overtraining running.";
    } else {
        append_chat("[Could not start overtraining. Check that pythonw is on your PATH.]");
    }
    return true;
}

// ---------- Model type: "/AI-type = coding model" or "/AI-type = language model" ----------
// Language model is the default. The choice is saved in logs/ai_type.txt.
const std::string AI_TYPE_FILE = "logs/ai_type.txt";

std::string current_ai_type() {
    std::ifstream f(AI_TYPE_FILE);
    std::string s;
    std::getline(f, s);
    s = trim(s);
    return s == "coding model" ? s : std::string("language model");
}

bool handle_ai_type_command(const std::string& line) {
    std::string low;
    for (char c : line) low += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    std::string t = trim(low);
    if (t.rfind("/ai-type", 0) != 0) return false;

    size_t eq = t.find('=');
    if (eq == std::string::npos) {
        append_chat("[Model type is " + current_ai_type() + ". To change it type /AI-type = coding model "
                    "or /AI-type = language model.]");
        return true;
    }
    std::string want = trim(t.substr(eq + 1));
    if (want != "coding model" && want != "language model") {
        append_chat("[Choose one: /AI-type = coding model   or   /AI-type = language model]");
        return true;
    }
    long step = 0;
    if (training_running(step) || rl_active()) {
        append_chat("[Stop training or reinforcement learning before changing the model type.]");
        return true;
    }
    std::filesystem::create_directories("logs");
    std::ofstream out(AI_TYPE_FILE);
    out << want << "\n";
    if (want == "coding model") {
        append_chat("[Model type set to coding model. Languages: C++, Python, C#, C, JavaScript, CSS, HTML, "
                    "PHP, Go, Java, Rust, SQL, Bash/Shell, TypeScript.]");
    } else {
        append_chat("[Model type set to language model.]");
    }
    return true;
}

// ---------- "/Grab model = <exported model name>" ----------
// Exports the current model, then loads the named exported model's weights as the working model.
// The backup of the previous working checkpoint is kept as checkpoints\before_grab.pt.
bool handle_grab_command(const std::string& line) {
    std::string low;
    for (char c : line) low += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (trim(low).rfind("/grab model", 0) != 0) return false;

    size_t eq = line.find('=');
    std::string name = eq == std::string::npos ? std::string() : trim(line.substr(eq + 1));
    if (name.empty()) {
        append_chat("[Usage: /Grab model = <exported model name>   (for example /Grab model = Onyx-2.0-Chat)]");
        return true;
    }
    long step = 0;
    if (training_running(step) || rl_active()) {
        append_chat("[Stop training or reinforcement learning before grabbing a model.]");
        return true;
    }
    std::string source = "Exports\\" + name + "\\model.pt";
    if (!std::filesystem::exists(source)) {
        append_chat("[No exported model named " + name + " was found in Exports. Export it first with /export model.]");
        return true;
    }
    if (g_model.name.empty() || !std::filesystem::exists(CKPT)) {
        append_chat("[Train and name the current model first, then grab another one.]");
        return true;
    }

    // Export the current model so nothing is lost.
    std::string current = model_title(g_model);
    append_chat("[Exporting the current model " + current + " before grabbing " + name + "...]");
    if (!run_hidden("pythonw engine.pyw export --name " + current, nullptr, 300000)) {
        append_chat("[Could not export the current model, so nothing was changed.]");
        return true;
    }

    std::error_code ec;
    std::filesystem::copy_file(CKPT, "checkpoints\\before_grab.pt", std::filesystem::copy_options::overwrite_existing, ec);
    std::filesystem::copy_file(source, CKPT, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) {
        append_chat("[Grab failed: " + ec.message() + ". The previous model is saved as checkpoints\\before_grab.pt.]");
        return true;
    }
    append_chat("[Grabbed " + name + ". The previous model is saved as checkpoints\\before_grab.pt. "
                "Chat uses the grabbed weights now. Training continues from them without optimizer state, so "
                "the first few hundred steps may move the loss a little.]");
    return true;
}

// "/help": opens the website, which is built into ailab.exe as resource 2 (index.html).
bool handle_help_command(const std::string& line) {
    std::string low;
    for (char c : line) low += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (trim(low) != "/help") return false;

    HRSRC res = FindResourceA(nullptr, MAKEINTRESOURCEA(2), RT_RCDATA);
    if (!res) {
        append_chat("[The help page is not built into this copy of the app.]");
        return true;
    }
    HGLOBAL handle = LoadResource(nullptr, res);
    const void* data = LockResource(handle);
    DWORD size = SizeofResource(nullptr, res);
    if (!data || size == 0) {
        append_chat("[Could not read the help page.]");
        return true;
    }

    std::filesystem::create_directories("logs");
    {
        std::ofstream f("logs\\help.html", std::ios::binary | std::ios::trunc);
        f.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    }
    char full[MAX_PATH];
    GetFullPathNameA("logs\\help.html", MAX_PATH, full, nullptr);
    ShellExecuteA(nullptr, "open", full, nullptr, nullptr, SW_SHOWNORMAL);
    append_chat("[Opening the help page in your browser.]");
    return true;
}

void send_chat() {
    // Pressing Send during typing skips to the end of the current reply.
    if (g_typing) finish_typing();
    if (g_chat_busy) return;

    char buf[4096] = {0};
    GetWindowTextA(g_input, buf, sizeof buf);
    std::string line = trim(buf);
    if (line.empty()) return;
    if (handle_rl_command(line) || handle_export_command(line) || handle_learning_command(line)
        || handle_preset_command(line) || handle_temp_command(line)
        || handle_diagnostics_command(line) || handle_help_command(line)
        || handle_overtrain_command(line)
        || handle_ai_type_command(line) || handle_grab_command(line)) {
        SetWindowTextA(g_input, "");
        return;
    }

    SystemPrompt sp = load_system();
    SetWindowTextA(g_input, "");
    append_chat(sp.human_name + ": " + line);

    // Math the calculator can solve is answered directly, without using the model.
    std::string math_answer;
    if (try_math(line, math_answer)) {
        append_chat("[Calculator] " + math_answer);
        g_status = "Calculator answered.";
        return;
    }

    bool running = false;
    EnterCriticalSection(&g_lock);
    running = g_train_status.running;
    LeaveCriticalSection(&g_lock);

    if (running) {
        append_chat("[Training is running. Stop it before chatting.]");
        return;
    }
    if (!std::filesystem::exists(CKPT)) {
        append_chat("[No trained model yet. Click Train first.]");
        return;
    }

    g_reply_temp = g_temp_auto ? pick_temperature(line) : g_temp_manual;
    g_judge_this = g_prompt_learning;
    if (g_judge_this) {
        std::ofstream jf("logs/judge_in.txt", std::ios::binary | std::ios::trunc);
        jf << line;
    }
    std::filesystem::remove("logs/judge_out.json");

    g_pending_sp = sp;
    std::string prompt = render_system(sp) + "\n" + sp.human_name + ": " + line + "\n"
                       + sp.ai_name + ": ";
    g_prompt_tokens = static_cast<int>(prompt.size());
    {
        std::ofstream f(CHAT_PROMPT, std::ios::binary);
        f << prompt;
    }
    std::filesystem::remove(CHAT_OUT);

    g_chat_busy = true;
    enable_chat(false);
    HANDLE th = CreateThread(nullptr, 0, chat_thread, nullptr, 0, nullptr);
    if (th) {
        CloseHandle(th);
    } else {
        g_chat_busy = false;
        enable_chat(true);
        append_chat("[Could not start the chat process.]");
    }
}

// Enter sends. Escape and F11 are passed up to the main window.
LRESULT CALLBACK InputProc(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_KEYDOWN) {
        if (w == VK_RETURN) { PostMessageA(g_main, WM_COMMAND, ID_SEND, 0); return 0; }
        if (w == VK_F11)    { PostMessageA(g_main, WM_COMMAND, ID_FULLSCREEN, 0); return 0; }
        if (w == VK_ESCAPE) { PostMessageA(g_main, WM_COMMAND, ID_EXIT_FULL, 0); return 0; }
    }
    if (m == WM_CHAR && w == VK_RETURN) return 0;
    return CallWindowProcA(g_old_input, h, m, w, l);
}

LRESULT CALLBACK LogProc(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_KEYDOWN) {
        if (w == VK_F11)    { PostMessageA(g_main, WM_COMMAND, ID_FULLSCREEN, 0); return 0; }
        if (w == VK_ESCAPE) { PostMessageA(g_main, WM_COMMAND, ID_EXIT_FULL, 0); return 0; }
    }
    return CallWindowProcA(g_old_log, h, m, w, l);
}

// ---------- Fullscreen (F11) ----------
void toggle_fullscreen() {
    if (!g_fullscreen) {
        g_prev_style = GetWindowLongA(g_main, GWL_STYLE);
        g_prev_place.length = sizeof g_prev_place;
        GetWindowPlacement(g_main, &g_prev_place);

        MONITORINFO mi{};
        mi.cbSize = sizeof mi;
        GetMonitorInfoA(MonitorFromWindow(g_main, MONITOR_DEFAULTTOPRIMARY), &mi);

        SetWindowLongA(g_main, GWL_STYLE, g_prev_style & ~static_cast<LONG>(WS_OVERLAPPEDWINDOW));
        SetWindowPos(g_main, HWND_TOP,
                     mi.rcMonitor.left, mi.rcMonitor.top,
                     mi.rcMonitor.right - mi.rcMonitor.left,
                     mi.rcMonitor.bottom - mi.rcMonitor.top,
                     SWP_FRAMECHANGED | SWP_NOOWNERZORDER);
        g_fullscreen = true;
    } else {
        SetWindowLongA(g_main, GWL_STYLE, g_prev_style);
        SetWindowPlacement(g_main, &g_prev_place);
        SetWindowPos(g_main, nullptr, 0, 0, 0, 0,
                     SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED);
        g_fullscreen = false;
    }
}

// ---------- Text to speech ----------
// Uses Windows' built-in speech (System.Speech) through a small PowerShell script.
// Nothing extra needs to be installed, and one utterance plays at a time.
const std::string SPEECH_FILE = "logs/speech.txt";
const std::string SPEAK_SCRIPT_FILE = "logs/speak.ps1";
std::mutex g_speech_mutex;
std::condition_variable g_speech_cv;
std::deque<std::string> g_speech_queue;
std::atomic<bool> g_voice_on{true};
HWND g_voice = nullptr;
int g_last_decile = -1;              // last 10% milestone that was spoken
bool g_prev_running_speech = false;  // was training running at the last tick

const char* SPEAK_PS1 = R"PS(
Add-Type -AssemblyName System.Speech
$text = Get-Content -Raw -Encoding UTF8 'logs\speech.txt'
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voice.Rate = 0
$voice.Speak($text)
$voice.Dispose()
)PS";

void write_speak_script() {
    std::ofstream f(SPEAK_SCRIPT_FILE, std::ios::binary | std::ios::trunc);
    f << SPEAK_PS1;
}

// Speaks the queued messages one after another.
DWORD WINAPI speech_thread(LPVOID) {
    for (;;) {
        std::string text;
        {
            std::unique_lock<std::mutex> lk(g_speech_mutex);
            g_speech_cv.wait(lk, [] { return !g_speech_queue.empty(); });
            text = std::move(g_speech_queue.front());
            g_speech_queue.pop_front();
        }
        {
            std::ofstream f(SPEECH_FILE, std::ios::binary | std::ios::trunc);
            f << text;
        }
        run_hidden("powershell -NoProfile -ExecutionPolicy Bypass -File " + SPEAK_SCRIPT_FILE,
                   nullptr, 120000);
    }
    return 0;
}

// Adds a status message to the end of the speech queue.
void speak(const std::string& text) {
    if (!g_voice_on || text.empty()) return;
    std::lock_guard<std::mutex> lk(g_speech_mutex);
    if (g_speech_queue.size() >= 8) g_speech_queue.pop_front();   // keep the queue short
    g_speech_queue.push_back(text);
    g_speech_cv.notify_one();
}

// Replaces anything waiting to be spoken (used for AI replies).
void speak_now(const std::string& text) {
    if (!g_voice_on || text.empty()) return;
    std::lock_guard<std::mutex> lk(g_speech_mutex);
    g_speech_queue.clear();
    g_speech_queue.push_back(text);
    g_speech_cv.notify_one();
}

void toggle_voice() {
    g_voice_on = !g_voice_on;
    SetWindowTextA(g_voice, g_voice_on ? "Voice on" : "Voice off");
    if (g_voice_on) {
        speak_now("Voice on.");
    } else {
        std::lock_guard<std::mutex> lk(g_speech_mutex);
        g_speech_queue.clear();
    }
}

// ---------- Training controls ----------
long parse_steps(const std::string& args) {
    auto w = split_words(args);
    for (size_t i = 0; i + 1 < w.size(); ++i)
        if (w[i] == "--steps") return std::atol(w[i + 1].c_str());
    return 5000;
}

bool is_running() {
    bool running = false;
    EnterCriticalSection(&g_lock);
    running = g_train_status.running;
    LeaveCriticalSection(&g_lock);
    return running;
}

// ---------- Training plan: measure the hardware, then let the user choose the length ----------
struct PlanEst {
    bool ok = false;
    long long batch = 0, block = 256;
    double sec_per_step = 0;
    long long train_tokens = 0;
    long long steps_fast = 0, steps_bal = 0, steps_thor = 0;
};

PlanEst read_estimate() {
    PlanEst e;
    std::istringstream ss(read_file(ESTIMATE));
    std::string line;
    while (std::getline(ss, line)) {
        line = trim(line);
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = trim(line.substr(0, eq));
        std::string v = trim(line.substr(eq + 1));
        if (k == "batch")                e.batch = std::atoll(v.c_str());
        else if (k == "block")           e.block = std::atoll(v.c_str());
        else if (k == "sec_per_step")    e.sec_per_step = std::atof(v.c_str());
        else if (k == "train_tokens")    e.train_tokens = std::atoll(v.c_str());
        else if (k == "steps_faster")    e.steps_fast = std::atoll(v.c_str());
        else if (k == "steps_balanced")  e.steps_bal = std::atoll(v.c_str());
        else if (k == "steps_thorough")  e.steps_thor = std::atoll(v.c_str());
    }
    e.ok = e.batch > 0 && e.sec_per_step > 0 && e.steps_bal > 0;
    return e;
}

// "45 sec", "12 min", "2 h 05 min"
std::string fmt_duration(double sec) {
    if (sec < 60) return fmt(sec, 0) + " sec";
    if (sec < 3600) return fmt(sec / 60, 0) + " min";
    long long total_min = std::llround(sec / 60);
    return std::to_string(total_min / 60) + " h " + std::to_string(total_min % 60) + " min";
}

// Runs the engine's plan command in the background, then tells the window it is done.
DWORD WINAPI plan_thread(LPVOID) {
    std::filesystem::remove(ESTIMATE);
    run_hidden("python engine.pyw plan --preset " + g_preset + " --block 256", nullptr, 600000);
    bool ok = std::filesystem::exists(ESTIMATE);
    PostMessageA(g_main, WM_APP_PLAN_DONE, ok ? 1 : 0, 0);
    return 0;
}

struct PlanDlg {
    PlanEst est;
    HWND edit = nullptr, est_label = nullptr;
    long long chosen = 0;
    bool ok = false, done = false;
};

void update_plan_label(PlanDlg* st) {
    char buf[32] = {0};
    GetWindowTextA(st->edit, buf, sizeof buf);
    long long steps = std::atoll(buf);
    std::string msg;
    if (steps <= 0) {
        msg = "Enter a number of steps.";
    } else {
        double sec = steps * st->est.sec_per_step * 1.03;   // 3% extra for evaluation passes
        double tokens_m = steps * static_cast<double>(st->est.batch * st->est.block) / 1e6;
        msg = "Estimated time: " + fmt_duration(sec)
            + "      Tokens shown to the model: " + fmt(tokens_m, 1) + " M";
    }
    SetWindowTextA(st->est_label, msg.c_str());
}

LRESULT CALLBACK PlanDlgProc(HWND h, UINT m, WPARAM w, LPARAM l) {
    PlanDlg* st = reinterpret_cast<PlanDlg*>(GetWindowLongPtrA(h, GWLP_USERDATA));
    switch (m) {
    case WM_CREATE: {
        auto* cs = reinterpret_cast<CREATESTRUCTA*>(l);
        st = static_cast<PlanDlg*>(cs->lpCreateParams);
        SetWindowLongPtrA(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(st));
        auto font = [](HWND c) {
            SendMessageA(c, WM_SETFONT, reinterpret_cast<WPARAM>(g_font_ui), TRUE);
            return c;
        };

        std::string info = "Batch size " + std::to_string(st->est.batch)
                         + "    " + fmt(st->est.sec_per_step, 3) + " s per step"
                         + "    data " + fmt(st->est.train_tokens / 1e6, 1) + " M tokens";
        font(CreateWindowA("STATIC", "Recommended training plan", WS_CHILD | WS_VISIBLE,
                           18, 14, 420, 22, h, nullptr, g_inst, nullptr));
        font(CreateWindowA("STATIC", info.c_str(), WS_CHILD | WS_VISIBLE,
                           18, 42, 430, 22, h, nullptr, g_inst, nullptr));
        font(CreateWindowA("BUTTON", "Faster", WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON,
                           18, 80, 130, 30, h, mid(300), g_inst, nullptr));
        font(CreateWindowA("BUTTON", "Balanced (recommended)", WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON,
                           158, 80, 170, 30, h, mid(301), g_inst, nullptr));
        font(CreateWindowA("BUTTON", "Thorough", WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON,
                           338, 80, 110, 30, h, mid(302), g_inst, nullptr));
        font(CreateWindowA("STATIC", "Steps:", WS_CHILD | WS_VISIBLE,
                           18, 134, 60, 22, h, nullptr, g_inst, nullptr));
        st->edit = font(CreateWindowA("EDIT", "", WS_CHILD | WS_VISIBLE | WS_BORDER | WS_TABSTOP | ES_NUMBER,
                                      84, 130, 150, 26, h, mid(310), g_inst, nullptr));
        st->est_label = font(CreateWindowA("STATIC", "", WS_CHILD | WS_VISIBLE,
                                           18, 172, 430, 22, h, nullptr, g_inst, nullptr));
        font(CreateWindowA("BUTTON", "Start training", WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_DEFPUSHBUTTON,
                           240, 220, 120, 30, h, mid(IDOK), g_inst, nullptr));
        font(CreateWindowA("BUTTON", "Cancel", WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                           368, 220, 80, 30, h, mid(IDCANCEL), g_inst, nullptr));

        // Start on the balanced plan. The EN_CHANGE message updates the estimate.
        SetWindowTextA(st->edit, std::to_string(st->est.steps_bal).c_str());
        update_plan_label(st);
        return 0;
    }
    case WM_COMMAND: {
        if (!st) break;
        int id = LOWORD(w), code = HIWORD(w);
        if (code == BN_CLICKED && (id == 300 || id == 301 || id == 302)) {
            long long s = id == 300 ? st->est.steps_fast : (id == 301 ? st->est.steps_bal : st->est.steps_thor);
            SetWindowTextA(st->edit, std::to_string(s).c_str());
            return 0;
        }
        if (code == EN_CHANGE && id == 310) {
            update_plan_label(st);
            return 0;
        }
        if (id == IDOK) {
            char buf[32] = {0};
            GetWindowTextA(st->edit, buf, sizeof buf);
            long long s = std::atoll(buf);
            if (s < 100 || s > 2000000) {
                MessageBoxA(h, "Enter between 100 and 2,000,000 steps.", "Training plan", MB_OK | MB_ICONWARNING);
                return 0;
            }
            st->chosen = s;
            st->ok = true;
            DestroyWindow(h);
            return 0;
        }
        if (id == IDCANCEL) {
            DestroyWindow(h);
            return 0;
        }
        break;
    }
    case WM_CLOSE:
        DestroyWindow(h);
        return 0;
    case WM_DESTROY:
        if (st) st->done = true;
        return 0;
    }
    return DefWindowProcA(h, m, w, l);
}

// Shows the plan dialog and waits. Returns true and the chosen step count if the user started training.
bool ask_plan(const PlanEst& est, long long& steps_out) {
    static bool registered = false;
    if (!registered) {
        WNDCLASSA wc{};
        wc.lpfnWndProc = PlanDlgProc;
        wc.hInstance = g_inst;
        wc.lpszClassName = "AILPlanDlg";
        wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_BTNFACE + 1);
        wc.hCursor = LoadCursorA(nullptr, IDC_ARROW);
        RegisterClassA(&wc);
        registered = true;
    }

    PlanDlg st;
    st.est = est;
    RECT r;
    GetWindowRect(g_main, &r);
    EnableWindow(g_main, FALSE);
    HWND dlg = CreateWindowExA(WS_EX_DLGMODALFRAME, "AILPlanDlg", "Training plan",
                               WS_POPUP | WS_CAPTION | WS_SYSMENU,
                               r.left + 80, r.top + 80, 480, 310,
                               g_main, nullptr, g_inst, &st);
    if (!dlg) {
        EnableWindow(g_main, TRUE);
        return false;
    }
    ShowWindow(dlg, SW_SHOW);

    MSG msg;
    while (!st.done && GetMessageA(&msg, nullptr, 0, 0) > 0) {
        if (!IsDialogMessageA(dlg, &msg)) {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
    }

    EnableWindow(g_main, TRUE);
    SetForegroundWindow(g_main);
    if (st.ok) steps_out = st.chosen;
    return st.ok;
}

// ---------- Training status helpers ----------
// The step count the engine planned for this run (0 if no plan yet).
long read_plan_steps() {
    std::istringstream ss(read_file(PLAN));
    std::string line;
    while (std::getline(ss, line)) {
        line = trim(line);
        if (line.rfind("steps=", 0) == 0) return std::atol(line.c_str() + 6);
    }
    return 0;
}

void start_training() {
    if (is_running()) { g_status = "Training is already running."; return; }

    if (g_model.name.empty() && !ask_model_info(g_model)) {
        g_status = "Training cancelled.";
        return;
    }
    if (std::filesystem::exists(CKPT) &&
        MessageBoxA(g_main,
                    "Starting a new training run will replace the current model checkpoint.\n\n"
                    "Continue?",
                    "Train model", MB_YESNO | MB_ICONQUESTION) != IDYES) {
        g_status = "Training cancelled.";
        return;
    }

    {
        std::ofstream f(METRICS, std::ios::binary | std::ios::trunc);  // start a fresh log
    }
    std::filesystem::remove(STOP_FILE);
    std::filesystem::remove(PLAN);
    g_target_steps = 0;   // filled in from the plan once the engine writes it

    g_plan_busy = true;
    g_status = "Measuring your hardware...";
    HANDLE th = CreateThread(nullptr, 0, plan_thread, nullptr, 0, nullptr);
    if (th) {
        CloseHandle(th);
    } else {
        g_plan_busy = false;
        g_status = "Could not start the hardware measurement.";
    }
}

void stop_training() {
    if (!is_running()) { g_status = "Nothing is training."; return; }
    {
        std::ofstream f(STOP_FILE);
        f << "stop";
    }
    g_status = "Stopping after the current step...";
    speak(g_status);
}

// RAM budget: PREP_RAM_GB, but never more than 80% of what is free right now.
unsigned long long prep_budget_bytes() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    GlobalMemoryStatusEx(&ms);
    unsigned long long want = static_cast<unsigned long long>(PREP_RAM_GB * 1073741824.0);
    unsigned long long safe = static_cast<unsigned long long>(ms.ullAvailPhys * 0.40);
    return std::min(want, safe);
}

// Runs on a worker thread. Reads input.txt in chunks and writes uint16 tokens (one per byte).
// Each chunk costs 3 bytes of RAM per input byte: 1 for the raw chunk, 2 for the tokens.
// Chooses the chunk size from the RAM that is free right now.
// Each chunk costs 3 bytes of RAM per byte of text (1 raw, 2 for tokens).
size_t prep_chunk_now() {
    const unsigned long long MIN_CHUNK = 1ull << 20;     // 1 MB
    const unsigned long long MAX_CHUNK = 256ull << 20;   // 256 MB
    unsigned long long chunk = prep_budget_bytes() / 3;
    return static_cast<size_t>(std::max(MIN_CHUNK, std::min(chunk, MAX_CHUNK)));
}

// Runs on a worker thread. Reads input.txt in chunks and writes uint16 tokens (one per byte).
// Before every chunk it checks free RAM again and resizes its buffers to match, so the prep
// uses more memory when RAM frees up and less when other programs need it.
DWORD WINAPI prep_thread(LPVOID) {
    std::string result;
    try {
        std::ifstream in(DATA_TXT, std::ios::binary);
        unsigned long long total = std::filesystem::file_size(DATA_TXT);
        if (!in || total == 0) {
            result = "Put a text file at data\\input.txt first.";
        } else {
            std::vector<char> raw;
            std::vector<uint16_t> tok;
            size_t chunk = 0;
            size_t peak_chunk = 0;
            std::ofstream out(DATA_BIN, std::ios::binary | std::ios::trunc);
            unsigned long long done = 0;
            g_prep_progress = 0.0;

            while (in) {
                size_t want = prep_chunk_now();
                if (want != chunk) {
                    raw.clear(); raw.shrink_to_fit();     // release the old buffers first
                    tok.clear(); tok.shrink_to_fit();
                    try {
                        raw.resize(want);
                        tok.resize(want);
                        chunk = want;
                    } catch (const std::bad_alloc&) {
                        raw.clear(); raw.shrink_to_fit();
                        tok.clear(); tok.shrink_to_fit();
                        chunk = 1u << 20;                 // could not get that much: use the smallest
                        raw.resize(chunk);
                        tok.resize(chunk);
                    }
                    peak_chunk = std::max(peak_chunk, chunk);
                }

                in.read(raw.data(), static_cast<std::streamsize>(chunk));
                std::streamsize got = in.gcount();
                if (got <= 0) break;
                for (std::streamsize i = 0; i < got; ++i)
                    tok[i] = static_cast<unsigned char>(raw[i]);
                out.write(reinterpret_cast<const char*>(tok.data()),
                          got * static_cast<std::streamsize>(sizeof(uint16_t)));
                done += static_cast<unsigned long long>(got);
                g_prep_progress = 100.0 * static_cast<double>(done) / static_cast<double>(total);
                g_prep_ram_mb = static_cast<double>(chunk) * 3 / 1048576.0;
            }
            out.close();
            result = "Prepared " + std::to_string(done) + " tokens from input.txt (RAM used peaked at "
                   + fmt(static_cast<double>(peak_chunk) * 3 / 1073741824.0, 2)
                   + " GB, adjusted as free RAM changed).";
        }
    } catch (const std::exception& e) {
        result = std::string("Data prep failed: ") + e.what();
    }
    PostMessageA(g_main, WM_APP_PREP_DONE, 0, reinterpret_cast<LPARAM>(new std::string(result)));
    return 0;
}

void prep_data() {
    if (is_running()) { g_status = "Stop training before preparing data."; return; }
    if (g_prep_busy) return;
    if (!std::filesystem::exists(DATA_TXT)) { g_status = "Put a text file at data\\input.txt first."; return; }

    g_prep_busy = true;
    g_prep_progress = 0.0;
    HANDLE th = CreateThread(nullptr, 0, prep_thread, nullptr, 0, nullptr);
    if (!th) {
        g_prep_busy = false;
        g_status = "Could not start data prep.";
        return;
    }
    CloseHandle(th);
    g_status = "Preparing data...";
}

void rename_model() {
    if (is_running()) { g_status = "Stop training before renaming the model."; return; }
    if (ask_model_info(g_model))
        g_status = "Model saved as " + model_title(g_model) + ".";
}

// ---------- Resume ----------
struct RunInfo {
    bool exists = false;
    long long step = 0, steps = 0, batch = 0;
};

// The last saved run, written by the engine at every evaluation.
RunInfo read_run() {
    RunInfo r;
    std::istringstream ss(read_file(RUN_FILE));
    std::string line;
    while (std::getline(ss, line)) {
        line = trim(line);
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = trim(line.substr(0, eq));
        std::string v = trim(line.substr(eq + 1));
        if (k == "step")       r.step = std::atoll(v.c_str());
        else if (k == "steps") r.steps = std::atoll(v.c_str());
        else if (k == "batch") r.batch = std::atoll(v.c_str());
    }
    r.exists = r.steps > 0 && r.batch > 0;
    return r;
}

bool run_resumable() {
    RunInfo r = read_run();
    return r.exists && r.step < r.steps;
}

// Continues the last run from its saved step, with the same step count and batch size.
void resume_training() {
    if (is_running()) { g_status = "Training is already running."; return; }
    if (g_plan_busy) return;
    RunInfo r = read_run();
    if (!r.exists || r.step >= r.steps) { g_status = "Nothing to resume."; return; }

    std::filesystem::remove(STOP_FILE);
    g_target_steps = static_cast<long>(r.steps);
    std::string cmd = "pythonw engine.pyw train --preset " + g_preset + " --block 256 --resume --steps "
                    + std::to_string(r.steps) + " --batch " + std::to_string(r.batch);
    if (spawn_hidden(cmd)) {
        g_status = "Resuming from step " + std::to_string(r.step) + "...";
        speak(g_status);
    } else {
        g_status = "Could not resume. Check that pythonw is on your PATH.";
    }
}

// ---------- Background work: regular training and the tray ----------
// Continues the saved model on the data for one balanced plan's worth of steps.
void run_regular(const PlanEst& est) {
    RunInfo r = read_run();
    long long target = r.step + est.steps_bal;
    if (spawn_hidden("pythonw engine.pyw train --preset " + g_preset + " --block 256 --resume --steps "
                     + std::to_string(target) + " --batch " + std::to_string(est.batch))) {
        g_target_steps = static_cast<long>(target);
        g_status = "Regular training: continuing the model...";
        speak(g_status);
    } else {
        g_status = "Regular training could not start.";
    }
}

// Starts a regular training run if nothing else is busy. Returns true if one was started.
bool start_regular() {
    long step = 0;
    if (training_running(step) || rl_active() || g_plan_busy || g_chat_busy) return false;
    if (!std::filesystem::exists(CKPT)) {
        g_status = "Regular training needs a trained model. Train one first.";
        g_auto_hours = 0;
        return false;
    }
    PlanEst est = read_estimate();
    if (est.ok) {
        run_regular(est);
        return true;
    }
    // No hardware measurement yet: measure first, then start without showing the dialog.
    g_auto_plan = true;
    g_plan_busy = true;
    g_status = "Regular training: measuring your hardware...";
    HANDLE th = CreateThread(nullptr, 0, plan_thread, nullptr, 0, nullptr);
    if (th) {
        CloseHandle(th);
        return true;
    }
    g_plan_busy = false;
    g_auto_plan = false;
    return false;
}

void set_auto(int hours) {
    g_auto_hours = hours;
    g_auto_next = std::time(nullptr) + static_cast<std::time_t>(hours) * 3600;
    g_status = hours > 0 ? "Regular training every " + std::to_string(hours) + " hours."
                         : "Regular training is off.";
}

// Starts or stops reinforcement learning from the tray (same rules as the chat command).
void tray_toggle_rl() {
    if (rl_active()) {
        {
            std::ofstream f(STOP_FILE);
            f << "stop";
        }
        g_status = "Reinforcement learning will stop after the current round.";
        return;
    }
    long step = 0;
    if (training_running(step)) { g_status = "Training is running. Wait for it to finish first."; return; }
    if (!std::filesystem::exists(CKPT)) { g_status = "Train a model first."; return; }

    std::filesystem::remove(STOP_FILE);
    g_target_steps = RL_ROUND_STEPS;
    if (spawn_hidden("pythonw engine.pyw improve --block 256 --round-steps "
                     + std::to_string(RL_ROUND_STEPS))) {
        g_status = "Reinforcement learning starting...";
    } else {
        g_status = "Could not start reinforcement learning. Check that pythonw is on your PATH.";
    }
}

void show_main() {
    ShowWindow(g_main, SW_SHOW);
    ShowWindow(g_main, SW_RESTORE);
    SetForegroundWindow(g_main);
}

// Pops up a notification from the tray icon.
void tray_balloon(const std::string& title, const std::string& text) {
    g_nid.uFlags = NIF_INFO | NIF_ICON | NIF_MESSAGE | NIF_TIP;
    lstrcpynA(g_nid.szInfoTitle, title.c_str(), sizeof g_nid.szInfoTitle);
    lstrcpynA(g_nid.szInfo, text.c_str(), sizeof g_nid.szInfo);
    g_nid.dwInfoFlags = NIIF_INFO;
    Shell_NotifyIconA(NIM_MODIFY, &g_nid);
}

// Keeps the tray tooltip showing what the lab is doing.
void update_tray_tip() {
    TrainStatus ts;
    EnterCriticalSection(&g_lock);
    ts = g_train_status;
    LeaveCriticalSection(&g_lock);

    std::string tip;
    if (rl_active()) {
        tip = "AI Lab: reinforcement learning running";
    } else if (ts.running) {
        long long total = g_target_steps > 0 ? g_target_steps : ts.steps_total;
        double pct = total > 0 ? 100.0 * ts.step / static_cast<double>(total) : 0;
        tip = "AI Lab: training " + fmt(pct, 0) + "%";
    } else {
        tip = "AI Lab: idle";
    }
    g_nid.uFlags = NIF_TIP | NIF_ICON | NIF_MESSAGE;
    lstrcpynA(g_nid.szTip, tip.c_str(), sizeof g_nid.szTip);
    Shell_NotifyIconA(NIM_MODIFY, &g_nid);
}

// The right-click menu on the tray icon.
void show_tray_menu() {
    HMENU menu = CreatePopupMenu();
    HMENU auto_menu = CreatePopupMenu();

    AppendMenuA(auto_menu, MF_STRING | (g_auto_hours == 0 ? MF_CHECKED : 0), ID_TRAY_AUTO_OFF, "Off");
    AppendMenuA(auto_menu, MF_STRING | (g_auto_hours == 6 ? MF_CHECKED : 0), ID_TRAY_AUTO_6H, "Every 6 hours");
    AppendMenuA(auto_menu, MF_STRING | (g_auto_hours == 24 ? MF_CHECKED : 0), ID_TRAY_AUTO_24H, "Every 24 hours");

    AppendMenuA(menu, MF_STRING, ID_TRAY_SHOW, "Open AI Lab");
    AppendMenuA(menu, MF_SEPARATOR, 0, nullptr);
    AppendMenuA(menu, MF_STRING | (g_voice_on ? MF_CHECKED : 0), ID_TRAY_VOICE, "Voice");
    AppendMenuA(menu, MF_STRING, ID_TRAY_RL,
                rl_active() ? "Stop reinforcement learning" : "Start reinforcement learning");
    AppendMenuA(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(auto_menu), "Regular training");
    AppendMenuA(menu, MF_STRING, ID_TRAY_EXPORT, "Export model");
    AppendMenuA(menu, MF_SEPARATOR, 0, nullptr);
    AppendMenuA(menu, MF_STRING, ID_TRAY_EXIT, "Exit (background jobs keep running)");
    AppendMenuA(menu, MF_STRING, ID_TRAY_EXIT_STOP, "Stop everything and exit");

    POINT pt;
    GetCursorPos(&pt);
    SetForegroundWindow(g_main);   // required so the menu closes when you click elsewhere
    TrackPopupMenu(menu, TPM_RIGHTBUTTON, pt.x, pt.y, 0, g_main, nullptr);
    PostMessageA(g_main, WM_NULL, 0, 0);
    DestroyMenu(menu);             // also destroys the submenu
}

// ---------- Owner-drawn rounded buttons ----------
COLORREF shade(COLORREF c, int d) {
    int r = std::max(0, std::min(255, static_cast<int>(GetRValue(c)) + d));
    int g = std::max(0, std::min(255, static_cast<int>(GetGValue(c)) + d));
    int b = std::max(0, std::min(255, static_cast<int>(GetBValue(c)) + d));
    return RGB(r, g, b);
}

void paint_button(const DRAWITEMSTRUCT* d) {
    COLORREF base = C_PANEL2;
    if (d->CtlID == ID_TRAIN) base = C_ACCENT;
    if (d->CtlID == ID_STOP)  base = C_RED;
    if (d->CtlID == ID_SEND)  base = C_TEAL;
    if (d->CtlID == ID_RESUME) base = RGB(64, 160, 120);
    if (d->CtlID == ID_VOICE)  base = g_voice_on ? RGB(60, 120, 200) : C_PANEL2;

    bool disabled = (d->itemState & ODS_DISABLED) != 0;
    bool pressed  = (d->itemState & ODS_SELECTED) != 0;
    if (disabled)     base = RGB(42, 46, 60);
    else if (pressed) base = shade(base, -30);

    RECT rc = d->rcItem;
    fill_rect_color(d->hDC, rc, C_BG);
    fill_round(d->hDC, rc, base, 12);

    char text[64] = {0};
    GetWindowTextA(d->hwndItem, text, sizeof text);
    SetBkMode(d->hDC, TRANSPARENT);
    SelectObject(d->hDC, g_font_ui);
    SetTextColor(d->hDC, disabled ? C_MUTED : C_TEXT);
    DrawTextA(d->hDC, text, -1, &rc, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
}

// ---------- Periodic UI update ----------
void ui_tick() {
    TrainStatus ts;
    EnterCriticalSection(&g_lock);
    ts = g_train_status;
    LeaveCriticalSection(&g_lock);

    if (g_was_running && !ts.running)
        g_status = "Training ended. Last saved checkpoint at step " + std::to_string(ts.last_eval_step) + ".";
    if (g_was_running && !ts.running) {
        speak(g_status);
        tray_balloon("Training finished", g_status);
    }
    g_was_running = ts.running;

    // Spoken progress: one announcement per 10% of the run (not during reinforcement rounds).
    if (ts.running && !rl_active()) {
        long long total = g_target_steps > 0 ? g_target_steps : ts.steps_total;
        if (total > 0) {
            int dec = static_cast<int>(ts.step * 10 / total);
            if (!g_prev_running_speech) g_last_decile = dec;   // don't repeat old milestones on resume
            if (dec > g_last_decile && dec < 10) {
                g_last_decile = dec;
                std::string msg = "Training is " + std::to_string(dec * 10) + " percent complete";
                if (ts.has_eval) msg += ". Validation loss " + fmt(ts.val_loss, 2);
                speak(msg);
            }
        }
    }
    g_prev_running_speech = ts.running;

    long planned = read_plan_steps();
    if (planned > 0) g_target_steps = planned;

    // Training speed, smoothed over the last few seconds.
    ULONGLONG now_ms = GetTickCount64();
    if (ts.running && g_rate_step >= 0 && now_ms > g_rate_tick) {
        double inst = (ts.step - g_rate_step) * 1000.0 / static_cast<double>(now_ms - g_rate_tick);
        if (inst >= 0) g_rate = g_rate > 0 ? 0.7 * g_rate + 0.3 * inst : inst;
    }
    if (!ts.running) g_rate = 0;
    g_rate_step = ts.step;
    g_rate_tick = now_ms;

    bool prepping = g_prep_busy || g_plan_busy;
    if (g_prep_busy)
        g_status = "Preparing data... " + fmt(g_prep_progress.load(), 1) + "%   (using "
                 + fmt(g_prep_ram_mb.load(), 0) + " MB RAM)";

    EnableWindow(g_train, !ts.running && !g_chat_busy && !prepping);
    EnableWindow(g_stop, ts.running);
    EnableWindow(g_name, !ts.running && !prepping);
    EnableWindow(g_prep, !ts.running && !prepping);
    EnableWindow(g_resume, !ts.running && !prepping && !g_chat_busy && run_resumable());

    // Background work: tray tooltip, notices, and the regular training timer.
    update_tray_tip();
    if (g_prev_rl && !rl_active()) tray_balloon("Reinforcement learning", "Stopped.");
    g_prev_rl = rl_active();
    if (g_auto_hours > 0 && std::time(nullptr) >= g_auto_next) {
        if (start_regular()) g_auto_next = std::time(nullptr) + static_cast<std::time_t>(g_auto_hours) * 3600;
    }

    InvalidateRect(g_info, nullptr, FALSE);
    InvalidateRect(g_graph, nullptr, FALSE);
    InvalidateRect(g_activity, nullptr, FALSE);
}

// ---------- Layout ----------
void layout_all(HWND h) {
    RECT rc;
    GetClientRect(h, &rc);
    int W = rc.right, H = rc.bottom;
    const int M = MARGIN;

    // Top bar, with buttons on the right.
    int btnX0 = W - 6 * (BTN_W + 6) - M;
    MoveWindow(g_info, M, M, std::max(100, btnX0 - M - M), INFO_H, TRUE);
    round_window(g_info, 16);

    HWND btns[6] = {g_train, g_resume, g_stop, g_prep, g_name, g_voice};
    for (int i = 0; i < 6; ++i)
        MoveWindow(btns[i], btnX0 + i * (BTN_W + 6), M + (INFO_H - BTN_H) / 2, BTN_W, BTN_H, TRUE);

    int top = M + INFO_H + M;
    int split = W * GRAPH_PCT / 100;

    // Left: graph.
    int gx = M, gw = std::max(120, split - M - M / 2);
    int leftH = std::max(240, H - top - M);
    int actH = std::max(140, leftH * 36 / 100);
    int graphH = std::max(120, leftH - actH - M);
    MoveWindow(g_graph, gx, top, gw, graphH, TRUE);
    round_window(g_graph, 16);
    MoveWindow(g_activity, gx, top + graphH + M, gw, actH, TRUE);
    round_window(g_activity, 16);

    // Right: chat log, token panel, and input row, stacked from the bottom.
    int cx = split + M / 2;
    int cw = std::max(200, W - cx - M);
    int inY = H - M - INPUT_H;
    int stripY = inY - M - STRIP_H;
    int logH = std::max(60, stripY - M - top);

    MoveWindow(g_log, cx, top, cw, logH, TRUE);
    round_window(g_log, 14);

    MoveWindow(g_tokens, cx, stripY, cw, STRIP_H, TRUE);
    round_window(g_tokens, 16);

    int sendW = 90;
    MoveWindow(g_input, cx, inY, cw - sendW - 8, INPUT_H, TRUE);
    round_window(g_input, 12);
    MoveWindow(g_send, cx + cw - sendW, inY, sendW, INPUT_H, TRUE);
}

// ---------- Live activity panel ----------
// The last few non-empty lines of the engine log (the end of the file only, so it stays fast).
std::vector<std::string> tail_lines(const std::string& path, size_t max_lines) {
    std::vector<std::string> out;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return out;
    std::streamoff size = f.tellg();
    std::streamoff start = size > 8000 ? size - 8000 : 0;
    f.seekg(start);
    std::string chunk((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    std::vector<std::string> all;
    std::istringstream ss(chunk);
    std::string line;
    while (std::getline(ss, line)) {
        line = trim(line);
        if (!line.empty()) all.push_back(line);
    }
    if (start > 0 && !all.empty()) all.erase(all.begin());   // the first line may be cut off
    size_t from = all.size() > max_lines ? all.size() - max_lines : 0;
    out.assign(all.begin() + from, all.end());
    return out;
}

void paint_activity(HDC dc, const RECT& rc) {
    fill_rect_color(dc, rc, C_PANEL);
    SetBkMode(dc, TRANSPARENT);

    TrainStatus ts;
    EnterCriticalSection(&g_lock);
    ts = g_train_status;
    LeaveCriticalSection(&g_lock);

    // Headline: what the engine is doing right now.
    SelectObject(dc, g_font_mid);
    std::string head;
    if (rl_active()) {
        head = rl_headline();
    } else if (g_plan_busy) {
        head = "Measuring your hardware...";
    } else if (ts.running) {
        long long total = g_target_steps > 0 ? g_target_steps
                        : (ts.steps_total > 0 ? ts.steps_total : 0);
        head = "Training   step " + std::to_string(ts.step) + " / " + std::to_string(total);
        if (g_rate > 0 && total > 0) {
            double eta = (total - ts.step) / g_rate;
            head += "   |   " + fmt(g_rate, 1) + " steps/s   |   ETA " + fmt_duration(std::max(0.0, eta));
        }
    } else {
        RunInfo r = read_run();
        if (r.exists && r.step < r.steps)
            head = "Paused at step " + std::to_string(r.step) + " / " + std::to_string(r.steps)
                 + "   (press Resume to continue)";
        else
            head = "Idle";
    }
    draw_text(dc, 16, 10, head, C_TEXT);

    // Newest engine messages underneath.
    SelectObject(dc, g_font_small);
    int y = 42;
    for (const auto& ln : tail_lines("logs/engine.log", 8)) {
        RECT r = {16, y, rc.right - 12, y + 18};
        SetTextColor(dc, C_MUTED);
        DrawTextA(dc, ln.c_str(), -1, &r, DT_SINGLELINE | DT_END_ELLIPSIS | DT_VCENTER);
        y += 18;
        if (y > rc.bottom - 12) break;
    }
}

// ---------- Window procedures ----------
LRESULT CALLBACK InfoProc(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_PAINT) {
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(h, &ps);
        RECT rc;
        GetClientRect(h, &rc);
        paint_info(dc, rc);
        EndPaint(h, &ps);
        return 0;
    }
    if (m == WM_ERASEBKGND) return 1;
    return DefWindowProcA(h, m, w, l);
}

LRESULT CALLBACK GraphProc(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_PAINT) {
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(h, &ps);
        RECT rc;
        GetClientRect(h, &rc);
        paint_graph(dc, rc);
        EndPaint(h, &ps);
        return 0;
    }
    if (m == WM_ERASEBKGND) return 1;
    return DefWindowProcA(h, m, w, l);
}

LRESULT CALLBACK ActivityProc(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_PAINT) {
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(h, &ps);
        RECT rc;
        GetClientRect(h, &rc);
        paint_activity(dc, rc);
        EndPaint(h, &ps);
        return 0;
    }
    if (m == WM_ERASEBKGND) return 1;
    return DefWindowProcA(h, m, w, l);
}

LRESULT CALLBACK TokenProc(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_PAINT) {
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(h, &ps);
        RECT rc;
        GetClientRect(h, &rc);
        paint_tokens(dc, rc);
        EndPaint(h, &ps);
        return 0;
    }
    if (m == WM_ERASEBKGND) return 1;
    return DefWindowProcA(h, m, w, l);
}

LRESULT CALLBACK MainProc(HWND h, UINT m, WPARAM w, LPARAM l) {
    switch (m) {
    case WM_CREATE: {
        g_main = h;
        g_info   = CreateWindowA("AILInfo",   "", WS_CHILD | WS_VISIBLE, 0, 0, 0, 0, h, nullptr, g_inst, nullptr);
        g_graph  = CreateWindowA("AILGraph",  "", WS_CHILD | WS_VISIBLE, 0, 0, 0, 0, h, nullptr, g_inst, nullptr);
        g_tokens = CreateWindowA("AILTokens", "", WS_CHILD | WS_VISIBLE, 0, 0, 0, 0, h, nullptr, g_inst, nullptr);
        g_activity = CreateWindowA("AILActivity", "", WS_CHILD | WS_VISIBLE, 0, 0, 0, 0, h, nullptr, g_inst, nullptr);
        g_log = CreateWindowA("EDIT", "", WS_CHILD | WS_VISIBLE | WS_VSCROLL | ES_MULTILINE |
                              ES_READONLY | ES_AUTOVSCROLL, 0, 0, 0, 0, h, mid(ID_LOG), g_inst, nullptr);
        g_input = CreateWindowA("EDIT", "", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                                0, 0, 0, 0, h, mid(ID_INPUT), g_inst, nullptr);
        g_send  = CreateWindowA("BUTTON", "Send", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                                0, 0, 0, 0, h, mid(ID_SEND), g_inst, nullptr);
        g_train = CreateWindowA("BUTTON", "Train", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                                0, 0, 0, 0, h, mid(ID_TRAIN), g_inst, nullptr);
        g_stop  = CreateWindowA("BUTTON", "Stop", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                                0, 0, 0, 0, h, mid(ID_STOP), g_inst, nullptr);
        g_prep  = CreateWindowA("BUTTON", "Prep data", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                                0, 0, 0, 0, h, mid(ID_PREP), g_inst, nullptr);
        g_name  = CreateWindowA("BUTTON", "Name model", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                                0, 0, 0, 0, h, mid(ID_NAME), g_inst, nullptr);
        g_resume = CreateWindowA("BUTTON", "Resume", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                                 0, 0, 0, 0, h, mid(ID_RESUME), g_inst, nullptr);
        g_voice  = CreateWindowA("BUTTON", "Voice on", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                                 0, 0, 0, 0, h, mid(ID_VOICE), g_inst, nullptr);

        HWND edits[] = {g_log, g_input};
        for (HWND k : edits) SendMessageA(k, WM_SETFONT, reinterpret_cast<WPARAM>(g_font_ui), TRUE);
        SendMessageA(g_log, EM_SETLIMITTEXT, 4000000, 0);   // long chat history

        g_old_input = reinterpret_cast<WNDPROC>(
            SetWindowLongPtrA(g_input, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(InputProc)));
        g_old_log = reinterpret_cast<WNDPROC>(
            SetWindowLongPtrA(g_log, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(LogProc)));

        append_chat("Chat is ready. Train a model first, then type here.");
        layout_all(h);
        SetTimer(h, 1, 1000, nullptr);   // UI refresh, once per second
        SetTimer(h, 2, 30, nullptr);     // typing effect, about 33 times per second
        ui_tick();
        return 0;
    }
    case WM_SIZE:
        layout_all(h);
        return 0;
    case WM_TIMER:
        if (w == 1) ui_tick();
        if (w == 2) typing_tick();
        return 0;
    case WM_CTLCOLORSTATIC:   // read-only edit boxes (the chat log) report this message
    case WM_CTLCOLOREDIT: {
        HDC dc = reinterpret_cast<HDC>(w);
        SetTextColor(dc, C_TEXT);
        SetBkColor(dc, C_PANEL);
        return reinterpret_cast<LRESULT>(g_brush_panel);
    }
    case WM_DRAWITEM: {
        auto* d = reinterpret_cast<DRAWITEMSTRUCT*>(l);
        if (d->CtlType == ODT_BUTTON) {
            paint_button(d);
            return TRUE;
        }
        break;
    }
    case WM_KEYDOWN:
        if (w == VK_F11) { toggle_fullscreen(); return 0; }
        if (w == VK_ESCAPE && g_fullscreen) { toggle_fullscreen(); return 0; }
        break;
    case WM_COMMAND:
        switch (LOWORD(w)) {
        case ID_SEND:       send_chat();      break;
        case ID_TRAIN:      start_training(); break;
        case ID_STOP:       stop_training();  break;
        case ID_PREP:       prep_data();      break;
        case ID_NAME:       rename_model();   break;
        case ID_RESUME:     resume_training(); break;
        case ID_VOICE:      toggle_voice();    break;
        case ID_TRAY_SHOW:  show_main();       break;
        case ID_TRAY_VOICE: toggle_voice();    break;
        case ID_TRAY_RL:    tray_toggle_rl();  break;
        case ID_TRAY_EXPORT: handle_export_command("/export model"); break;
        case ID_TRAY_AUTO_OFF: set_auto(0);    break;
        case ID_TRAY_AUTO_6H:  set_auto(6);    break;
        case ID_TRAY_AUTO_24H: set_auto(24);   break;
        case ID_TRAY_EXIT:
            g_quitting = true;
            DestroyWindow(h);
            break;
        case ID_TRAY_EXIT_STOP: {
            {
                std::ofstream f(STOP_FILE);
                f << "stop";
            }
            g_quitting = true;
            DestroyWindow(h);
            break;
        }
        case ID_FULLSCREEN: toggle_fullscreen(); break;
        case ID_EXIT_FULL:  if (g_fullscreen) toggle_fullscreen(); break;
        }
        return 0;
    case WM_APP_REPLY: {
        std::string* raw = reinterpret_cast<std::string*>(l);
        std::string text = clean_reply(*raw, g_pending_sp);
        delete raw;
        g_chat_busy = false;
        enable_chat(true);
        if (g_judge_this) {
            g_judge_this = false;
            std::string j = read_file("logs/judge_out.json");
            if (!j.empty()) {
                bool good = j.find("\"verdict\": \"good\"") != std::string::npos;
                std::string reason;
                size_t p = j.find("\"reason\": \"");
                if (p != std::string::npos) {
                    p += 11;
                    size_t e = j.find('"', p);
                    if (e != std::string::npos) reason = j.substr(p, e - p);
                }
                append_chat(good ? std::string("[Learning: this prompt is good and joined the queue.]")
                                 : std::string("[Not learned: ") + reason + ".]");
            }
        }
        begin_typing(g_pending_sp.ai_name + ": ", text);
        speak_now(text);
        SetFocus(g_input);
        return 0;
    }
    case WM_APP_PLAN_DONE: {
        g_plan_busy = false;
        PlanEst est = read_estimate();
        if (g_auto_plan) {
            g_auto_plan = false;
            if (w != 0 && est.ok) run_regular(est);
            else g_status = "Regular training: could not measure your hardware.";
            ui_tick();
            return 0;
        }
        if (w == 0 || !est.ok) {
            g_status = "Could not measure your hardware. See logs\\engine.log.";
            ui_tick();
            return 0;
        }
        speak("Hardware measured. Batch size " + std::to_string(est.batch)
              + ". Choose a training plan.");
        long long steps = 0;
        if (!ask_plan(est, steps)) {
            g_status = "Training cancelled.";
            ui_tick();
            return 0;
        }
        g_target_steps = static_cast<long>(steps);
        std::string cmd = "pythonw engine.pyw train --preset " + g_preset + " --block 256 --steps "
                        + std::to_string(steps) + " --batch " + std::to_string(est.batch);
        if (spawn_hidden(cmd)) {
            g_status = "Starting training...";
            speak("Training started. " + std::to_string(steps) + " steps planned.");
        } else {
            g_status = "Could not start training. Check that pythonw is on your PATH.";
        }
        ui_tick();
        return 0;
    }
    case WM_APP_DIAG: {
        std::string* report = reinterpret_cast<std::string*>(l);
        g_diag_busy = false;
        append_chat(*report);
        delete report;
        return 0;
    }
    case WM_APP_PREP_DONE: {
        std::string* msgText = reinterpret_cast<std::string*>(l);
        g_status = *msgText;
        speak(*msgText);
        delete msgText;
        g_prep_busy = false;
        ui_tick();
        return 0;
    }
    case WM_CLOSE:
        if (!g_quitting) {            // the X button hides the window; background work continues
            ShowWindow(h, SW_HIDE);
            return 0;
        }
        break;
    case WM_TRAY:
        if (l == WM_LBUTTONDBLCLK) show_main();
        else if (l == WM_RBUTTONUP) show_tray_menu();
        return 0;
    case WM_DESTROY:
        Shell_NotifyIconA(NIM_DELETE, &g_nid);
        KillTimer(h, 1);
        KillTimer(h, 2);
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcA(h, m, w, l);
}

// ---------- Background sampler (once per second) ----------
DWORD WINAPI sampler_thread(LPVOID) {
    for (;;) {
        Metrics m;
        sample_system(m);
        TrainStatus t = read_training();

        EnterCriticalSection(&g_lock);
        g_latest = m;
        g_train_status = t;
        g_history.push_back(m);
        if (static_cast<int>(g_history.size()) > HISTORY)
            g_history.erase(g_history.begin());
        LeaveCriticalSection(&g_lock);

        Sleep(1000);
    }
    return 0;
}

// ---------- Entry point ----------
int WINAPI WinMain(HINSTANCE inst, HINSTANCE, LPSTR, int show) {
    g_inst = inst;
    g_instance_mutex = CreateMutexA(nullptr, TRUE, "AILab_SingleInstance_v1");
    if (GetLastError() == ERROR_ALREADY_EXISTS) return 0;   // already running; its tray icon is there
    InitializeCriticalSection(&g_lock);
    init_stats();

    // Run from the folder that holds ailab.exe, so relative paths work.
    char exe[MAX_PATH];
    GetModuleFileNameA(nullptr, exe, MAX_PATH);
    std::string dir(exe);
    SetCurrentDirectoryA(dir.substr(0, dir.find_last_of("\\/")).c_str());

    for (const char* d : {"data", "logs", "checkpoints"})
        std::filesystem::create_directories(d);
    if (!std::filesystem::exists(SYS_FILE))
        save_system(SystemPrompt{});

    write_speak_script();
    HANDLE sp = CreateThread(nullptr, 0, speech_thread, nullptr, 0, nullptr);
    if (sp) CloseHandle(sp);

    g_model = load_model();
    load_preset();
    load_temp();
    g_font_big   = make_font(30, FW_SEMIBOLD);
    g_font_mid   = make_font(17, FW_SEMIBOLD);
    g_font_small = make_font(13, FW_NORMAL);
    g_font_ui    = make_font(15, FW_NORMAL);
    g_font_tiny  = make_font(10, FW_NORMAL);

    g_brush_bg    = CreateSolidBrush(C_BG);
    g_brush_panel = CreateSolidBrush(C_PANEL);

    WNDCLASSA wc{};
    wc.hInstance = inst;
    wc.hCursor = LoadCursorA(nullptr, IDC_ARROW);
    wc.lpfnWndProc = MainProc;
    wc.lpszClassName = "AILMain";
    wc.hIcon = LoadIconA(inst, MAKEINTRESOURCEA(1));   // the logo from ailab.rc
    wc.hbrBackground = g_brush_bg;
    RegisterClassA(&wc);

    wc.lpfnWndProc = InfoProc;
    wc.lpszClassName = "AILInfo";
    wc.hbrBackground = nullptr;
    RegisterClassA(&wc);

    wc.lpfnWndProc = GraphProc;
    wc.lpszClassName = "AILGraph";
    RegisterClassA(&wc);

    wc.lpfnWndProc = TokenProc;
    wc.lpszClassName = "AILTokens";
    RegisterClassA(&wc);

    wc.lpfnWndProc = ActivityProc;
    wc.lpszClassName = "AILActivity";
    RegisterClassA(&wc);

    HWND h = CreateWindowA("AILMain", "Artificial Intelligence Lab", WS_OVERLAPPEDWINDOW,
                           CW_USEDEFAULT, CW_USEDEFAULT, 1280, 800,
                           nullptr, nullptr, inst, nullptr);
    if (!h) return 1;

    g_nid.cbSize = sizeof g_nid;
    g_nid.hWnd = h;
    g_nid.uID = 1;
    g_nid.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
    g_nid.uCallbackMessage = WM_TRAY;
    g_nid.hIcon = LoadIconA(inst, MAKEINTRESOURCEA(1));   // the logo from ailab.rc
    lstrcpynA(g_nid.szTip, "AI Lab: starting", sizeof g_nid.szTip);
    Shell_NotifyIconA(NIM_ADD, &g_nid);

    g_was_running = read_training().running;
    ShowWindow(h, show);
    UpdateWindow(h);

    HANDLE th = CreateThread(nullptr, 0, sampler_thread, nullptr, 0, nullptr);
    if (th) CloseHandle(th);

    MSG msg{};
    while (GetMessageA(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageA(&msg);
    }

    DeleteObject(g_font_big);
    DeleteObject(g_font_mid);
    DeleteObject(g_font_small);
    DeleteObject(g_font_ui);
    DeleteObject(g_font_tiny);
    DeleteObject(g_brush_bg);
    DeleteObject(g_brush_panel);
    DeleteCriticalSection(&g_lock);
    return static_cast<int>(msg.wParam);
}
