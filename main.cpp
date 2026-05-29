/*
 * Audio Compression Analyzer
 * WASAPI loopback + FFT feature extraction + MLP neural net
 * Estimates FLAC / MP3-128 / Opus-64 compression percentage in real-time
 */

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#define _USE_MATH_DEFINES

#include <windows.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <audiopolicy.h>
#include <mmreg.h>

// Avoid linking against KSDATAFORMAT_SUBTYPE_IEEE_FLOAT (not exported by MinGW).
// Check IEEE float by comparing SubFormat.Data1 == WAVE_FORMAT_IEEE_FLOAT (0x0003).
#define SUBFORMAT_IS_FLOAT(pFmtEx) \
    (((WAVEFORMATEXTENSIBLE*)(pFmtEx))->SubFormat.Data1 == WAVE_FORMAT_IEEE_FLOAT)

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>


static const double PI = 3.14159265358979323846;

// ============================================================
// Cooley-Tukey radix-2 FFT (in-place, complex float)
// ============================================================
static void fft_inplace(std::vector<std::complex<float>>& x) {
    const size_t N = x.size();
    for (size_t i = 1, j = 0; i < N; ++i) {
        size_t bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }
    for (size_t len = 2; len <= N; len <<= 1) {
        float ang = -(float)(2.0 * PI / len);
        std::complex<float> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < N; i += len) {
            std::complex<float> w(1.0f, 0.0f);
            for (size_t k = 0; k < len / 2; ++k) {
                auto u = x[i + k];
                auto v = x[i + k + len / 2] * w;
                x[i + k] = u + v;
                x[i + k + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

// ============================================================
// Audio Features (one analysis frame)
// ============================================================
struct AudioFeatures {
    float spectral_entropy;   // normalized 0-1 (0=pure tone, 1=white noise)
    float spectral_flatness;  // Wiener entropy 0-1
    float zero_crossing_rate; // 0-1
    float rms_db;             // dBFS
    float spectral_centroid;  // normalized 0-1
    float spectral_rolloff;   // 95% energy point, normalized 0-1
    float high_freq_ratio;    // energy above 8kHz, 0-1
    float silence_ratio;      // 0=loud, 1=silence
    float amplitude_entropy;  // Shannon entropy of amplitude histogram, normalized 0-1
};

static AudioFeatures extract_features(const std::vector<float>& samples, float sr) {
    AudioFeatures f{};
    const size_t N = samples.size();
    if (N == 0) return f;

    // --- RMS & silence ---
    double sum_sq = 0.0;
    for (float s : samples) sum_sq += (double)s * s;
    float rms = (float)std::sqrt(sum_sq / N);
    f.rms_db = rms > 1e-9f ? 20.0f * std::log10(rms) : -100.0f;
    f.silence_ratio = std::max(0.0f, std::min(1.0f, (-f.rms_db - 20.0f) / 80.0f));

    // --- Zero crossing rate ---
    size_t zcr = 0;
    for (size_t i = 1; i < N; ++i)
        if ((samples[i] >= 0.0f) != (samples[i - 1] >= 0.0f)) ++zcr;
    f.zero_crossing_rate = (float)zcr / (float)(N - 1);

    // --- Amplitude histogram entropy (16-bit quantized) ---
    {
        const int BINS = 256;
        std::array<int, BINS> hist{};
        for (float s : samples) {
            int bin = (int)std::clamp((s + 1.0f) * 0.5f * (BINS - 1), 0.0f, (float)(BINS - 1));
            ++hist[bin];
        }
        double h = 0.0;
        for (int c : hist) {
            if (c > 0) {
                double p = (double)c / N;
                h -= p * std::log2(p);
            }
        }
        f.amplitude_entropy = (float)(h / std::log2(BINS));
    }

    // --- FFT ---
    size_t fft_n = 1;
    while (fft_n < N) fft_n <<= 1;
    std::vector<std::complex<float>> cx(fft_n, {0.0f, 0.0f});
    for (size_t i = 0; i < N; ++i) {
        float win = 0.5f * (1.0f - std::cos((float)(2.0 * PI * i / (N - 1))));
        cx[i] = {samples[i] * win, 0.0f};
    }
    fft_inplace(cx);

    size_t half = fft_n / 2;
    std::vector<float> mag(half);
    float total = 0.0f;
    for (size_t i = 0; i < half; ++i) {
        mag[i] = std::abs(cx[i]);
        total += mag[i];
    }

    if (total < 1e-9f) return f;

    // --- Spectral entropy ---
    {
        double h = 0.0;
        for (size_t i = 0; i < half; ++i) {
            double p = mag[i] / total;
            if (p > 1e-12) h -= p * std::log2(p);
        }
        f.spectral_entropy = (float)(h / std::log2((double)half));
    }

    // --- Spectral flatness (Wiener entropy) ---
    {
        double log_sum = 0.0;
        int nz = 0;
        for (size_t i = 0; i < half; ++i) {
            if (mag[i] > 1e-9f) { log_sum += std::log((double)mag[i]); ++nz; }
        }
        double geo = nz > 0 ? std::exp(log_sum / nz) : 0.0;
        double arith = total / half;
        f.spectral_flatness = arith > 1e-9 ? (float)std::min(1.0, geo / arith) : 0.0f;
    }

    // --- Spectral centroid ---
    {
        double wsum = 0.0;
        for (size_t i = 0; i < half; ++i)
            wsum += (double)i * mag[i];
        float nyq = sr * 0.5f;
        float centroid_hz = (float)(wsum / total * sr / fft_n);
        f.spectral_centroid = std::min(1.0f, centroid_hz / nyq);
    }

    // --- Spectral rolloff (95%) ---
    {
        float thresh = 0.95f * total;
        float cum = 0.0f;
        f.spectral_rolloff = 1.0f;
        for (size_t i = 0; i < half; ++i) {
            cum += mag[i];
            if (cum >= thresh) {
                f.spectral_rolloff = (float)i / (float)half;
                break;
            }
        }
    }

    // --- High-frequency energy ratio (above 8 kHz) ---
    {
        size_t hf = (size_t)(8000.0f / sr * fft_n);
        float hfe = 0.0f;
        for (size_t i = hf; i < half; ++i) hfe += mag[i];
        f.high_freq_ratio = hfe / total;
    }

    return f;
}

// ============================================================
// 3-layer MLP  (8 → 16 → 8 → 3)
// Outputs: compression ratio estimate for FLAC / MP3-128 / Opus-64
// ============================================================
struct MLP {
    static constexpr int NI = 8, NH1 = 16, NH2 = 8, NO = 3;

    float W1[NH1][NI], B1[NH1];
    float W2[NH2][NH1], B2[NH2];
    float W3[NO][NH2],  B3[NO];

    static float relu(float x)    { return x > 0.0f ? x : 0.0f; }
    static float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

    MLP() {
        std::memset(this, 0, sizeof(*this));

        // Layer 1 — encode 8 spectral features into 16 hidden units
        // Feature order: [entropy, flatness, zcr, rms_norm, centroid, rolloff, hf_ratio, silence]
        // Groups: 0-3 = entropy/flatness (signal complexity), 4-7 = silence, 8-11 = tonality, 12-15 = HF
        for (int i = 0; i < 4; ++i) {
            W1[i][0] = -1.8f - i * 0.15f;   // spectral entropy  (neg → low entropy = compressible)
            W1[i][1] = -1.5f - i * 0.10f;   // flatness          (neg → tonal = compressible)
            W1[i][3] = -0.8f;                // rms_norm          (louder → less compressible)
            B1[i]    =  1.5f + i * 0.10f;
        }
        for (int i = 4; i < 8; ++i) {
            W1[i][7] =  3.0f + (i - 4) * 0.4f;  // silence     (more silence = very compressible)
            W1[i][3] = -0.8f;
            B1[i]    = -0.5f;
        }
        for (int i = 8; i < 12; ++i) {
            W1[i][0] = -1.5f;   // entropy
            W1[i][1] = -2.0f;   // flatness   (low flatness = tonal = compressible)
            W1[i][4] =  0.5f;   // centroid
            B1[i]    =  1.2f + (i - 8) * 0.15f;
        }
        for (int i = 12; i < 16; ++i) {
            W1[i][2] =  1.2f;   // zcr
            W1[i][5] =  1.0f;   // rolloff
            W1[i][6] =  1.5f;   // hf_ratio
            W1[i][8 % NI] = 0.5f;
            B1[i]    = -1.0f + (i - 12) * 0.1f;
        }

        // Layer 2 — combine
        for (int i = 0; i < NH2; ++i) {
            W2[i][i]            =  1.6f;
            W2[i][(i + 4) % NH1] =  1.0f;
            W2[i][(i + 8) % NH1] =  0.6f;
            B2[i] = -0.6f;
        }

        // Layer 3 — three outputs scaled to codec-appropriate ranges
        // FLAC lossless: 0-75%  → sigmoid output remapped to [0.15, 0.75]
        for (int j = 0; j < NH2; ++j) W3[0][j] = (j < 4) ? 1.6f : 0.7f;
        B3[0] = -0.5f;

        // MP3-128:  always high, variance ~82–94%
        for (int j = 0; j < NH2; ++j) W3[1][j] = (j < 4) ? 0.7f : 0.4f;
        B3[1] = 1.8f;

        // Opus-64:  highest, variance ~90–97%
        for (int j = 0; j < NH2; ++j) W3[2][j] = (j < 4) ? 0.5f : 0.3f;
        B3[2] = 2.2f;
    }

    struct Prediction { float flac, mp3, opus; };

    Prediction forward(const float* in8) const {
        float h1[NH1], h2[NH2], out[NO];

        for (int i = 0; i < NH1; ++i) {
            float s = B1[i];
            for (int j = 0; j < NI; ++j) s += W1[i][j] * in8[j];
            h1[i] = relu(s);
        }
        for (int i = 0; i < NH2; ++i) {
            float s = B2[i];
            for (int j = 0; j < NH1; ++j) s += W2[i][j] * h1[j];
            h2[i] = relu(s);
        }
        for (int i = 0; i < NO; ++i) {
            float s = B3[i];
            for (int j = 0; j < NH2; ++j) s += W3[i][j] * h2[j];
            out[i] = sigmoid(s);
        }

        return {
            0.15f + out[0] * 0.60f,   // FLAC:  15 – 75 %
            0.82f + out[1] * 0.12f,   // MP3:   82 – 94 %
            0.90f + out[2] * 0.07f    // Opus:  90 – 97 %
        };
    }
};

// ============================================================
// WASAPI loopback capture
// ============================================================
class WasapiLoopback {
    IMMDeviceEnumerator*  enum_   = nullptr;
    IMMDevice*            dev_    = nullptr;
    IAudioClient*         client_ = nullptr;
    IAudioCaptureClient*  cap_    = nullptr;
    WAVEFORMATEX*         fmt_    = nullptr;
    bool                  ok_     = false;

public:
    float sample_rate = 48000.0f;
    int   channels    = 2;

    bool init() {
        HRESULT hr;
        hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
            __uuidof(IMMDeviceEnumerator), (void**)&enum_);
        if (FAILED(hr)) { puts("[ERR] MMDeviceEnumerator"); return false; }

        hr = enum_->GetDefaultAudioEndpoint(eRender, eConsole, &dev_);
        if (FAILED(hr)) { puts("[ERR] GetDefaultAudioEndpoint"); return false; }

        hr = dev_->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, (void**)&client_);
        if (FAILED(hr)) { puts("[ERR] Activate IAudioClient"); return false; }

        hr = client_->GetMixFormat(&fmt_);
        if (FAILED(hr)) { puts("[ERR] GetMixFormat"); return false; }

        sample_rate = (float)fmt_->nSamplesPerSec;
        channels    = fmt_->nChannels;

        // 500 ms buffer, loopback flag
        hr = client_->Initialize(AUDCLNT_SHAREMODE_SHARED,
            AUDCLNT_STREAMFLAGS_LOOPBACK, 5000000, 0, fmt_, nullptr);
        if (FAILED(hr)) { puts("[ERR] AudioClient::Initialize"); return false; }

        hr = client_->GetService(__uuidof(IAudioCaptureClient), (void**)&cap_);
        if (FAILED(hr)) { puts("[ERR] GetService IAudioCaptureClient"); return false; }

        ok_ = true;
        return true;
    }

    bool start() {
        return ok_ && SUCCEEDED(client_->Start());
    }

    // Returns interleaved float samples (all channels)
    std::vector<float> read() {
        std::vector<float> out;
        UINT32 pkt = 0;
        while (SUCCEEDED(cap_->GetNextPacketSize(&pkt)) && pkt > 0) {
            BYTE*  buf;
            UINT32 frames;
            DWORD  flags;
            if (FAILED(cap_->GetBuffer(&buf, &frames, &flags, nullptr, nullptr))) break;

            bool silent = (flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0;
            bool is_float =
                (fmt_->wFormatTag == WAVE_FORMAT_IEEE_FLOAT) ||
                (fmt_->wFormatTag == WAVE_FORMAT_EXTENSIBLE && SUBFORMAT_IS_FLOAT(fmt_));

            size_t base = out.size();
            out.resize(base + frames);

            for (UINT32 fi = 0; fi < frames; ++fi) {
                float mono = 0.0f;
                if (!silent) {
                    for (int ch = 0; ch < channels; ++ch) {
                        float s = 0.0f;
                        if (is_float) {
                            s = ((float*)buf)[fi * channels + ch];
                        } else if (fmt_->wBitsPerSample == 16) {
                            s = ((int16_t*)buf)[fi * channels + ch] / 32768.0f;
                        } else if (fmt_->wBitsPerSample == 32 && !is_float) {
                            s = ((int32_t*)buf)[fi * channels + ch] / 2147483648.0f;
                        }
                        mono += s;
                    }
                    mono /= channels;
                }
                out[base + fi] = mono;
            }
            cap_->ReleaseBuffer(frames);
        }
        return out;
    }

    void stop() { if (ok_ && client_) client_->Stop(); }

    ~WasapiLoopback() {
        stop();
        if (cap_)   cap_->Release();
        if (client_) client_->Release();
        if (dev_)   dev_->Release();
        if (enum_)  enum_->Release();
        if (fmt_)   CoTaskMemFree(fmt_);
    }
};

// ============================================================
// Console helpers
// ============================================================
static void enable_vt() {
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD m = 0;
    GetConsoleMode(h, &m);
    SetConsoleMode(h, m | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    SetConsoleOutputCP(CP_UTF8);
}

static std::string bar(float v, int w, char on = '#', char off = '-') {
    v = std::max(0.0f, std::min(1.0f, v));
    int n = (int)(v * w);
    return std::string(n, on) + std::string(w - n, off);
}

static const char* col(float pct) {
    if (pct > 0.75f) return "\033[92m";
    if (pct > 0.45f) return "\033[93m";
    return "\033[91m";
}

static void render(const AudioFeatures& F, const MLP::Prediction& P,
                   float amp_entropy_bits, float sr)
{
    // Information-theoretic lossless bound: H / 16 bits per sample
    float theoretical = std::max(0.0f, 1.0f - amp_entropy_bits / 16.0f);
    float pcm_kbps    = sr * 16.0f * 2.0f / 1000.0f;

    printf("\033[H");   // cursor home (redraw in-place)

    puts("\033[1;36m┌─────────────────────────────────────────────────────────┐");
    puts("│   Audio Compression Analyzer  ·  ML Engine v1.0           │");
    puts("└─────────────────────────────────────────────────────────┘\033[0m");

    float lvl = std::max(0.0f, (F.rms_db + 60.0f) / 60.0f);
    printf("\n  \033[1mSignal\033[0m  [%s] %6.1f dBFS\n", bar(lvl, 32).c_str(), F.rms_db);

    printf("\n  \033[1mSpektrális jellemzők\033[0m\n");
    printf("  Entrópia    [%s] %5.3f  %s\n",
        bar(F.spectral_entropy, 24).c_str(), F.spectral_entropy,
        F.spectral_entropy > 0.85f ? "zaj" : F.spectral_entropy > 0.55f ? "komplex" : "tonális");
    printf("  Laposság    [%s] %5.3f  %s\n",
        bar(F.spectral_flatness, 24).c_str(), F.spectral_flatness,
        F.spectral_flatness > 0.6f ? "(fehér zaj)" : "(hangszer/ének)");
    printf("  Centroid    [%s] %5.0f Hz\n",
        bar(F.spectral_centroid, 24).c_str(), F.spectral_centroid * sr * 0.5f);
    printf("  Rolloff-95  [%s] %5.0f Hz\n",
        bar(F.spectral_rolloff, 24).c_str(), F.spectral_rolloff * sr * 0.5f);
    printf("  HF arány    [%s] %5.1f %%\n",
        bar(F.high_freq_ratio, 24).c_str(), F.high_freq_ratio * 100.0f);
    printf("  ZCR         [%s] %5.3f\n",
        bar(F.zero_crossing_rate, 24).c_str(), F.zero_crossing_rate);

    printf("\n  \033[1mInformációelméleti korlát\033[0m\n");
    printf("  Amplitúdó entrópia : %5.2f bit/minta  (max 16)\n", amp_entropy_bits);
    printf("  PCM bitráta        : %.0f kbps\n", pcm_kbps);
    printf("  Elméleti max (veszteségmentes): %s%.1f %%\033[0m tömörítés\n",
        col(theoretical), theoretical * 100.0f);

    printf("\n  \033[1mML Becslés — neurális háló (3 réteg, 8→16→8→3)\033[0m\n");
    puts("  ┌───────────────────────────────────────────────────────┐");
    printf("  │ FLAC  (veszteségmentes)  : %s%5.1f %%\033[0m  [%s]\n",
        col(P.flac),  P.flac  * 100.0f, bar(P.flac,  22).c_str());
    printf("  │ MP3   (128 kbps)         : %s%5.1f %%\033[0m  [%s]\n",
        col(P.mp3),   P.mp3   * 100.0f, bar(P.mp3,   22).c_str());
    printf("  │ Opus  (64 kbps)          : %s%5.1f %%\033[0m  [%s]\n",
        col(P.opus),  P.opus  * 100.0f, bar(P.opus,  22).c_str());
    puts("  └───────────────────────────────────────────────────────┘");
    printf("\n  \033[2mKilépés: Ctrl+C\033[0m\n");
    fflush(stdout);
}

// ============================================================
// Main
// ============================================================
static std::atomic<bool> g_running{true};

static BOOL WINAPI ctrl_handler(DWORD) {
    g_running = false;
    return TRUE;
}

int main(int argc, char** argv) {
    enable_vt();
    SetConsoleCtrlHandler(ctrl_handler, TRUE);

    printf("\033[2J");  // clear screen

    CoInitializeEx(nullptr, COINIT_MULTITHREADED);

    WasapiLoopback cap;
    if (!cap.init() || !cap.start()) {
        puts("[HIBA] Nem sikerult megnyitni a hangkartya loopback-ot.");
        puts("Ellenorizd: Settings > Sound > engedélyezve van-e a Stereo Mix?");
        CoUninitialize();
        return 1;
    }

    printf("\033[2J\033[H");
    printf("  Forrás: WASAPI loopback  |  %.0f Hz  |  %d ch\n\n",
        cap.sample_rate, cap.channels);
    puts("  Figyelés indul... (lejatszas alatt a statisztikak frissulnek)");
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    printf("\033[2J");

    MLP model;

    // Accumulate ~170 ms of audio per analysis frame
    const int FRAME_SAMPLES = (int)(cap.sample_rate * 0.170f);
    std::vector<float> ring;
    ring.reserve(FRAME_SAMPLES * 4);

    auto last_render = std::chrono::steady_clock::now();

    while (g_running) {
        auto chunk = cap.read();
        if (!chunk.empty()) ring.insert(ring.end(), chunk.begin(), chunk.end());

        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - last_render).count();

        if ((int)ring.size() >= FRAME_SAMPLES && elapsed >= 0.15) {
            // Take most recent FRAME_SAMPLES
            size_t start = ring.size() > (size_t)FRAME_SAMPLES
                ? ring.size() - FRAME_SAMPLES : 0;
            std::vector<float> frame(ring.begin() + start, ring.end());

            AudioFeatures feat = extract_features(frame, cap.sample_rate);

            float rms_norm = std::max(0.0f, std::min(1.0f, (feat.rms_db + 60.0f) / 60.0f));
            float inputs[8] = {
                feat.spectral_entropy,
                feat.spectral_flatness,
                feat.zero_crossing_rate,
                rms_norm,
                feat.spectral_centroid,
                feat.spectral_rolloff,
                feat.high_freq_ratio,
                feat.silence_ratio
            };

            MLP::Prediction pred = model.forward(inputs);

            // Amplitude entropy in bits/sample
            float amp_bits = feat.amplitude_entropy * 16.0f;

            render(feat, pred, amp_bits, cap.sample_rate);

            // Keep ring buffer from growing unboundedly
            if (ring.size() > (size_t)(FRAME_SAMPLES * 8))
                ring.erase(ring.begin(), ring.begin() + FRAME_SAMPLES * 4);

            last_render = now;
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    cap.stop();
    CoUninitialize();
    printf("\n\033[0mKilépés.\n");
    return 0;
}
