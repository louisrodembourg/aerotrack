#include "pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#if defined(__SSE4_1__)
#include <smmintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace aerotrack {

namespace {

constexpr float kMaxWh = 7680.f;  // Ultralytics: class offset for class-aware NMS
constexpr int kMaxNms = 30000;    // Ultralytics: candidates kept before NMS
constexpr uint8_t kPad = 114;
constexpr int kCn = 3;  // BGR

// Python's round(): half to even, as std::nearbyint in the default rounding mode.
int py_round(double v) { return static_cast<int>(std::nearbyint(v)); }

int16_t coef(float v) {  // saturate_cast<short>(v * INTER_RESIZE_COEF_SCALE)
  long r = std::lrint(v * kCoefScale);
  return static_cast<int16_t>(std::clamp<long>(r, INT16_MIN, INT16_MAX));
}

}  // namespace

Letterbox letterbox_params(int h, int w, int size) {
  double r = std::min(static_cast<double>(size) / h, static_cast<double>(size) / w);
  Letterbox lb{};
  lb.new_w = std::max(py_round(w * r), 1);
  lb.new_h = std::max(py_round(h * r), 1);
  lb.left = py_round((size - lb.new_w) / 2.0 - 0.1);
  lb.top = py_round((size - lb.new_h) / 2.0 - 0.1);
  return lb;
}

// Same taps as OpenCV's resizeGeneric. A column past the last one is clamped with a zero
// weight, which reproduces OpenCV's own border handling (it then uses the last column alone).
ResizeTaps resize_taps(int sh, int sw, int dh, int dw) {
  // cv::resize: inv_scale = dsize / ssize, scale = 1 / inv_scale.
  double scale_x = 1. / (static_cast<double>(dw) / sw);
  double scale_y = 1. / (static_cast<double>(dh) / sh);
  ResizeTaps t;
  t.x0.resize(dw), t.x1.resize(dw), t.ax0.resize(dw), t.ax1.resize(dw);
  for (int dx = 0; dx < dw; ++dx) {
    float fx = static_cast<float>((dx + 0.5) * scale_x - 0.5);
    int sx = static_cast<int>(std::floor(fx));
    fx -= sx;
    if (sx < 0) fx = 0, sx = 0;
    if (sx >= sw - 1) fx = 0, sx = sw - 1;
    t.x0[dx] = sx, t.x1[dx] = std::min(sx + 1, sw - 1);
    t.ax0[dx] = coef(1.f - fx), t.ax1[dx] = coef(fx);
  }
  t.y0.resize(dh), t.y1.resize(dh), t.by0.resize(dh), t.by1.resize(dh);
  for (int dy = 0; dy < dh; ++dy) {
    float fy = static_cast<float>((dy + 0.5) * scale_y - 0.5);
    int sy = static_cast<int>(std::floor(fy));
    fy -= sy;
    // Rows are clamped to the image; the weights are not (OpenCV's resizeGeneric).
    t.y0[dy] = std::clamp(sy, 0, sh - 1), t.y1[dy] = std::clamp(sy + 1, 0, sh - 1);
    t.by0[dy] = coef(1.f - fy), t.by1[dy] = coef(fy);
  }
  return t;
}

namespace {

// One source row resized horizontally: 3 x dw sums s[x0] * ax0 + s[x1] * ax1, unrounded.
void hresize_row_scalar(const uint8_t* s, const ResizeTaps& t, int from, int dw, int* d) {
  for (int dx = from; dx < dw; ++dx)
    for (int c = 0; c < kCn; ++c)
      d[dx * kCn + c] = s[t.x0[dx] * kCn + c] * t.ax0[dx] + s[t.x1[dx] * kCn + c] * t.ax1[dx];
}

// The same sums with one 4-lane multiply-add per output pixel: bytes are paired per channel,
// (left, right), and multiplied by the pair of weights. SSE4.1 on x86, NEON on Arm (Jetson,
// Mac), the plain loop elsewhere.
void hresize_row(const uint8_t* s, const ResizeTaps& t, int sw, int dw, int* d) {
  int dx = 0;
#if defined(__SSE4_1__) || defined(__ARM_NEON)
  // Each step loads 8 bytes at the left tap and stores 4 ints, the last one overwritten by
  // the next pixel. Both must stay inside the row: the plain loop finishes it.
  const int last_load = sw * kCn - 8;
#if defined(__SSE4_1__)
  const __m128i pair = _mm_setr_epi8(0, -1, 3, -1, 1, -1, 4, -1, 2, -1, 5, -1, -1, -1, -1, -1);
  for (; dx < dw - 1 && t.x0[dx] * kCn <= last_load; ++dx) {
    __m128i px = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + t.x0[dx] * kCn));
    __m128i w = _mm_set1_epi32((static_cast<int>(t.ax1[dx]) << 16) | t.ax0[dx]);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + dx * kCn),
                     _mm_madd_epi16(_mm_shuffle_epi8(px, pair), w));
  }
#else
  for (; dx < dw - 1 && t.x0[dx] * kCn <= last_load; ++dx) {
    int16x8_t px = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(s + t.x0[dx] * kCn)));
    int16x4_t left = vget_low_s16(px), right = vget_low_s16(vextq_s16(px, px, 3));
    vst1q_s32(d + dx * kCn, vmlal_n_s16(vmull_n_s16(left, t.ax0[dx]), right, t.ax1[dx]));
  }
#endif
#endif
  hresize_row_scalar(s, t, dx, dw, d);
}

template <typename HRow>
void resize_rows(const uint8_t* src, int sw, const ResizeTaps& t, uint8_t* dst, int stride, int dh,
                 int dw, HRow hrow) {
  // Each horizontally resized source row is computed once and kept while rows need it:
  // two slots, the bottom row of one output row is often the top row of the next.
  const int n = dw * kCn;
  std::vector<int> buf(2 * static_cast<size_t>(n));
  int* slot[2] = {buf.data(), buf.data() + n};
  int cached[2] = {-1, -1};
  for (int dy = 0; dy < dh; ++dy) {
    const int y[2] = {t.y0[dy], t.y1[dy]};
    if (cached[1] == y[0] && cached[0] != y[0]) {
      std::swap(slot[0], slot[1]);
      std::swap(cached[0], cached[1]);
    }
    for (int k = 0; k < 2; ++k)
      if (cached[k] != y[k]) {
        hrow(src + static_cast<size_t>(y[k]) * sw * kCn, slot[k]);
        cached[k] = y[k];
      }
    const int *__restrict__ s0 = slot[0], *__restrict__ s1 = slot[1];
    uint8_t* __restrict__ d = dst + static_cast<size_t>(dy) * stride;
    const int b0 = t.by0[dy], b1 = t.by1[dy];
    for (int x = 0; x < n; ++x)  // vectorised by the compiler
      d[x] = static_cast<uint8_t>(resize_round(s0[x] * b0 + s1[x] * b1));
  }
}

}  // namespace

void resize_linear(const uint8_t* src, int sh, int sw, uint8_t* dst, int stride, int dh, int dw,
                   bool scalar) {
  const ResizeTaps t = resize_taps(sh, sw, dh, dw);
  if (scalar)
    resize_rows(src, sw, t, dst, stride, dh, dw,
                [&](const uint8_t* s, int* d) { hresize_row_scalar(s, t, 0, dw, d); });
  else
    resize_rows(src, sw, t, dst, stride, dh, dw,
                [&](const uint8_t* s, int* d) { hresize_row(s, t, sw, dw, d); });
}

void letterbox(const uint8_t* src, int h, int w, int size, uint8_t* dst, bool scalar) {
  const Letterbox lb = letterbox_params(h, w, size);
  const size_t stride = static_cast<size_t>(size) * kCn;
  const size_t row = static_cast<size_t>(lb.new_w) * kCn, left = static_cast<size_t>(lb.left) * kCn;
  uint8_t* img = dst + lb.top * stride + left;  // resized in place: no intermediate image
  if (lb.new_w != w || lb.new_h != h)
    resize_linear(src, h, w, img, static_cast<int>(stride), lb.new_h, lb.new_w, scalar);
  else
    for (int y = 0; y < h; ++y) std::memcpy(img + y * stride, src + y * row, row);
  // Padding only where there is no image.
  std::memset(dst, kPad, lb.top * stride);
  std::memset(dst + (lb.top + lb.new_h) * stride, kPad, (size - lb.top - lb.new_h) * stride);
  if (row < stride)
    for (int y = lb.top; y < lb.top + lb.new_h; ++y) {
      std::memset(dst + y * stride, kPad, left);
      std::memset(dst + y * stride + left + row, kPad, stride - left - row);
    }
}

namespace {

struct NmsBoxes {  // sorted by descending score
  std::vector<float> x1, y1, x2, y2, area;
  explicit NmsBoxes(size_t m) : x1(m), y1(m), x2(m), y2(m), area(m) {}
};

// Mark every box after i whose IoU with box i exceeds `iou`.
void suppress_scalar(const NmsBoxes& b, size_t i, double iou, int* suppressed) {
  for (size_t j = i + 1; j < b.area.size(); ++j) {
    if (suppressed[j]) continue;
    float w = std::max(0.f, std::min(b.x2[i], b.x2[j]) - std::max(b.x1[i], b.x1[j]));
    float h = std::max(0.f, std::min(b.y2[i], b.y2[j]) - std::max(b.y1[i], b.y1[j]));
    float inter = w * h;
    if (inter / (b.area[i] + b.area[j] - inter) > iou) suppressed[j] = 1;
  }
}

// The same without a branch per box, so that the compiler vectorises it: skipping the boxes
// already suppressed cost more in mispredicted branches than computing their IoU. The largest
// float not above `iou` gives the same comparison without leaving single precision.
// Crowded frames spend their postprocessing here (kept boxes x candidates).
void suppress(const NmsBoxes& b, size_t i, double iou, int* __restrict__ suppressed) {
  float thr = static_cast<float>(iou);
  if (static_cast<double>(thr) > iou) thr = std::nextafter(thr, -1.f);
  const float xi1 = b.x1[i], yi1 = b.y1[i], xi2 = b.x2[i], yi2 = b.y2[i], area = b.area[i];
  const float *__restrict__ x1 = b.x1.data(), *__restrict__ y1 = b.y1.data();
  const float *__restrict__ x2 = b.x2.data(), *__restrict__ y2 = b.y2.data();
  const float* __restrict__ areas = b.area.data();
  const size_t m = b.area.size();
  for (size_t j = i + 1; j < m; ++j) {
    float w = std::max(0.f, std::min(xi2, x2[j]) - std::max(xi1, x1[j]));
    float h = std::max(0.f, std::min(yi2, y2[j]) - std::max(yi1, y1[j]));
    float inter = w * h;
    suppressed[j] |= inter / (area + areas[j] - inter) > thr;
  }
}

}  // namespace

std::vector<float> postprocess(const float* raw, int channels, int n, int size, int h0, int w0,
                               float conf, double iou, int max_det, bool scalar) {
  const int nc = channels - 4;
  struct Cand {
    float x1, y1, x2, y2, score, cls;
  };
  std::vector<Cand> cand;
  for (int i = 0; i < n; ++i) {
    int best = 0;
    float score = raw[4 * n + i];
    for (int c = 1; c < nc; ++c) {  // first maximum, as torch.max
      float v = raw[(4 + c) * n + i];
      if (v > score) score = v, best = c;
    }
    if (!(score > conf)) continue;
    float cx = raw[i], cy = raw[n + i], hw = raw[2 * n + i] / 2, hh = raw[3 * n + i] / 2;
    cand.push_back({cx - hw, cy - hh, cx + hw, cy + hh, score, static_cast<float>(best)});
  }
  // Candidates by descending score; Ultralytics first caps their number.
  std::vector<int> order(cand.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](int a, int b) { return cand[a].score > cand[b].score; });
  if (order.size() > kMaxNms) order.resize(kMaxNms);

  // torchvision.ops.nms on boxes offset by class (class-aware), float arithmetic.
  const size_t m = order.size();
  NmsBoxes box(m);
  for (size_t k = 0; k < m; ++k) {
    const Cand& c = cand[order[k]];
    float off = c.cls * kMaxWh;
    box.x1[k] = c.x1 + off, box.y1[k] = c.y1 + off, box.x2[k] = c.x2 + off, box.y2[k] = c.y2 + off;
    box.area[k] = (box.x2[k] - box.x1[k]) * (box.y2[k] - box.y1[k]);
  }
  std::vector<int> suppressed(m, 0);
  std::vector<int> keep;
  for (size_t i = 0; i < m && static_cast<int>(keep.size()) < max_det; ++i) {
    if (suppressed[i]) continue;
    keep.push_back(static_cast<int>(i));
    (scalar ? suppress_scalar : suppress)(box, i, iou, suppressed.data());
  }

  // scale_boxes: remove the letterbox padding, undo the per-axis gain, clip.
  Letterbox lb = letterbox_params(h0, w0, size);
  const float gx = static_cast<float>(static_cast<double>(lb.new_w) / w0);
  const float gy = static_cast<float>(static_cast<double>(lb.new_h) / h0);
  const float px = static_cast<float>(lb.left), py = static_cast<float>(lb.top);
  std::vector<float> out;
  out.reserve(keep.size() * 6);
  for (int k : keep) {
    const Cand& c = cand[order[k]];
    out.push_back(std::clamp((c.x1 - px) / gx, 0.f, static_cast<float>(w0)));
    out.push_back(std::clamp((c.y1 - py) / gy, 0.f, static_cast<float>(h0)));
    out.push_back(std::clamp((c.x2 - px) / gx, 0.f, static_cast<float>(w0)));
    out.push_back(std::clamp((c.y2 - py) / gy, 0.f, static_cast<float>(h0)));
    out.push_back(c.score);
    out.push_back(c.cls);
  }
  return out;
}

}  // namespace aerotrack
