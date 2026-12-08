// GPU verification of gate-free VSA routing (3D local neighborhood force-keep + skip softmax writeback) and
// Sol-Attn centroid residual LSE merge (dit_vsa_residual_merge) on Apple9 (M4) and Apple10 (M5) GPUs:
//   1. Routing: every 3x3x3 local neighbor tile is retained in ascending order even under adversarial scores, and
//      skip-softmax (flags & 8) leaves the routing score matrix unmodified.
//   2. Identity oracle: when K and V are constant inside each video tile (including 3-axis partial boundary tiles
//      and a large non-zero per-head key mean), Sparse + Sol Centroid Residual matches Dense Attention up to int8/bf16
//      quantization noise while leaving dense prefix rows untouched.
#include "TestChecks.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/video/VsaABI.h"
#include "video/metal/DeviceProfile.hpp"
#include "video/metal/Encoder.hpp"
#include "video/model/MemoryPlan.hpp"
#include "video/ops/Geometry.hpp"
#include "video/ops/VsaAttention.hpp"
#include "video/ops/VsaTable.hpp"
#include "video/ops/WindowAttention.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <iostream>
#include <random>
#include <set>
#include <vector>

namespace {

using splash::test::require;
using namespace splash;
using namespace splash::video;

uint16_t f32ToF16(float x) {
  __fp16 h = static_cast<__fp16>(x);
  uint16_t bits;
  std::memcpy(&bits, &h, 2);
  return bits;
}

float bf16ToF32(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

void checkLocalNeighborhoodRouting(metal::MetalBackend &backend) {
  // 4x4x4 tile grid (64 video tiles), sparsity 0.5 -> topk = 32 >= 27 (max 3x3x3 neighborhood)
  ops::SequenceLayout lay;
  lay.text = 16;
  lay.audio = 16;
  lay.frames = 16;
  lay.gridH = 16;
  lay.gridW = 16;
  lay.tokensPerFrame = 256;
  lay.tailPad = H3_VSA_TILE;

  ops::VsaSpec spec;
  spec.dense = true;
  spec.trainingFreeSparsity = 0.5;
  spec.localRadiusT = 1;
  spec.localRadiusHW = 1;

  ops::VsaTable table(lay, spec);
  table.upload(backend);
  model::MemoryPlan plan(backend, lay, 0, &table);

  ops::AttentionBuffers attn;
  attn.qHalf = plan.view(model::Tensor::QueryHalf);
  attn.kHalf = plan.view(model::Tensor::KeyHalf);
  attn.v = plan.view(model::Tensor::Value);
  attn.rows = lay.rows();
  attn.paddedRows = lay.paddedRows();

  ops::VsaBuffers vb;
  vb.pooledQ = plan.view(model::Tensor::PooledQ);
  vb.pooledK = plan.view(model::Tensor::PooledK);
  vb.pooledV = plan.view(model::Tensor::PooledV);
  vb.outC = plan.view(model::Tensor::OutC);
  vb.selected = plan.view(model::Tensor::Selected);
  vb.scores = plan.view(model::Tensor::VsaScores);

  // Fill Q/K with adversarial vectors: anti-parallel to self so raw dot products favor far tiles
  const int32_t Tp = table.paddedTiles(), V = table.videoTiles();
  auto *pq = static_cast<float *>(vb.pooledQ.contents());
  auto *pk = static_cast<float *>(vb.pooledK.contents());
  std::mt19937 rng(7);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (int32_t h = 0; h < H3_DIT_HEADS; ++h)
    for (int32_t j = 0; j < V; ++j)
      for (int32_t d = 0; d < H3_DIT_HEAD_DIM; ++d) {
        const float x = dist(rng);
        pq[(size_t(h) * Tp + j) * H3_DIT_HEAD_DIM + d] = x;
        pk[(size_t(h) * Tp + j) * H3_DIT_HEAD_DIM + d] = -x;
      }
  // Stamp sentinel in prefix score rows to verify skip-softmax (flags & 8) does not touch them
  auto *sc = static_cast<float *>(vb.scores.contents());
  const float sentinel = -1234.5f;
  for (int32_t j = 0; j < Tp; ++j) sc[size_t(V) * Tp + j] = sentinel;

  {
    Encoder e(backend);
    ops::vsaRoute(e, table, attn, vb, false);
    (void)run(backend, e);
  }

  for (int32_t j = 0; j < Tp; ++j)
    require(sc[size_t(V) * Tp + j] == sentinel, "skip-softmax routing must not overwrite prefix score rows");
  // Video rows [0, V) have anti-parallel Q/K on the diagonal, so raw score[qt][qt] < 0; softmax would overwrite >= 0.
  for (int32_t h : {0, H3_DIT_HEADS - 1})
    for (int32_t qt = 0; qt < V; ++qt) {
      const float diagScore = sc[(size_t(h) * Tp + qt) * Tp + qt];
      require(diagScore < 0.0f, "skip-softmax routing must not overwrite video score rows with softmax");
    }

  const auto *sel = static_cast<const int32_t *>(vb.selected.contents());
  const int32_t topk = table.topk(), tH = table.tilesH(), tW = table.tilesW(), plane = tH * tW;
  for (int32_t h : {0, 17, H3_DIT_HEADS - 1}) {
    for (int32_t qt = 0; qt < V; ++qt) {
      const int32_t *row = sel + (size_t(h) * V + qt) * topk;
      std::set<int32_t> picked;
      for (int32_t u = 0; u < topk; ++u) {
        require(row[u] >= 0 && row[u] < V, "selected tile out of range");
        if (u > 0) require(row[u] > row[u - 1], "selected tiles must be strictly ascending");
        picked.insert(row[u]);
      }
      const int32_t qtT = qt / plane, qtH = (qt % plane) / tW, qtW = qt % tW;
      for (int32_t dt = -1; dt <= 1; ++dt)
        for (int32_t dh = -1; dh <= 1; ++dh)
          for (int32_t dw = -1; dw <= 1; ++dw) {
            const int32_t nt = qtT + dt, nh = qtH + dh, nw = qtW + dw;
            if (nt < 0 || nt >= table.tilesT() || nh < 0 || nh >= tH || nw < 0 || nw >= tW) continue;
            const int32_t nb = (nt * tH + nh) * tW + nw;
            require(picked.count(nb) == 1, std::format("head {} tile {} missing 3D local neighbor {}", h, qt, nb));
          }
    }
  }
}

void checkSolResidualIdentity(metal::MetalBackend &backend, const device::Profile &prof) {
  // Partial boundary tiles on all 3 axes: F=10, GH=6, GW=6 -> 3x2x2 = 12 video tiles (sizes 64, 32, 16, 8)
  ops::SequenceLayout lay;
  lay.text = 20;
  lay.audio = 36;
  lay.frames = 10;
  lay.gridH = 6;
  lay.gridW = 6;
  lay.tokensPerFrame = 36;
  lay.tailPad = H3_VSA_TILE;

  ops::VsaSpec spec;
  spec.dense = true;
  spec.trainingFreeSparsity = 0.75;  // keep 3 of 12 video tiles
  spec.localRadiusT = 0;
  spec.localRadiusHW = 0;
  spec.solResidual = true;

  ops::VsaTable table(lay, spec);
  table.upload(backend);
  model::MemoryPlan plan(backend, lay, 0, &table);

  ops::AttentionBuffers attn;
  attn.qHalf = plan.view(model::Tensor::QueryHalf);
  attn.kHalf = plan.view(model::Tensor::KeyHalf);
  attn.v = plan.view(model::Tensor::Value);
  attn.qInt8 = plan.view(model::Tensor::QueryInt8);
  attn.kInt8 = plan.view(model::Tensor::KeyInt8);
  attn.qScale = plan.view(model::Tensor::QueryScale);
  attn.kScale = plan.view(model::Tensor::KeyScale);
  attn.keyMean = plan.view(model::Tensor::KeyMean);
  attn.keyMeanPartial = plan.view(model::Tensor::KeyMeanPartial);
  attn.rows = lay.rows();
  attn.paddedRows = lay.paddedRows();

  ops::VsaBuffers vb;
  vb.pooledQ = plan.view(model::Tensor::PooledQ);
  vb.pooledK = plan.view(model::Tensor::PooledK);
  vb.pooledV = plan.view(model::Tensor::PooledV);
  vb.outC = plan.view(model::Tensor::OutC);
  vb.selected = plan.view(model::Tensor::Selected);
  vb.scores = plan.view(model::Tensor::VsaScores);
  vb.lse = plan.view(model::Tensor::VsaLse);

  const int32_t M = lay.rows(), Spad = lay.paddedRows(), H = H3_DIT_HEADS, D = H3_DIT_HEAD_DIM;
  auto *qh = static_cast<uint16_t *>(attn.qHalf.contents());
  auto *kh = static_cast<uint16_t *>(attn.kHalf.contents());
  auto *vh = static_cast<uint16_t *>(attn.v.contents());

  std::mt19937 rng(12345);
  std::normal_distribution<float> dist(0.0f, 0.8f);
  std::normal_distribution<float> kBiasDist(0.0f, 1.5f);  // large per-head key mean to verify centering

  const auto &tw = table.tileWords();
  for (int32_t h = 0; h < H; ++h) {
    std::vector<float> kBias(D);
    for (int32_t d = 0; d < D; ++d) kBias[d] = kBiasDist(rng);
    for (int32_t j = 0; j < table.tiles(); ++j) {
      const int32_t r0 = tw[2 * j], nr = tw[2 * j + 1];
      std::vector<uint16_t> kt(D), vt(D);
      for (int32_t d = 0; d < D; ++d) {
        kt[d] = f32ToF16(dist(rng) + kBias[d]);
        vt[d] = f32ToF16(dist(rng));
      }
      for (int32_t r = r0; r < r0 + nr; ++r) {
        const size_t base = (size_t(h) * Spad + r) * D;
        for (int32_t d = 0; d < D; ++d) {
          qh[base + d] = f32ToF16(dist(rng));
          if (j < table.videoTiles()) {
            kh[base + d] = kt[d];
            vh[base + d] = vt[d];
          } else {
            kh[base + d] = f32ToF16(dist(rng) + kBias[d]);
            vh[base + d] = f32ToF16(dist(rng));
          }
        }
      }
    }
  }

  auto outDense = allocate(backend, uint64_t(M) * H3_DIT_INNER * 2, "out_dense");
  auto outNoRes = allocate(backend, uint64_t(M) * H3_DIT_INNER * 2, "out_nores");
  // Use the production AttentionOut slab (aliases Slab::RawK with VsaScores) to verify lifetime safety in situ.
  const BufferView outRes = plan.view(model::Tensor::AttentionOut);

  {
    Encoder e(backend);
    ops::quantize(e, attn);
    ops::vsaAttention(e, prof, table, attn, {}, {}, vb, outDense, true);
    (void)run(backend, e);
  }
  {
    Encoder e(backend);
    ops::vsaPool(e, table, attn, {}, {}, {}, vb);
    ops::vsaRoute(e, table, attn, vb, false);
    ops::vsaAttention(e, prof, table, attn, {}, {}, vb, outNoRes, false);
    (void)run(backend, e);
  }
  // Stamp VsaLse with sentinel to verify bit4 writes every video row and leaves prefix/padding untouched.
  auto *lsePtr = static_cast<float *>(vb.lse.contents());
  const float lseSentinel = -999.0f;
  for (size_t i = 0; i < size_t(H) * Spad * 2; ++i) lsePtr[i] = lseSentinel;
  {
    Encoder e(backend);
    ops::vsaPool(e, table, attn, {}, {}, {}, vb);
    ops::vsaRoute(e, table, attn, vb, false);
    ops::vsaAttention(e, prof, table, attn, {}, {}, vb, outRes, false);
    ops::vsaResidualMerge(e, table, attn, vb, outRes);
    (void)run(backend, e);
  }

  for (int32_t h = 0; h < H; ++h) {
    for (int32_t r = 0; r < table.videoRows(); ++r) {
      const float mVal = lsePtr[(size_t(h) * Spad + r) * 2];
      const float lVal = lsePtr[(size_t(h) * Spad + r) * 2 + 1];
      require(std::isfinite(mVal) && std::isfinite(lVal) && lVal > 0.0f,
              std::format("LSE missing or invalid at head {} video row {}", h, r));
    }
    for (int32_t r = table.videoRows(); r < Spad; ++r) {
      const float mVal = lsePtr[(size_t(h) * Spad + r) * 2];
      const float lVal = lsePtr[(size_t(h) * Spad + r) * 2 + 1];
      require(mVal == lseSentinel && lVal == lseSentinel,
              std::format("LSE unexpectedly modified at head {} non-video row {}", h, r));
    }
  }

  auto relRmsRange = [&](const BufferView &buf, int32_t r0, int32_t r1) {
    const auto *ref = static_cast<const uint16_t *>(outDense.contents());
    const auto *got = static_cast<const uint16_t *>(buf.contents());
    double sumSqErr = 0.0, sumSqRef = 0.0;
    for (int32_t r = r0; r < r1; ++r)
      for (int32_t c = 0; c < H3_DIT_INNER; ++c) {
        const size_t i = size_t(r) * H3_DIT_INNER + c;
        const double a = bf16ToF32(ref[i]), b = bf16ToF32(got[i]);
        sumSqErr += (a - b) * (a - b);
        sumSqRef += a * a;
      }
    return std::sqrt(sumSqErr / sumSqRef);
  };

  const double errNoRes = relRmsRange(BufferView(outNoRes), 0, table.videoRows());
  const double errRes = relRmsRange(outRes, 0, table.videoRows());
  const double errPrefix = relRmsRange(outRes, table.videoRows(), M);
  require(errRes < 0.02 && errRes < errNoRes * 0.1,
          std::format("Sol residual relRMS {:.4f} did not match dense identity (noRes {:.4f})", errRes, errNoRes));
  require(errPrefix < 1e-6, std::format("prefix rows altered by residual merge (relRMS {:.6f})", errPrefix));
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 2, "usage: video-vsa-residual METALLIB");
      if (splash::metal::probeDeviceCapabilities().appleGpuFamily < 9) {
        std::cout << "video_vsa_residual_metal_test: SKIP (needs an Apple9+ GPU)\n";
        return 0;
      }
      metal::MetalBackend backend(argv[1]);
      ops::checkRegisterLayout(backend);
      const auto &prof = device::selectProfile(backend.capabilities());
      checkLocalNeighborhoodRouting(backend);
      checkSolResidualIdentity(backend, prof);
      std::cout << "video_vsa_residual_metal_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "video_vsa_residual_metal_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}
