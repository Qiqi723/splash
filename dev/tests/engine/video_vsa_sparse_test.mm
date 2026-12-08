// Training-free sparse VSA table policy and activation memory plan (video/ops/VsaTable.hpp,
// video/model/MemoryPlan.hpp), on the CPU: decoupling gate-free weights from sparse routing,
// per-step/per-block dense protection, and exact slab sizing for gate-free routing and Sol LSE.
#include "TestChecks.hpp"
#include "metal/abi/video/Layout.h"
#include "metal/abi/video/VsaABI.h"
#include "video/model/MemoryPlan.hpp"
#include "video/ops/Geometry.hpp"
#include "video/ops/VsaTable.hpp"

#include <cmath>
#include <iostream>
#include <limits>

namespace {

using splash::test::rejects;
using splash::test::require;
using namespace splash::video;

ops::SequenceLayout make480pLayout() {
  const auto g = ops::VideoGeometry::of(107, 832, 480);  // 4 s, F=32, 15x26 grid
  ops::SequenceLayout lay;
  lay.text = 32;
  lay.cond = 0;
  lay.condAudio = 0;
  lay.audio = g.audioRows;
  lay.frames = g.latentFrames;
  lay.gridH = g.gridH;
  lay.gridW = g.gridW;
  lay.tokensPerFrame = g.tokensPerFrame;
  lay.tailPad = H3_VSA_TILE;
  return lay;
}

void checkDefaultDenseAndTrainedVsa() {
  const ops::SequenceLayout lay = make480pLayout();

  // Default pika-6 (dense, gate-free, no training-free sparsity)
  ops::VsaSpec denseSpec;
  denseSpec.dense = true;
  denseSpec.sparsity = 0.0;
  const ops::VsaTable denseTab(lay, denseSpec);
  require(!denseTab.hasCompressionGate(), "dense pika-6 must have no compression gate");
  require(!denseTab.hasSparseRouting(), "default dense pika-6 must not enable sparse routing");
  require(denseTab.density() == 1.0, "default dense pika-6 must report density 1.0");
  for (int step = 0; step < 6; ++step)
    for (int b = 0; b < H3_DIT_BLOCKS; ++b)
      require(denseTab.shouldRunDense(step, b, b == 45), "default dense pika-6 must run dense everywhere");

  // Trained VSA student (fasth3-4: has compression gate, always sparse)
  ops::VsaSpec vsaSpec;
  vsaSpec.dense = false;
  vsaSpec.sparsity = 0.9;
  const ops::VsaTable vsaTab(lay, vsaSpec);
  require(vsaTab.hasCompressionGate(), "trained VSA must have compression gate");
  require(vsaTab.hasSparseRouting(), "trained VSA must enable sparse routing");
  require(vsaTab.density() < 0.2, "trained VSA at 0.9 sparsity must have low density");
  for (int step = 0; step < 4; ++step)
    for (int b = 0; b < H3_DIT_BLOCKS; ++b)
      require(!vsaTab.shouldRunDense(step, b, b == 45), "trained VSA must not switch to dense");
}

void checkTrainingFreeSparsePolicy() {
  const ops::SequenceLayout lay = make480pLayout();

  ops::VsaSpec spec;
  spec.dense = true;
  spec.sparsity = 0.0;
  spec.trainingFreeSparsity = 0.75;
  spec.denseSteps = 2;
  spec.densePrefixBlocks = 2;
  spec.denseSuffixBlocks = 1;
  spec.denseQkFix = true;
  spec.localRadiusT = 1;
  spec.localRadiusHW = 1;

  const ops::VsaTable tab(lay, spec);
  require(!tab.hasCompressionGate(), "training-free pika-6 must remain gate-free");
  require(tab.hasSparseRouting(), "training-free pika-6 must enable sparse routing");
  require(tab.tilesT() == 8 && tab.tilesH() == 4 && tab.tilesW() == 7, "480p 4s tile grid must be 8x4x7");
  require(tab.videoTiles() == 224, "8x4x7 grid must have 224 video tiles");
  require(tab.topk() == 56, "0.75 sparsity on 224 tiles must keep topk=56");
  require(tab.density() > 0.25 && tab.density() < 0.35, "sparse density must reflect topk + dense prefix");
  require(tab.denseItems() > 0, "dense chunks must still be built for protected steps/blocks");

  // Step protection: steps 0 and 1 always dense
  for (int step = 0; step < 2; ++step)
    for (int b = 0; b < H3_DIT_BLOCKS; ++b)
      require(tab.shouldRunDense(step, b, false), "protected dense steps must run dense");

  // Block protection on step >= 2
  require(tab.shouldRunDense(2, 0, false), "prefix block 0 must run dense");
  require(tab.shouldRunDense(2, 1, false), "prefix block 1 must run dense");
  require(!tab.shouldRunDense(2, 2, false), "block 2 must run sparse");
  require(!tab.shouldRunDense(2, 44, false), "block 44 must run sparse");
  require(tab.shouldRunDense(2, 45, true), "QKFIX block 45 must run dense when denseQkFix=true");
  require(!tab.shouldRunDense(2, 45, false), "non-QKFIX block 45 must run sparse");
  require(tab.shouldRunDense(2, 49, false), "suffix block 49 must run dense");

  // MemoryPlan sizing: gate-free sparse must not allocate Gate/OutC, and VsaLse only when solResidual=true
  ops::VsaSpec trainedSpec;
  trainedSpec.dense = false;
  trainedSpec.sparsity = 0.75;
  const ops::VsaTable trainedTab(lay, trainedSpec);

  ops::VsaSpec resSpec = spec;
  resSpec.solResidual = true;
  const ops::VsaTable resTab(lay, resSpec);

  const size_t bytesTrained = model::MemoryPlan::bytesFor(lay, 0, &trainedTab);
  const size_t bytesTf = model::MemoryPlan::bytesFor(lay, 0, &tab);
  const size_t bytesTfRes = model::MemoryPlan::bytesFor(lay, 0, &resTab);
  require(bytesTf < bytesTrained, "gate-free sparse plan must use less memory than gated VSA (no Gate/OutC)");
  const size_t expectedLseBytes = size_t(H3_DIT_HEADS) * lay.paddedRows() * 8;
  require(bytesTfRes == bytesTf + expectedLseBytes, "solResidual=true must add exactly H * Spad * 8 bytes for VsaLse");

  // Invalid trainingFreeSparsity rejected
  ops::VsaSpec badNeg = spec;
  badNeg.trainingFreeSparsity = -0.01;
  rejects([&] { (void)ops::VsaTable(lay, badNeg); }, "trainingFreeSparsity", "negative trainingFreeSparsity accepted");

  ops::VsaSpec badOne = spec;
  badOne.trainingFreeSparsity = 1.0;
  rejects([&] { (void)ops::VsaTable(lay, badOne); }, "trainingFreeSparsity", "trainingFreeSparsity=1.0 accepted");

  ops::VsaSpec badNan = spec;
  badNan.trainingFreeSparsity = std::numeric_limits<double>::quiet_NaN();
  rejects([&] { (void)ops::VsaTable(lay, badNan); }, "trainingFreeSparsity", "NaN trainingFreeSparsity accepted");

  // Local neighborhood budget floor: 0.95 sparsity on 224 tiles would be 12, but 3x3x3 local=1 raises topk to 27
  ops::VsaSpec extremeLocal = spec;
  extremeLocal.trainingFreeSparsity = 0.95;
  extremeLocal.localRadiusT = 1;
  extremeLocal.localRadiusHW = 1;
  const ops::VsaTable extremeTab(lay, extremeLocal);
  require(extremeTab.topk() == 27, "3x3x3 local neighborhood must raise topk floor to 27");

  // Bounds validation on protection counts and local radii
  ops::VsaSpec badSteps = spec;
  badSteps.denseSteps = -1;
  rejects([&] { (void)ops::VsaTable(lay, badSteps); }, "range", "negative denseSteps accepted");

  ops::VsaSpec badPrefix = spec;
  badPrefix.densePrefixBlocks = H3_DIT_BLOCKS + 1;
  rejects([&] { (void)ops::VsaTable(lay, badPrefix); }, "range", "densePrefixBlocks > 50 accepted");

  ops::VsaSpec badSuffix = spec;
  badSuffix.denseSuffixBlocks = -1;
  rejects([&] { (void)ops::VsaTable(lay, badSuffix); }, "range", "negative denseSuffixBlocks accepted");

  ops::VsaSpec badRad = spec;
  badRad.localRadiusT = 65536;
  rejects([&] { (void)ops::VsaTable(lay, badRad); }, "radius", "overflowing localRadiusT accepted");

  // FL2VA + Ref2VA multi-segment prefix stays fully dense while video tiles are sparse
  ops::SequenceLayout refLay = lay;
  refLay.cond = 2 * lay.tokensPerFrame;
  refLay.condAudio = 128;
  refLay.segments = {{0, refLay.text},
                     {refLay.text, refLay.tokensPerFrame},
                     {refLay.text + refLay.tokensPerFrame, refLay.tokensPerFrame},
                     {refLay.text + refLay.cond, refLay.condAudio},
                     {refLay.text + refLay.cond + refLay.condAudio, refLay.audio}};
  const ops::VsaTable refTab(refLay, spec);
  require(refTab.videoTiles() == 224 && refTab.topk() == 56, "Ref2VA video tile routing must match video grid");
  require(refTab.tiles() > 224 && refTab.videoRows() == 32 * lay.tokensPerFrame,
          "Ref2VA prefix segments must sit after target video rows");
}

} // namespace

int main() {
  try {
    checkDefaultDenseAndTrainedVsa();
    checkTrainingFreeSparsePolicy();
    std::cout << "video_vsa_sparse_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "video_vsa_sparse_test: FAIL: " << error.what() << '\n';
    return 1;
  }
}
