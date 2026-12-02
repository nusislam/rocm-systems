/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for the topology GPU id and GPU-to-GPU paths: src/graph/discovery/topo_discovery_dev.cc,
// xml.cc, topo.cc, paths.cc, search.cc and rome_models.cc, and for the topology discovery module's entry points
// (ncclTopoGetLocalXml, ncclTopoFuseLocalXml, ncclTopoDiscoverXml, ncclTopoImportNets), which are driven through
// ncclTopoDiscoveryConfig alone.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <unistd.h>

#include "ScopedHook.h"
#include "fakes/amdsmi_fakes.h"
#include "fakes/hip_fakes.h"
#include "fakes/os_fakes.h"

#include "comm.h"
#include "graph.h"
#include "graph/discovery/topo_discovery.h"
#include "graph/rome_models.h"
#include "graph/topo.h"
#include "graph/xml.h"

namespace {

constexpr uint64_t kHostHash = 0x5eed;
constexpr uint64_t kPeerHostHash = 0xfeed;
constexpr int kMaxXmlNodes = 512;

struct Gpu {
  std::string busId;
  int numa;
};

// A process: the SMI indices it can see, in HIP ordinal order, and the one its rank runs on.
struct Proc {
  std::vector<int> visible;
  int own;
  int rank;
  int mloPart;
};

class TopoGpuDevMicrotest : public ::testing::Test {
 protected:
  void TearDown() override {
    for (struct ncclXml* xml : xmls_) {
      free(xml);
    }
    if (system_ != nullptr) {
      ncclTopoFree(system_);
    }
    ResetHipFakes();
    ResetAmdSmiFakes();
    ResetOsFakes();
  }

  // SMI enumerates every GPU of the node, and reports a 1-hop XGMI link for each pair linked() accepts.
  void InstallNode(std::vector<Gpu> gpus, std::function<bool(int, int)> linked) {
    gpus_ = std::move(gpus);
    g_amdSmiGetNumDevice = [this](uint32_t* n) {
      *n = gpus_.size();
      return ncclSuccess;
    };
    g_amdSmiGetDevicePciBusIdString = [this](uint32_t i, char* busId, size_t len) {
      snprintf(busId, len, "%s", gpus_[i].busId.c_str());
      return ncclSuccess;
    };
    g_amdSmiGetDeviceIndexByPciBusId = [this](const char* busId, uint32_t* index) {
      *index = SmiIndex(busId);
      return *index < gpus_.size() ? ncclSuccess : ncclInternalError;
    };
    g_amdSmiGetFabricDeviceInfo = [](uint32_t, struct amdsmiFabricDeviceInfo* info) {
      info->fabricSupported = false;
      return ncclSuccess;
    };
    g_amdSmiGetLinkInfo = [linked](int a, int b, amdsmi_link_type_t* type, int* hops, int* count) {
      *type = linked(a, b) ? AMDSMI_LINK_TYPE_XGMI : AMDSMI_LINK_TYPE_PCIE;
      *hops = linked(a, b) ? 1 : 2;
      *count = 1;
      return ncclSuccess;
    };
    g_pciDeviceClass = "";  // partition aliases at .1-.7 are absent from sysfs
  }

  uint32_t SmiIndex(const char* busId) const {
    uint32_t i = 0;
    while (i < gpus_.size() && gpus_[i].busId != busId) {
      i++;
    }
    return i;
  }

  static void SetAttrs(struct ncclXmlNode* node, std::initializer_list<std::string> kvs) {
    for (const std::string& kv : kvs) {
      EXPECT_EQ(xmlSetAttr(node, kv.substr(0, kv.find('=')).c_str(), kv.substr(kv.find('=') + 1).c_str()), ncclSuccess);
    }
  }

  // Runs ncclTopoFillGpu as `proc` would, over the sysfs view of its GPU, then stamps what ncclTopoGetSystem adds.
  struct ncclXml* FillAs(const Proc& proc, bool fromTopoFile = false, uint64_t hostHash = kHostHash) {
    ScopedHook count(g_hipGetDeviceCount, [&proc](int* n) {
      *n = proc.visible.size();
      return hipSuccess;
    });
    ScopedHook busIdOf(g_hipDeviceGetPCIBusId, [this, &proc](char* busId, int len, int ordinal) {
      snprintf(busId, len, "%s", gpus_[proc.visible[ordinal]].busId.c_str());
      return hipSuccess;
    });
    ScopedHook ordinalOf(g_hipDeviceGetByPCIBusId, [this, &proc](int* ordinal, const char* busId) {
      auto it = std::find(proc.visible.begin(), proc.visible.end(), (int)SmiIndex(busId));
      *ordinal = it - proc.visible.begin();
      return it == proc.visible.end() ? hipErrorInvalidValue : hipSuccess;
    });
    ScopedHook props(g_hipGetDeviceProperties, [this](hipDeviceProp_t* prop, int ordinal) {
      propsOrdinals_.push_back(ordinal);
      *prop = hipDeviceProp_t{};
      snprintf(prop->gcnArchName, sizeof(prop->gcnArchName), "gfx942:sramecc+:xnack-");
      return hipSuccess;
    });

    struct ncclXml* xml = NewXml();
    struct ncclXmlNode *top, *cpu, *pci, *gpu;
    EXPECT_EQ(xmlAddNode(xml, nullptr, "system", &top), ncclSuccess);
    EXPECT_EQ(xmlSetAttrInt(top, "version", NCCL_TOPO_XML_VERSION), ncclSuccess);
    EXPECT_EQ(xmlAddNode(xml, top, "cpu", &cpu), ncclSuccess);
    EXPECT_EQ(xmlSetAttrLong(cpu, "host_hash", hostHash), ncclSuccess);
    EXPECT_EQ(xmlSetAttrInt(cpu, "numaid", gpus_[proc.own].numa), ncclSuccess);
    SetAttrs(cpu, {"affinity=", "arch=x86_64", "vendor=AuthenticAMD", "familyid=26", "modelid=2"});
    EXPECT_EQ(xmlAddNode(xml, cpu, "pci", &pci), ncclSuccess);
    std::string physBusId = gpus_[proc.own].busId.substr(0, 11) + "0";
    SetAttrs(pci, {"class=0x03", "vendor=0x1002", "device=0x74a1", "subsystem_vendor=0x1002", "subsystem_device=0x74a1",
                   "link_speed=32.0 GT/s PCIe", "link_width=16"});
    EXPECT_EQ(xmlSetAttr(pci, "busid", physBusId.c_str()), ncclSuccess);
    if (fromTopoFile) {
      EXPECT_EQ(xmlAddNode(xml, pci, "gpu", &gpu), ncclSuccess);
      SetAttrs(gpu, {"sm=304", "gcn=gfx942", "arch=0"});
      EXPECT_EQ(xmlSetAttrInt(gpu, "dev", proc.own), ncclSuccess);
    }

    EXPECT_EQ(ncclTopoFillGpu(xml, gpus_[proc.own].busId.c_str(), &gpu), ncclSuccess);
    EXPECT_NE(gpu, nullptr);
    if (gpu != nullptr) {
      EXPECT_EQ(xmlSetAttrInt(gpu, "keep", 1), ncclSuccess);
      EXPECT_EQ(xmlSetAttrInt(gpu, "rank", proc.rank), ncclSuccess);
      EXPECT_EQ(xmlSetAttrInt(gpu, "gdr", 0), ncclSuccess);
      EXPECT_EQ(xmlSetAttrInt(gpu, "mlopart", proc.mloPart), ncclSuccess);
    }
    return xml;
  }

  // Fuses every process's XML, as the intra-node allgather in ncclTopoGetSystem does.
  struct ncclXml* FuseAll(const std::vector<Proc>& procs) {
    struct ncclXml* fused = NewXml();
    for (const Proc& proc : procs) {
      EXPECT_EQ(ncclTopoFuseXml(fused, FillAs(proc)), ncclSuccess);
    }
    return fused;
  }

  struct ncclTopoSystem* BuildSystem(struct ncclXml* xml) {
    if (system_ != nullptr) {
      ncclTopoFree(system_);
      system_ = nullptr;
    }
    EXPECT_EQ(ncclTopoGetSystemFromXml(xml, &system_, kHostHash), ncclSuccess);
    if (system_ != nullptr) {
      system_->netGdrLevel = -2;
      EXPECT_EQ(ncclTopoComputePaths(system_, nullptr), ncclSuccess);
    }
    return system_;
  }

  struct GpuEntry {
    int rank;
    int dev;
    int mloPart;
    std::string pciBusId;
    std::vector<std::string> xgmiTargets;
  };

  // The <gpu> nodes of an XML, ordered by rank.
  static std::vector<GpuEntry> GpusByRank(struct ncclXml* xml) {
    std::vector<GpuEntry> gpus;
    for (int n = 0; n < xml->maxIndex; n++) {
      struct ncclXmlNode* node = xml->nodes + n;
      if (strcmp(node->name, "gpu") != 0) {
        continue;
      }
      GpuEntry e{};
      const char* busId = nullptr;
      EXPECT_EQ(xmlGetAttrInt(node, "rank", &e.rank), ncclSuccess);
      EXPECT_EQ(xmlGetAttrInt(node, "dev", &e.dev), ncclSuccess);
      EXPECT_EQ(xmlGetAttrInt(node, "mlopart", &e.mloPart), ncclSuccess);
      EXPECT_EQ(xmlGetAttr(node->parent, "busid", &busId), ncclSuccess);
      e.pciBusId = busId ? busId : "";
      for (int i = 0; i < node->nSubs; i++) {
        const char* target = nullptr;
        EXPECT_EQ(xmlGetAttr(node->subs[i], "target", &target), ncclSuccess);
        e.xgmiTargets.push_back(target ? target : "");
      }
      gpus.push_back(e);
    }
    std::sort(gpus.begin(), gpus.end(), [](const GpuEntry& a, const GpuEntry& b) { return a.rank < b.rank; });
    return gpus;
  }

  // n GPUs at distinct bus ids, the first half on NUMA node 0 and the rest on node 1, as on an 8-OAM MI300X node.
  static std::vector<Gpu> SpxNode(int n) {
    std::vector<Gpu> gpus;
    for (int g = 0; g < n; g++) {
      char busId[32];
      snprintf(busId, sizeof(busId), "0000:%02x:00.0", 0x0c + 0x10 * g);
      gpus.push_back({busId, g < n / 2 ? 0 : 1});
    }
    return gpus;
  }

  // Each rank in its own process, seeing only its GPU, which is therefore HIP ordinal 0 everywhere.
  static std::vector<Proc> OneGpuPerProcess(const std::vector<int>& smiByRank, bool partitions = false) {
    std::vector<Proc> procs;
    for (int r = 0; r < (int)smiByRank.size(); r++) {
      procs.push_back({{smiByRank[r]}, smiByRank[r], r, partitions ? smiByRank[r] : NCCL_TOPO_UNDEF});
    }
    return procs;
  }

  static bool AllLinked(int, int) { return true; }
  static bool TwoHives(int a, int b) { return a / 2 == b / 2; }
  // Every GPU links only to SMI 0, so any two others are two XGMI hops apart, through it.
  static bool StarAroundSmi0(int a, int b) { return a == 0 || b == 0; }

  // Ranks 0-3, one per process, on SMI 4-7 of an 8-GPU node, so no rank equals its GPU's dev.
  bool TrimUpperHalfFlagsAllXgmi(std::function<bool(int, int)> linked) {
    InstallNode(SpxNode(8), linked);
    struct ncclTopoSystem* system = BuildSystem(FuseAll(OneGpuPerProcess({4, 5, 6, 7})));
    EXPECT_NE(system, nullptr);
    if (system == nullptr) {
      return false;
    }
    auto comm = std::make_unique<ncclComm>();
    std::vector<ncclPeerInfo> peers(4);
    comm->peerInfo = peers.data();
    comm->nRanks = 4;
    comm->topo = system;
    comm->pxnDisable = 1;
    EXPECT_EQ(ncclTopoComputePaths(system, comm.get()), ncclSuccess);
    EXPECT_EQ(ncclTopoTrimSystem(system, comm.get()), ncclSuccess);
    return system->type & RCCL_TOPO_XGMI_ALL;
  }

  // Ranks 0-3, one per process on a 4-GPU node, and with peerLinked ranks 4-7 on a second node of the same MNNVL
  // clique, through the path computation and trim initTransportsRank runs before ncclTopoPathAllDirectNVLink.
  bool AllDirectNvlink(std::function<bool(int, int)> linked, std::function<bool(int, int)> peerLinked = nullptr) {
    InstallNode(SpxNode(4), linked);
    struct ncclXml* fused = FuseAll(OneGpuPerProcess({0, 1, 2, 3}));
    int nRanks = 4;
    if (peerLinked) {
      InstallNode(SpxNode(4), peerLinked);
      for (Proc proc : OneGpuPerProcess({0, 1, 2, 3})) {
        proc.rank += 4;
        EXPECT_EQ(ncclTopoFuseXml(fused, FillAs(proc, /*fromTopoFile=*/false, kPeerHostHash)), ncclSuccess);
      }
      nRanks = 8;
    }
    struct ncclTopoSystem* system = BuildSystem(fused);
    EXPECT_NE(system, nullptr);
    if (system == nullptr) {
      return false;
    }
    auto comm = std::make_unique<ncclComm>();
    std::vector<ncclPeerInfo> peers(nRanks);
    for (int r = 0; r < nRanks; r++) {
      peers[r].rank = r;
      peers[r].hostHash = r < 4 ? kHostHash : kPeerHostHash;
      peers[r].fabricInfo.clusterUuid[0] = 1;  // ncclTopoCheckMNNVL reads a zero UUID as no fabric info
    }
    comm->peerInfo = peers.data();
    comm->nRanks = nRanks;
    comm->MNNVL = peerLinked != nullptr;
    comm->topo = system;
    comm->pxnDisable = 1;
    EXPECT_EQ(ncclTopoComputePaths(system, comm.get()), ncclSuccess);
    EXPECT_EQ(ncclTopoTrimSystem(system, comm.get()), ncclSuccess);
    EXPECT_EQ(system->nodes[GPU].count, nRanks);
    EXPECT_EQ(ncclTopoComputePaths(system, comm.get()), ncclSuccess);
    bool direct = false;
    EXPECT_EQ(ncclTopoPathAllDirectNVLink(system, &direct), ncclSuccess);
    return direct;
  }

  std::vector<int> propsOrdinals_;
  std::vector<Gpu> gpus_;

 private:
  struct ncclXml* NewXml() {
    struct ncclXml* xml = nullptr;
    EXPECT_EQ(xmlAlloc(&xml, kMaxXmlNodes), ncclSuccess);
    xmls_.push_back(xml);
    return xml;
  }

  std::vector<struct ncclXml*> xmls_;
  struct ncclTopoSystem* system_ = nullptr;
};

TEST_F(TopoGpuDevMicrotest, OneGpuPerProcess_DevIsTheSmiIndexAndHipCallsUseOrdinalZero) {
  InstallNode(SpxNode(8), AllLinked);
  std::vector<GpuEntry> gpus = GpusByRank(FuseAll(OneGpuPerProcess({0, 1, 2, 3, 4, 5, 6, 7})));

  ASSERT_EQ(gpus.size(), 8u);
  for (int r = 0; r < 8; r++) {
    EXPECT_EQ(gpus[r].dev, r) << "rank " << r;
  }
  ASSERT_FALSE(propsOrdinals_.empty());
  for (int ordinal : propsOrdinals_) {
    EXPECT_EQ(ordinal, 0);
  }
}

TEST_F(TopoGpuDevMicrotest, TopoFile_GpuNamedByItsSmiIndexIsFilledInPlace) {
  InstallNode(SpxNode(8), AllLinked);
  struct ncclXml* xml = FillAs({{5}, 5, 0, NCCL_TOPO_UNDEF}, /*fromTopoFile=*/true);

  int nGpus = 0;
  for (int n = 0; n < xml->maxIndex; n++) {
    nGpus += strcmp(xml->nodes[n].name, "gpu") == 0;
  }
  EXPECT_EQ(nGpus, 1);
  EXPECT_EQ(GpusByRank(xml).at(0).dev, 5);
}

TEST_F(TopoGpuDevMicrotest, OneGpuPerProcess_RomeModelPlacesEveryRankInEachRing) {
  InstallNode(SpxNode(8), AllLinked);
  struct ncclTopoSystem* system = BuildSystem(FuseAll(OneGpuPerProcess({0, 1, 2, 3, 4, 5, 6, 7})));
  ASSERT_NE(system, nullptr);
  auto graph = std::make_unique<struct ncclTopoGraph>();
  graph->pattern = NCCL_TOPO_PATTERN_RING;
  graph->maxChannels = MAXCHANNELS;

  ASSERT_EQ(parseA2a8P(system, graph.get(), nullptr), ncclSuccess);

  ASSERT_GT(graph->nChannels, 0);
  for (int c = 0; c < graph->nChannels; c++) {
    std::vector<int> ring(graph->intra + c * 8, graph->intra + (c + 1) * 8);
    std::sort(ring.begin(), ring.end());
    EXPECT_EQ(ring, std::vector<int>({0, 1, 2, 3, 4, 5, 6, 7})) << "channel " << c;
  }
}

TEST_F(TopoGpuDevMicrotest, CpxOnePartitionPerProcess_PartitionsKeepDistinctDevsUnderThePhysicalGpu) {
  std::vector<Gpu> partitions;
  for (int p = 0; p < 8; p++) {
    partitions.push_back({"0000:0c:00." + std::to_string(p), 0});
  }
  InstallNode(partitions, AllLinked);
  std::vector<GpuEntry> gpus = GpusByRank(FuseAll(OneGpuPerProcess({0, 1, 2, 3, 4, 5, 6, 7}, true)));

  ASSERT_EQ(gpus.size(), 8u);
  for (int r = 0; r < 8; r++) {
    EXPECT_EQ(gpus[r].dev, r) << "rank " << r;
    EXPECT_EQ(gpus[r].mloPart, r) << "rank " << r;
    EXPECT_EQ(gpus[r].pciBusId, "0000:0c:00.0") << "rank " << r;
    EXPECT_EQ(gpus[r].xgmiTargets.size(), 7u) << "rank " << r;
    EXPECT_EQ(std::count(gpus[r].xgmiTargets.begin(), gpus[r].xgmiTargets.end(), partitions[r].busId), 0);
  }
}

TEST_F(TopoGpuDevMicrotest, CpxAllPartitionsInOneProcess_PartitionsKeepDistinctDevsUnderThePhysicalGpu) {
  std::vector<Gpu> partitions;
  std::vector<Proc> procs;
  for (int p = 0; p < 8; p++) {
    partitions.push_back({"0000:0c:00." + std::to_string(p), 0});
    procs.push_back({{0, 1, 2, 3, 4, 5, 6, 7}, p, p, p});
  }
  InstallNode(partitions, AllLinked);
  std::vector<GpuEntry> gpus = GpusByRank(FuseAll(procs));

  ASSERT_EQ(gpus.size(), 8u);
  for (int r = 0; r < 8; r++) {
    EXPECT_EQ(gpus[r].dev, r) << "rank " << r;
    EXPECT_EQ(gpus[r].mloPart, r) << "rank " << r;
    EXPECT_EQ(gpus[r].pciBusId, "0000:0c:00.0") << "rank " << r;
  }
}

TEST_F(TopoGpuDevMicrotest, LinkType_FindsGpusBySmiIndexWhenNoRankEqualsItsGpusDev) {
  // An XGMI chain over SMI 4-5-6-7; ranks 0-3 run on SMI 7, 4, 5, 6.
  InstallNode(SpxNode(8), [](int a, int b) { return a >= 4 && b >= 4 && (a - b == 1 || b - a == 1); });
  struct ncclTopoSystem* system = BuildSystem(FuseAll(OneGpuPerProcess({7, 4, 5, 6})));
  ASSERT_NE(system, nullptr);
  bool isXgmi = false;

  ASSERT_EQ(ncclTopoGetLinkType(system, 4, 5, &isXgmi, 0), ncclSuccess);
  EXPECT_TRUE(isXgmi);
  ASSERT_EQ(ncclTopoGetLinkType(system, 4, 6, &isXgmi, 0), ncclSuccess);
  EXPECT_FALSE(isXgmi);
  ASSERT_EQ(ncclTopoGetLinkType(system, 4, 6, &isXgmi, 1), ncclSuccess);
  EXPECT_TRUE(isXgmi);
  ASSERT_EQ(ncclTopoGetLinkType(system, 7, 4, &isXgmi, 1), ncclSuccess);
  EXPECT_FALSE(isXgmi);
}

TEST_F(TopoGpuDevMicrotest, TrimSystem_FlagsAllXgmiForOneGpuPerProcessOnTheUpperHalfOfTheNode) {
  EXPECT_TRUE(TrimUpperHalfFlagsAllXgmi(AllLinked));
}

TEST_F(TopoGpuDevMicrotest, TrimSystem_DoesNotFlagAllXgmiWhenTheUpperHalfIsTwoHives) {
  EXPECT_FALSE(TrimUpperHalfFlagsAllXgmi(TwoHives));
}

TEST_F(TopoGpuDevMicrotest, AllDirectNvlink_TrueWhenEveryGpuOfTheNodeIsXgmiLinked) {
  EXPECT_TRUE(AllDirectNvlink(AllLinked));
}

TEST_F(TopoGpuDevMicrotest, AllDirectNvlink_FalseWhenTheNodeIsTwoHives) {
  EXPECT_FALSE(AllDirectNvlink(TwoHives));
}

TEST_F(TopoGpuDevMicrotest, AllDirectNvlink_TrueForAnMnnvlCliqueOfFullyXgmiLinkedNodes) {
  EXPECT_TRUE(AllDirectNvlink(AllLinked, AllLinked));
}

TEST_F(TopoGpuDevMicrotest, AllDirectNvlink_FalseForAnMnnvlCliqueWhenOneNodeIsTwoHives) {
  EXPECT_FALSE(AllDirectNvlink(AllLinked, TwoHives));
}

TEST_F(TopoGpuDevMicrotest, AllDirectNvlink_FalseForAnMnnvlCliqueWhenOneNodeNeedsAnIntermediateGpu) {
  EXPECT_FALSE(AllDirectNvlink(AllLinked, StarAroundSmi0));
}

// --- Topology discovery module: ncclTopoDiscoveryConfig in, fused XML out

constexpr int kProviderNet = 0;
constexpr int kProviderGin = 1;

struct FakeNic {
  std::string name;
  uint64_t guid;
};

// What each fake network provider reports; the provider is a template argument so that the two plain function
// pointers a ncclTopoNetInfo takes can be told apart.
std::vector<FakeNic> g_nics[2];
ncclResult_t g_devCountResult[2] = {ncclSuccess, ncclSuccess};
std::vector<int> g_devCountCalls;

template <int P>
ncclResult_t FakeGetDevCount(int, int* nPhys, int* nVirt) {
  g_devCountCalls.push_back(P);
  *nPhys = (int)g_nics[P].size();
  *nVirt = 0;
  return g_devCountResult[P];
}

template <int P>
ncclResult_t FakeSetVirtDevCount(int, int) {
  return ncclSuccess;
}

template <int P>
ncclResult_t FakeGetProperties(int dev, ncclNetProperties_t* props) {
  if (dev < 0 || dev >= (int)g_nics[P].size()) return ncclInvalidArgument;
  const FakeNic& nic = g_nics[P][dev];
  *props = ncclNetProperties_t{};
  props->name = const_cast<char*>(nic.name.c_str());
  props->pciPath = const_cast<char*>("/sys/devices/none");  // not a PCI device: the NIC goes under the first CPU
  props->guid = nic.guid;
  props->ptrSupport = NCCL_PTR_HOST | NCCL_PTR_CUDA;
  props->speed = 200000;
  props->port = 1;
  props->latency = 2;
  props->maxComms = 64;
  props->railId = NCCL_NET_ID_UNDEF;
  props->planeId = NCCL_NET_ID_UNDEF;
  return ncclSuccess;
}

// A provider of physical devices only (no makeVDevice), so no NIC fusion happens. mergeLevel and mergePolicy start
// as -1: ncclTopoImportNets fills them in on its own copy, never in the provider it was given.
template <int P>
ncclTopoNetInfo MakeProvider(const char* name, bool net, bool gin) {
  ncclTopoNetInfo info{};
  info.net = net;
  info.gin = gin;
  info.name = name;
  info.maxDevsPerNic = NCCL_NET_MAX_DEVS_PER_NIC;
  info.mergeLevel = -1;
  info.mergePolicy = -1;
  info.getDevCount = FakeGetDevCount<P>;
  info.setVirtDevCount = FakeSetVirtDevCount<P>;
  info.getProperties = FakeGetProperties<P>;
  return info;
}

struct XmlFree {
  void operator()(struct ncclXml* xml) const { free(xml); }
};
using XmlHolder = std::unique_ptr<struct ncclXml, XmlFree>;

// Stands in for the intra-node allgather: every rank but the local one gets the serialized XML it contributed.
struct GatherCtx {
  std::vector<struct ncclXml*> perRank;
  int localRank = 0;
  int calls = 0;
  size_t perRankSize = 0;
  ncclResult_t result = ncclSuccess;
};

ncclResult_t FakeAllGather(void* ctx, void* buf, size_t perRankSize) {
  GatherCtx* gather = static_cast<GatherCtx*>(ctx);
  gather->calls++;
  gather->perRankSize = perRankSize;
  if (gather->result != ncclSuccess) return gather->result;
  for (int r = 0; r < (int)gather->perRank.size(); r++) {
    if (r == gather->localRank) continue;
    char* slot = static_cast<char*>(buf) + perRankSize * r;
    memcpy(slot, gather->perRank[r], perRankSize);
    EXPECT_EQ(ncclTopoConvertXml((struct ncclXml*)slot, (uintptr_t)gather->perRank[r]->nodes, 1), ncclSuccess);
  }
  return ncclSuccess;
}

// The live nodes only: a trimmed or removed node stays in xml->nodes, but not in the tree.
void CollectTag(struct ncclXmlNode* node, const char* tag, std::vector<struct ncclXmlNode*>* out) {
  if (strcmp(node->name, tag) == 0) out->push_back(node);
  for (int s = 0; s < node->nSubs; s++) CollectTag(node->subs[s], tag, out);
}

std::vector<struct ncclXmlNode*> Tagged(struct ncclXml* xml, const char* tag) {
  std::vector<struct ncclXmlNode*> nodes;
  CollectTag(xml->nodes, tag, &nodes);
  return nodes;
}

bool AnyNodeHasAttr(struct ncclXmlNode* node, const char* key) {
  const char* value = nullptr;
  EXPECT_EQ(xmlGetAttr(node, key, &value), ncclSuccess);
  if (value != nullptr) return true;
  for (int s = 0; s < node->nSubs; s++) {
    if (AnyNodeHasAttr(node->subs[s], key)) return true;
  }
  return false;
}

std::string AttrOf(struct ncclXmlNode* node, const char* key) {
  const char* value = nullptr;
  EXPECT_EQ(xmlGetAttr(node, key, &value), ncclSuccess);
  return value ? value : "<unset>";
}

std::vector<std::string> SortedNames(const std::vector<struct ncclXmlNode*>& nodes) {
  std::vector<std::string> names;
  for (struct ncclXmlNode* node : nodes) names.push_back(AttrOf(node, "name"));
  std::sort(names.begin(), names.end());
  return names;
}

std::string GpuPci(const std::string& busId, const std::string& body = "") {
  std::string open = "<pci busid=\"" + busId +
                     "\" class=\"0x03\" vendor=\"0x1002\" device=\"0x74a1\" subsystem_vendor=\"0x1002\" "
                     "subsystem_device=\"0x74a1\" link_speed=\"32.0 GT/s PCIe\" link_width=\"16\"";
  return body.empty() ? open + "/>\n" : open + ">" + body + "</pci>\n";
}

// One CPU holding what its children say. Its host_hash is not the machine's: discovery must replace it.
std::string TopoXml(const std::string& cpuBody) {
  return "<system version=\"2\">\n<cpu numaid=\"0\" affinity=\"ff\" arch=\"x86_64\" vendor=\"AuthenticAMD\" "
         "familyid=\"26\" modelid=\"2\" host_hash=\"0x1234\">\n" +
         cpuBody + "</cpu>\n</system>\n";
}

class TopoDiscoveryMicrotest : public TopoGpuDevMicrotest {
 protected:
  void SetUp() override {
    TopoGpuDevMicrotest::SetUp();
    ResetNets();
    InstallNode(SpxNode(4), AllLinked);
  }

  void TearDown() override {
    if (!topoFile_.empty()) {
      remove(topoFile_.c_str());
    }
    ResetNets();
    TopoGpuDevMicrotest::TearDown();
  }

  static void ResetNets() {
    for (int p = 0; p < 2; p++) {
      g_nics[p].clear();
      g_devCountResult[p] = ncclSuccess;
    }
    g_devCountCalls.clear();
  }

  void WriteTopoFile(const std::string& contents) {
    char path[] = "/tmp/rccl-topo-discovery-XXXXXX";
    int fd = mkstemp(path);
    ASSERT_GE(fd, 0);
    topoFile_ = path;
    ASSERT_EQ(write(fd, contents.data(), contents.size()), (ssize_t)contents.size());
    close(fd);
  }

  std::string AllGpusTopoXml() const {
    std::string pcis;
    for (const Gpu& gpu : gpus_) pcis += GpuPci(gpu.busId);
    return TopoXml(pcis);
  }

  static Proc OwnProc(int smi, int rank) { return {{smi}, smi, rank, NCCL_TOPO_UNDEF}; }

  // The config of `rank`, which drives SMI GPU `smi` and is alone in its group until the test says otherwise.
  ncclTopoDiscoveryConfig RankConfig(int smi, int rank) const {
    ncclTopoDiscoveryConfig config{};
    int64_t busId = 0;
    EXPECT_EQ(busIdToInt64(gpus_[smi].busId.c_str(), &busId), ncclSuccess);
    config.xmlTopoFile = topoFile_.c_str();
    config.busId = busId;
    config.rank = rank;
    config.gdrSupport = 1;
    config.mloPart = NCCL_TOPO_UNDEF;
    config.nLocalRanks = 1;
    config.localRank = 0;
    return config;
  }

  // Runs `fn` as `proc` would, with HIP seeing only the GPUs it is given. Discovery fills the GPU on its own, so
  // these seams must stay installed across the call.
  template <typename Fn>
  auto WithHip(const Proc& proc, Fn fn) {
    ScopedHook count(g_hipGetDeviceCount, [&proc](int* n) {
      *n = proc.visible.size();
      return hipSuccess;
    });
    ScopedHook busIdOf(g_hipDeviceGetPCIBusId, [this, &proc](char* busId, int len, int ordinal) {
      snprintf(busId, len, "%s", gpus_[proc.visible[ordinal]].busId.c_str());
      return hipSuccess;
    });
    ScopedHook ordinalOf(g_hipDeviceGetByPCIBusId, [this, &proc](int* ordinal, const char* busId) {
      auto it = std::find(proc.visible.begin(), proc.visible.end(), (int)SmiIndex(busId));
      *ordinal = it - proc.visible.begin();
      return it == proc.visible.end() ? hipErrorInvalidValue : hipSuccess;
    });
    ScopedHook props(g_hipGetDeviceProperties, [this](hipDeviceProp_t* prop, int ordinal) {
      propsOrdinals_.push_back(ordinal);
      *prop = hipDeviceProp_t{};
      snprintf(prop->gcnArchName, sizeof(prop->gcnArchName), "gfx942:sramecc+:xnack-");
      return hipSuccess;
    });
    return fn();
  }

  XmlHolder LocalXml(const ncclTopoDiscoveryConfig& config, const Proc& proc) {
    struct ncclXml* raw = nullptr;
    EXPECT_EQ(WithHip(proc, [&] { return ncclTopoGetLocalXml(&config, &raw); }), ncclSuccess);
    return XmlHolder(raw);
  }

  // ncclTopoFuseLocalXml leaves *xml with the caller, on failure too.
  static ncclResult_t Fuse(const ncclTopoDiscoveryConfig& config, XmlHolder& xml) {
    struct ncclXml* raw = xml.release();
    ncclResult_t ret = ncclTopoFuseLocalXml(&config, &raw);
    xml.reset(raw);
    return ret;
  }

  // Ranks 0 and 1 on SMI 0 and 1. Returns what rank 1 discovers, its group's allgather being served by the XML rank
  // 0 built from the same config.
  XmlHolder DiscoverTwoRanks(bool crossClique, const ncclTopoNetInfo* nets = nullptr) {
    ncclTopoDiscoveryConfig peerConfig = RankConfig(0, 0);
    peerConfig.nets = nets;
    peerConfig.nNets = nets ? 1 : 0;
    XmlHolder peer = LocalXml(peerConfig, OwnProc(0, 0));
    EXPECT_NE(peer.get(), nullptr);

    GatherCtx gather;
    gather.perRank = {peer.get(), nullptr};
    gather.localRank = 1;
    ncclTopoDiscoveryConfig config = RankConfig(1, 1);
    config.nets = nets;
    config.nNets = nets ? 1 : 0;
    config.nLocalRanks = 2;
    config.localRank = 1;
    config.allGather = FakeAllGather;
    config.allGatherCtx = &gather;
    config.crossClique = crossClique;

    struct ncclXml* raw = nullptr;
    EXPECT_EQ(WithHip(OwnProc(1, 1), [&] { return ncclTopoDiscoverXml(&config, &raw); }), ncclSuccess);
    EXPECT_EQ(gather.calls, 1);
    return XmlHolder(raw);
  }

  XmlHolder BareXml() {
    struct ncclXml* raw = nullptr;
    EXPECT_EQ(xmlAlloc(&raw, kMaxXmlNodes), ncclSuccess);
    XmlHolder xml(raw);
    struct ncclXmlNode *top, *cpu;
    EXPECT_EQ(xmlAddNode(raw, nullptr, "system", &top), ncclSuccess);
    EXPECT_EQ(xmlSetAttrInt(top, "version", NCCL_TOPO_XML_VERSION), ncclSuccess);
    EXPECT_EQ(xmlAddNode(raw, top, "cpu", &cpu), ncclSuccess);
    SetAttrs(cpu, {"numaid=0", "arch=x86_64"});
    return xml;
  }

  std::string topoFile_;
};

TEST_F(TopoDiscoveryMicrotest, GetLocalXml_KeepsOnlyTheOwnGpuOfTheTopoFile) {
  WriteTopoFile(AllGpusTopoXml());
  XmlHolder xml = LocalXml(RankConfig(2, 5), OwnProc(2, 5));

  ASSERT_NE(xml.get(), nullptr);
  std::vector<GpuEntry> gpus = GpusByRank(xml.get());
  ASSERT_EQ(gpus.size(), 1u);
  EXPECT_EQ(gpus[0].rank, 5);
  EXPECT_EQ(gpus[0].dev, 2);
  EXPECT_EQ(gpus[0].mloPart, NCCL_TOPO_UNDEF);
  EXPECT_EQ(gpus[0].pciBusId, gpus_[2].busId);
  EXPECT_EQ(gpus[0].xgmiTargets.size(), 3u);
  EXPECT_EQ(AttrOf(Tagged(xml.get(), "gpu").at(0), "gdr"), "1");
  EXPECT_EQ(Tagged(xml.get(), "pci").size(), 1u);  // the three GPUs this rank does not drive are trimmed
  EXPECT_EQ(Tagged(xml.get(), "cpu").size(), 1u);
  EXPECT_FALSE(AnyNodeHasAttr(xml->nodes, "keep"));
}

TEST_F(TopoDiscoveryMicrotest, GetLocalXml_ReplacesTheHostHashOfTheTopoFile) {
  WriteTopoFile(AllGpusTopoXml());
  ASSERT_NE(getHostHash(), 0x1234u);
  XmlHolder xml = LocalXml(RankConfig(0, 0), OwnProc(0, 0));

  ASSERT_NE(xml.get(), nullptr);
  std::vector<struct ncclXmlNode*> cpus = Tagged(xml.get(), "cpu");
  ASSERT_EQ(cpus.size(), 1u);
  uint64_t hostHash = 0;
  ASSERT_EQ(xmlGetAttrUint64(cpus[0], "host_hash", &hostHash), ncclSuccess);
  EXPECT_EQ(hostHash, getHostHash());
}

TEST_F(TopoDiscoveryMicrotest, GetLocalXml_GdrOfTheConfigDoesNotOverrideTheTopoFile) {
  WriteTopoFile(TopoXml(GpuPci(gpus_[3].busId, "<gpu sm=\"304\" gcn=\"gfx942\" arch=\"0\" dev=\"3\" gdr=\"0\"/>")));
  XmlHolder xml = LocalXml(RankConfig(3, 3), OwnProc(3, 3));

  ASSERT_NE(xml.get(), nullptr);
  std::vector<struct ncclXmlNode*> gpus = Tagged(xml.get(), "gpu");
  ASSERT_EQ(gpus.size(), 1u);
  EXPECT_EQ(AttrOf(gpus[0], "gdr"), "0");
  EXPECT_EQ(AttrOf(gpus[0], "rank"), "3");  // rank is always the config's
}

TEST_F(TopoDiscoveryMicrotest, GetLocalXml_ImportsTheNetworkDevicesAndTrimsTheUnusedOnes) {
  const std::string nicPci =
    "<pci busid=\"0000:02:00.0\" class=\"0x020000\" link_speed=\"32.0 GT/s PCIe\" link_width=\"8\">"
    "<nic><net name=\"mlx0\"/><net name=\"mlx1\"/></nic></pci>\n";
  WriteTopoFile(TopoXml(GpuPci(gpus_[0].busId) + nicPci));
  g_nics[kProviderNet] = {{"mlx0", 0x11}, {"mlx2", 0x22}};  // mlx1 is in the file only
  ncclTopoNetInfo net = MakeProvider<kProviderNet>("fake-net", true, false);
  std::mutex netLock;
  ncclTopoDiscoveryConfig config = RankConfig(0, 0);
  config.nets = &net;
  config.nNets = 1;
  config.netLock = &netLock;

  XmlHolder xml = LocalXml(config, OwnProc(0, 0));

  ASSERT_NE(xml.get(), nullptr);
  std::vector<struct ncclXmlNode*> nets = Tagged(xml.get(), "net");
  EXPECT_EQ(SortedNames(nets), std::vector<std::string>({"mlx0", "mlx2"}));
  for (struct ncclXmlNode* node : nets) {
    EXPECT_EQ(AttrOf(node, "dev"), AttrOf(node, "name") == "mlx0" ? "0" : "1");
    EXPECT_EQ(AttrOf(node, "net"), "1");
  }
  EXPECT_EQ(Tagged(xml.get(), "pci").size(), 2u);  // the GPU's and mlx0's
  EXPECT_EQ(GpusByRank(xml.get()).size(), 1u);
  EXPECT_FALSE(AnyNodeHasAttr(xml->nodes, "keep"));
  EXPECT_TRUE(netLock.try_lock());  // released
  netLock.unlock();
}

TEST_F(TopoDiscoveryMicrotest, GetLocalXml_FailsWhenTheGpuIsUnknownToTheSystem) {
  const std::string unknown = "0000:9c:00.0";
  WriteTopoFile(TopoXml(GpuPci(gpus_[0].busId) + GpuPci(unknown)));
  ncclTopoDiscoveryConfig config = RankConfig(0, 0);
  config.busId = 0x9c000;
  struct ncclXml* xml = nullptr;

  ncclResult_t ret = WithHip(OwnProc(0, 0), [&] { return ncclTopoGetLocalXml(&config, &xml); });

  EXPECT_NE(ret, ncclSuccess);
  EXPECT_EQ(xml, nullptr);
}

TEST_F(TopoDiscoveryMicrotest, FuseLocalXml_AloneNeedsNoAllGather) {
  WriteTopoFile(AllGpusTopoXml());
  XmlHolder xml = LocalXml(RankConfig(1, 1), OwnProc(1, 1));
  ASSERT_NE(xml.get(), nullptr);

  ASSERT_EQ(Fuse(RankConfig(1, 1), xml), ncclSuccess);

  ASSERT_NE(xml.get(), nullptr);
  std::vector<GpuEntry> gpus = GpusByRank(xml.get());
  ASSERT_EQ(gpus.size(), 1u);
  EXPECT_EQ(gpus[0].rank, 1);
  EXPECT_EQ(gpus[0].dev, 1);
  EXPECT_EQ(gpus[0].xgmiTargets.size(), 3u);
  EXPECT_EQ(Tagged(xml.get(), "cpu").size(), 1u);
}

TEST_F(TopoDiscoveryMicrotest, FuseLocalXml_RejectsAGroupItCannotFuse) {
  WriteTopoFile(AllGpusTopoXml());
  struct Case {
    int nLocalRanks;
    int localRank;
    bool withAllGather;
  };
  GatherCtx gather;
  for (Case c : {Case{0, 0, true}, Case{2, 2, true}, Case{2, -1, true}, Case{2, 0, false}}) {
    SCOPED_TRACE("nLocalRanks " + std::to_string(c.nLocalRanks) + " localRank " + std::to_string(c.localRank) +
                 (c.withAllGather ? "" : " without allGather"));
    XmlHolder xml = LocalXml(RankConfig(0, 0), OwnProc(0, 0));
    ASSERT_NE(xml.get(), nullptr);
    struct ncclXml* before = xml.get();
    ncclTopoDiscoveryConfig config = RankConfig(0, 0);
    config.nLocalRanks = c.nLocalRanks;
    config.localRank = c.localRank;
    config.allGather = c.withAllGather ? FakeAllGather : nullptr;
    config.allGatherCtx = &gather;

    EXPECT_EQ(Fuse(config, xml), ncclInvalidArgument);

    EXPECT_EQ(xml.get(), before);
    EXPECT_EQ(GpusByRank(xml.get()).size(), 1u);
  }
  EXPECT_EQ(gather.calls, 0);
}

TEST_F(TopoDiscoveryMicrotest, FuseLocalXml_RejectsAnXmlOfTheWrongSize) {
  struct ncclXml* raw = nullptr;
  ASSERT_EQ(xmlAlloc(&raw, kMaxXmlNodes), ncclSuccess);  // not NCCL_TOPO_XML_MAX_NODES
  XmlHolder xml(raw);

  EXPECT_EQ(Fuse(RankConfig(0, 0), xml), ncclInternalError);

  EXPECT_EQ(xml.get(), raw);
}

TEST_F(TopoDiscoveryMicrotest, FuseLocalXml_MergesTheXmlOfEveryLocalRank) {
  WriteTopoFile(AllGpusTopoXml());
  std::vector<XmlHolder> locals;
  GatherCtx gather;
  for (int r = 0; r < 4; r++) {
    locals.push_back(LocalXml(RankConfig(r, r), OwnProc(r, r)));
    ASSERT_NE(locals.back().get(), nullptr);
    gather.perRank.push_back(locals.back().get());
  }
  gather.localRank = 2;
  ncclTopoDiscoveryConfig config = RankConfig(2, 2);
  config.nLocalRanks = 4;
  config.localRank = 2;
  config.allGather = FakeAllGather;
  config.allGatherCtx = &gather;

  ASSERT_EQ(Fuse(config, locals[2]), ncclSuccess);

  EXPECT_EQ(gather.calls, 1);
  EXPECT_EQ(gather.perRankSize, xmlMemSize(NCCL_TOPO_XML_MAX_NODES));
  struct ncclXml* fused = locals[2].get();
  ASSERT_NE(fused, nullptr);
  std::vector<GpuEntry> gpus = GpusByRank(fused);
  ASSERT_EQ(gpus.size(), 4u);
  for (int r = 0; r < 4; r++) {
    EXPECT_EQ(gpus[r].rank, r);
    EXPECT_EQ(gpus[r].dev, r);
    EXPECT_EQ(gpus[r].pciBusId, gpus_[r].busId);
    EXPECT_EQ(gpus[r].xgmiTargets.size(), 3u) << "rank " << r;
  }
  EXPECT_EQ(Tagged(fused, "cpu").size(), 1u);  // the ranks share one CPU
  EXPECT_EQ(Tagged(fused, "pci").size(), 4u);
  EXPECT_FALSE(AnyNodeHasAttr(fused->nodes, "keep"));
}

TEST_F(TopoDiscoveryMicrotest, FuseLocalXml_AllGatherFailureLeavesTheLocalXmlWithTheCaller) {
  WriteTopoFile(AllGpusTopoXml());
  XmlHolder xml = LocalXml(RankConfig(1, 1), OwnProc(1, 1));
  ASSERT_NE(xml.get(), nullptr);
  struct ncclXml* before = xml.get();
  GatherCtx gather;
  gather.perRank = {nullptr, nullptr};
  gather.localRank = 1;
  gather.result = ncclSystemError;
  ncclTopoDiscoveryConfig config = RankConfig(1, 1);
  config.nLocalRanks = 2;
  config.localRank = 1;
  config.allGather = FakeAllGather;
  config.allGatherCtx = &gather;

  EXPECT_EQ(Fuse(config, xml), ncclSystemError);

  EXPECT_EQ(xml.get(), before);
  std::vector<GpuEntry> gpus = GpusByRank(xml.get());
  ASSERT_EQ(gpus.size(), 1u);
  EXPECT_EQ(gpus[0].rank, 1);
}

TEST_F(TopoDiscoveryMicrotest, DiscoverXml_FusesTheRanksAndStampsCrossClique) {
  WriteTopoFile(AllGpusTopoXml());
  for (bool crossClique : {false, true}) {
    SCOPED_TRACE(crossClique ? "crossClique" : "no crossClique");
    XmlHolder xml = DiscoverTwoRanks(crossClique);

    ASSERT_NE(xml.get(), nullptr);
    std::vector<GpuEntry> gpus = GpusByRank(xml.get());
    ASSERT_EQ(gpus.size(), 2u);
    EXPECT_EQ(gpus[0].rank, 0);
    EXPECT_EQ(gpus[1].rank, 1);
    std::vector<struct ncclXmlNode*> systems = Tagged(xml.get(), "system");
    ASSERT_EQ(systems.size(), 1u);
    EXPECT_EQ(AttrOf(systems[0], "cross_clique"), crossClique ? "1" : "0");
  }
}

TEST_F(TopoDiscoveryMicrotest, DiscoverXml_RanksOfOneNodeShareTheNetworkDevices) {
  WriteTopoFile(AllGpusTopoXml());
  g_nics[kProviderNet] = {{"mlx0", 0x11}, {"mlx1", 0x22}};
  ncclTopoNetInfo net = MakeProvider<kProviderNet>("fake-net", true, false);

  XmlHolder xml = DiscoverTwoRanks(false, &net);

  ASSERT_NE(xml.get(), nullptr);
  EXPECT_EQ(GpusByRank(xml.get()).size(), 2u);
  EXPECT_EQ(SortedNames(Tagged(xml.get(), "net")), std::vector<std::string>({"mlx0", "mlx1"}));
  EXPECT_EQ(Tagged(xml.get(), "nic").size(), 1u);
  EXPECT_EQ(g_devCountCalls.size(), 2u);  // each rank imported them once
}

TEST_F(TopoDiscoveryMicrotest, DiscoverXml_FailureReleasesTheXmlAndClearsTheResult) {
  WriteTopoFile(AllGpusTopoXml());
  ncclTopoDiscoveryConfig config = RankConfig(0, 0);
  config.nLocalRanks = 0;  // the XML builds, the group does not
  struct ncclXml* xml = nullptr;

  ncclResult_t ret = WithHip(OwnProc(0, 0), [&] { return ncclTopoDiscoverXml(&config, &xml); });

  EXPECT_EQ(ret, ncclInvalidArgument);
  EXPECT_EQ(xml, nullptr);
}

TEST_F(TopoDiscoveryMicrotest, ImportNets_ImportsEachProviderInOrderOverOneRailTable) {
  g_nics[kProviderNet] = {{"n0", 0x11}, {"n1", 0x22}};
  g_nics[kProviderGin] = {{"g0", 0x11}, {"g1", 0x33}};
  ncclTopoNetInfo nets[2] = {MakeProvider<kProviderNet>("fake-net", true, false),
                             MakeProvider<kProviderGin>("fake-gin", false, true)};
  std::mutex netLock;
  ncclTopoDiscoveryConfig config{};
  config.nets = nets;
  config.nNets = 2;
  config.netLock = &netLock;
  XmlHolder xml = BareXml();

  ASSERT_EQ(ncclTopoImportNets(xml.get(), &config, NCCL_TOPO_CPU_ARCH_X86), ncclSuccess);

  EXPECT_EQ(g_devCountCalls, std::vector<int>({kProviderNet, kProviderGin}));
  std::vector<struct ncclXmlNode*> netNodes = Tagged(xml.get(), "net");
  std::vector<struct ncclXmlNode*> ginNodes = Tagged(xml.get(), "gin");
  ASSERT_EQ(netNodes.size(), 2u);
  ASSERT_EQ(ginNodes.size(), 2u);
  EXPECT_EQ(AttrOf(netNodes[0], "name"), "n0");
  EXPECT_EQ(AttrOf(netNodes[0], "dev"), "0");
  EXPECT_EQ(AttrOf(netNodes[0], "net"), "1");
  EXPECT_EQ(AttrOf(netNodes[0], "keep"), "1");
  EXPECT_EQ(AttrOf(netNodes[1], "dev"), "1");
  EXPECT_EQ(AttrOf(ginNodes[0], "name"), "g0");
  EXPECT_EQ(AttrOf(ginNodes[0], "gin"), "1");
  EXPECT_EQ(AttrOf(ginNodes[0], "net"), "0");
  EXPECT_EQ(AttrOf(ginNodes[1], "dev"), "1");
  // One rail table spans the providers: g0 has n0's key, and g1 a key neither of the net devices has.
  EXPECT_EQ(AttrOf(netNodes[0], "rail"), std::to_string(NCCL_TOPO_UNDEF_BIT | 0));
  EXPECT_EQ(AttrOf(netNodes[1], "rail"), std::to_string(NCCL_TOPO_UNDEF_BIT | 1));
  EXPECT_EQ(AttrOf(ginNodes[0], "rail"), AttrOf(netNodes[0], "rail"));
  EXPECT_EQ(AttrOf(ginNodes[1], "rail"), std::to_string(NCCL_TOPO_UNDEF_BIT | 2));
  // The caller's providers are copied, not filled in.
  for (const ncclTopoNetInfo& provider : nets) {
    EXPECT_EQ(provider.railKeyList, nullptr);
    EXPECT_EQ(provider.mergeLevel, -1);
    EXPECT_EQ(provider.mergePolicy, -1);
  }
  EXPECT_TRUE(netLock.try_lock());
  netLock.unlock();
}

TEST_F(TopoDiscoveryMicrotest, ImportNets_ProviderFailureIsReturnedAndEarlierProvidersStay) {
  g_nics[kProviderNet] = {{"n0", 0x11}};
  g_nics[kProviderGin] = {{"g0", 0x11}};
  g_devCountResult[kProviderGin] = ncclSystemError;
  ncclTopoNetInfo nets[2] = {MakeProvider<kProviderNet>("fake-net", true, false),
                             MakeProvider<kProviderGin>("fake-gin", false, true)};
  std::mutex netLock;
  ncclTopoDiscoveryConfig config{};
  config.nets = nets;
  config.nNets = 2;
  config.netLock = &netLock;
  XmlHolder xml = BareXml();

  EXPECT_EQ(ncclTopoImportNets(xml.get(), &config, NCCL_TOPO_CPU_ARCH_X86), ncclSystemError);

  EXPECT_EQ(Tagged(xml.get(), "net").size(), 1u);
  EXPECT_EQ(Tagged(xml.get(), "gin").size(), 0u);
  EXPECT_TRUE(netLock.try_lock());  // released on the error path too
  netLock.unlock();
}

TEST_F(TopoDiscoveryMicrotest, ImportNets_WithoutProvidersLeavesTheXmlAlone) {
  ncclTopoDiscoveryConfig config{};
  XmlHolder xml = BareXml();
  const int nodes = xml->maxIndex;

  EXPECT_EQ(ncclTopoImportNets(xml.get(), &config, NCCL_TOPO_CPU_ARCH_X86), ncclSuccess);

  EXPECT_EQ(xml->maxIndex, nodes);
  EXPECT_TRUE(g_devCountCalls.empty());
}
}  // namespace
