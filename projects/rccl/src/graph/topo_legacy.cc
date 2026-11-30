/*************************************************************************
 * See LICENSE.txt for license information
 ************************************************************************/

// The topology path as it is in develop. topo_develop.inc and xml_develop.inc are develop's topo.cc and xml.cc, byte for
// byte, included below inside the ncclLegacyTopo namespace so that their definitions coexist with the discovery module's
// definitions of the same names. The headers are included first, so the include guards inside the .inc files skip them.

#include <ctype.h>
#include <float.h>
#include "core.h"
#include "cudawrap.h"
#include "graph.h"
#include "topo.h"
#include "discovery/topo_discovery.h"
#include <cstring>
#include "comm.h"
#include "nccl.h"
#include "nvmlwrap.h"
#include "coll_net.h"
#if defined(NCCL_OS_WINDOWS)
#include "gin/gin_host_win_stub.h"
#else
#include "gin.h"
#endif
#include "rma.h"
#include "transport.h"
#include <sys/stat.h>
#include <fcntl.h>
#include "cpuset.h"
#include "bootstrap.h"
#include <algorithm>
#include <cmath>
#include <mutex>
#include "xml.h"
#ifdef USE_AMDSMI
#include "amdsmi_wrap.h"
#else
#include "rocm_smi_wrap.h"
#endif
#include "archinfo.h"
#include "os.h"
#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif
#include "topo_legacy.h"

// The .inc files define, inside ncclLegacyTopo, functions that the headers above already declare at global scope
// (topo.h, xml.h, graph.h, topo_discovery.h). Their arguments are global types, so argument-dependent lookup also finds
// the global declaration, and every call to one of them is ambiguous. Giving the legacy copies their own names removes
// the clash. The renaming is only visible in this file: the .inc files are left as they are in develop, and the entry
// points ncclTopoGetSystem and ncclTopoGetNetPropertiesSnapshot keep their names to match topo_legacy.h. The defines
// come after the includes, so no header is affected, and before the declarations below, so these are renamed too.
// topo.h
#define ncclTopoGetNode ncclLegacyTopo_ncclTopoGetNode
#define ncclTopoCreateNode ncclLegacyTopo_ncclTopoCreateNode
#define ncclTopoRemoveNode ncclLegacyTopo_ncclTopoRemoveNode
#define ncclTopoConnectNodes ncclLegacyTopo_ncclTopoConnectNodes
#define ncclTopoGetSystemFromXml ncclLegacyTopo_ncclTopoGetSystemFromXml
#define ncclTopoGetCompCap ncclLegacyTopo_ncclTopoGetCompCap
#define ncclTopoGetMinNetBw ncclLegacyTopo_ncclTopoGetMinNetBw
// xml.h
#define ncclTopoGetXmlFromFile ncclLegacyTopo_ncclTopoGetXmlFromFile
#define ncclTopoDumpXmlToFile ncclLegacyTopo_ncclTopoDumpXmlToFile
#define ncclTopoGetXmlGraphFromFile ncclLegacyTopo_ncclTopoGetXmlGraphFromFile
#define ncclTopoTrimXml ncclLegacyTopo_ncclTopoTrimXml
#define ncclTopoFuseXml ncclLegacyTopo_ncclTopoFuseXml
#define ncclTopoConvertXml ncclLegacyTopo_ncclTopoConvertXml
#define xmlUnsetAttr ncclLegacyTopo_xmlUnsetAttr
// develop defines these two itself, the discovery module's xml.h now provides them
#define xmlInitAttrInt ncclLegacyTopo_xmlInitAttrInt
#define xmlInitAttrFloat ncclLegacyTopo_xmlInitAttrFloat
// topo_discovery.h
#define ncclTopoRefreshBcmP2pLinks ncclLegacyTopo_ncclTopoRefreshBcmP2pLinks
#define ncclTopoFillGpu ncclLegacyTopo_ncclTopoFillGpu
#define ncclTopoFillNet ncclLegacyTopo_ncclTopoFillNet
#define ncclTopoGetXmlCpuArch ncclLegacyTopo_ncclTopoGetXmlCpuArch
#define ncclTopoProcessNet ncclLegacyTopo_ncclTopoProcessNet
#define ncclTopoForceMerge ncclLegacyTopo_ncclTopoForceMerge
#define ncclTopoGetFusionEnv ncclLegacyTopo_ncclTopoGetFusionEnv
// graph.h
#define ncclTopoSortSystem ncclLegacyTopo_ncclTopoSortSystem
#define ncclTopoPrint ncclLegacyTopo_ncclTopoPrint
#define ncclTopoGetCpuAffinity ncclLegacyTopo_ncclTopoGetCpuAffinity
#define ncclTopoCpuType ncclLegacyTopo_ncclTopoCpuType
#define rcclTopoCpuIsRome ncclLegacyTopo_rcclTopoCpuIsRome
#define ncclTopoGetGpuCount ncclLegacyTopo_ncclTopoGetGpuCount
#define ncclTopoGetNetCount ncclLegacyTopo_ncclTopoGetNetCount
#define ncclTopoGetNvsCount ncclLegacyTopo_ncclTopoGetNvsCount
#define ncclTopoGetLocalNet ncclLegacyTopo_ncclTopoGetLocalNet
#define ncclTopoGetLocalGinDevs ncclLegacyTopo_ncclTopoGetLocalGinDevs
#define ncclTopoGetLocalRmaDevs ncclLegacyTopo_ncclTopoGetLocalRmaDevs
#define ncclTopoGetLocalGpu ncclLegacyTopo_ncclTopoGetLocalGpu
#define ncclTopoGetLocalNetCountByBw ncclLegacyTopo_ncclTopoGetLocalNetCountByBw
#define ncclTopoGetNetDevsPolicy ncclLegacyTopo_ncclTopoGetNetDevsPolicy
#define ncclTopoGetLocal ncclLegacyTopo_ncclTopoGetLocal
#define ncclTopoGetDevNodes ncclLegacyTopo_ncclTopoGetDevNodes

namespace ncclLegacyTopo {

// Every function renamed above, declared here because develop calls some of them before defining them and relied on the
// header's declaration for that. Declaring them in this namespace binds those calls to this copy and not to the
// discovery module's.
// topo.h
ncclResult_t ncclTopoGetNode(struct ncclTopoSystem* system, struct ncclTopoNode** node, int type, uint64_t id);
ncclResult_t ncclTopoCreateNode(struct ncclTopoSystem* system, struct ncclTopoNode** node, int type, uint64_t id);
ncclResult_t ncclTopoRemoveNode(struct ncclTopoSystem* system, int type, int id);
ncclResult_t ncclTopoConnectNodes(struct ncclTopoNode* node, struct ncclTopoNode* remNode, int type, float bw);
ncclResult_t ncclTopoGetSystemFromXml(struct ncclXml* xml, struct ncclTopoSystem** topoSystem, uint64_t localHostHash);
ncclResult_t ncclTopoGetCompCap(struct ncclTopoSystem* system, int* ccMin, int* ccMax);
ncclResult_t ncclTopoGetMinNetBw(struct ncclTopoSystem* system, int rank, float* bw);
// xml.h
ncclResult_t ncclTopoGetXmlFromFile(const char* xmlTopoFile, struct ncclXml* xml, int warn);
ncclResult_t ncclTopoDumpXmlToFile(const char* xmlTopoFile, struct ncclXml* xml);
ncclResult_t ncclTopoGetXmlGraphFromFile(const char* xmlGraphFile, struct ncclXml* xml);
ncclResult_t ncclTopoTrimXml(struct ncclXml* xml);
ncclResult_t ncclTopoFuseXml(struct ncclXml* dst, struct ncclXml* src);
ncclResult_t ncclTopoConvertXml(struct ncclXml* xml, uintptr_t base, int exp);
ncclResult_t xmlUnsetAttr(struct ncclXmlNode* node, const char* attrName);
// graph.h
ncclResult_t ncclTopoSortSystem(struct ncclTopoSystem* system);
ncclResult_t ncclTopoPrint(struct ncclTopoSystem* system);
ncclResult_t ncclTopoGetCpuAffinity(struct ncclTopoSystem* system, int rank, ncclAffinity* affinity);
ncclResult_t ncclTopoCpuType(struct ncclTopoSystem* system, int* arch, int* vendor, int* model);
bool rcclTopoCpuIsRome(struct ncclTopoSystem* system);
ncclResult_t ncclTopoGetGpuCount(struct ncclTopoSystem* system, int* count);
ncclResult_t ncclTopoGetNetCount(struct ncclTopoSystem* system, int* count);
ncclResult_t ncclTopoGetNvsCount(struct ncclTopoSystem* system, int* count);
ncclResult_t ncclTopoGetLocalNet(struct ncclTopoSystem* system, int rank, int channelId, int64_t* id, int* dev);
ncclResult_t ncclTopoGetLocalGinDevs(struct ncclComm* comm, int* localGinDevs, int* localGinCount);
ncclResult_t ncclTopoGetLocalRmaDevs(struct ncclComm* comm, int* localRmaDevs, int* localRmaCount);
ncclResult_t ncclTopoGetLocalGpu(struct ncclTopoSystem* system, int64_t netId, int* gpuIndex);
ncclResult_t ncclTopoGetLocalNetCountByBw(struct ncclTopoSystem* system, int gpu, int* count, float* bw);
ncclResult_t ncclTopoGetNetDevsPolicy(enum netDevsPolicy* policy, int* policyNum);
ncclResult_t ncclTopoGetLocal(struct ncclTopoSystem* system, int type, int index, int resultType,
                              int locals[NCCL_TOPO_MAX_NODES], int* localCount, int* pathType);
ncclResult_t ncclTopoGetDevNodes(struct ncclTopoSystem* system, int64_t baseId, struct ncclTopoNode** nodes,
                                 int* nNodes);
// topo_discovery.h (develop's topo.h and xml.h declared these)
ncclResult_t ncclTopoRefreshBcmP2pLinks(void);
ncclResult_t ncclTopoFillGpu(struct ncclXml* xml, const char* busId, struct ncclXmlNode** gpuNode);
ncclResult_t ncclTopoFillNet(struct ncclXml* xml, const char* tagName, const char* pciPath, const char* netName,
                             struct ncclXmlNode** netNode, struct ncclXmlNode* forceParent = NULL);
ncclResult_t ncclTopoGetXmlCpuArch(ncclXml* xml, int* cpuArch);
ncclResult_t ncclTopoProcessNet(ncclXml* xml, const char* dumpXmlFile, struct ncclTopoNetInfo* net);
ncclResult_t ncclTopoForceMerge(struct ncclXml* xml, struct ncclTopoNetInfo* netInfo, int* placedDevs,
                                ncclNetProperties_t* propsList, struct ncclXmlNode** physNetNodes, int nPhysDevs);
ncclResult_t ncclTopoGetFusionEnv(int* mergeLevel, const char** forceMerge, int cudaCompCap, int cpuArch);
extern struct kvDict kvDictCpuArch[];
extern struct kvDict nicPathKvList[];

#include "xml_develop.inc"
#include "topo_develop.inc"

}  // namespace ncclLegacyTopo
