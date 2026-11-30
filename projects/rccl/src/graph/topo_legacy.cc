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

namespace ncclLegacyTopo {

// develop's topo.h and xml.h declared these and the discovery module moved them out. They are declared here so that a
// call made before the definition below binds to this namespace's copy and not to the discovery module's.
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
