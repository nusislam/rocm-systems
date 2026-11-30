/*************************************************************************
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_TOPO_LEGACY_H_
#define NCCL_TOPO_LEGACY_H_

#include "topo.h"

// The topology path as it is in develop (topo_develop.inc and xml_develop.inc, compiled by topo_legacy.cc). It is used
// unless RCCL_TOPO_DISCOVERY_MODULE_ENABLE=1; see ncclTopoGetSystem and ncclTopoGetNetPropertiesSnapshot in topo.cc.
namespace ncclLegacyTopo {
ncclResult_t ncclTopoGetSystem(struct ncclComm* comm, struct ncclTopoSystem** system, const char* dumpXmlFile);
ncclResult_t ncclTopoGetNetPropertiesSnapshot(struct ncclComm* comm, bool requireCommInitialized,
                                              struct ncclTopoNetPropertiesSnapshot** snapshots, int* nSnapshots);
}  // namespace ncclLegacyTopo

#endif
