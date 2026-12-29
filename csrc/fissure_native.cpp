#include "blocks.hpp"
#include "clock.hpp"
#include "graph.hpp"
#include "propose.hpp"
#include "pair.hpp"
#include "unimodal.hpp"
#include "strides.hpp"
#include "ballot.hpp"
#include "settle.hpp"
#include "provenance.hpp"

#if defined(__GLIBC__)
#include <cstdlib>
#include <malloc.h>
namespace {
struct _FissureMallocTune {
  _FissureMallocTune() {
    const char* no_m = std::getenv("FISSURE_NO_MALLOPT");
    if (!(no_m && no_m[0] && !(no_m[0] == '0' && no_m[1] == '\0'))) {
      mallopt(M_MMAP_THRESHOLD, 4 * 1024 * 1024);
    }
  }
} _fissure_malloc_tune;
}  // namespace
#endif

using namespace fissure;

namespace {
template <class F>
int guard(F&& f) {
  try {
    f();
    return 0;
  } catch (const OutOfSpace&) {
    return 5;
  } catch (const std::bad_alloc&) {
    return 1;
  } catch (const std::domain_error&) {
    return 3;
  } catch (const std::range_error&) {
    return 4;
  } catch (...) {
    return 2;
  }
}
}  // namespace

extern "C" int fissure_lanes() { return kLanes; }

#include "api_dense.inc"
#include "api_rows.inc"  // exports extern "C" fissure_row_hash (TD-269) & row/landmark APIs
#include "api_blocks.inc"
#include "grouped.hpp"
#include "api_neighbors.inc"
#include "api_graph.inc"
#include "api_propose.inc"
#include "api_coarsen.inc"
