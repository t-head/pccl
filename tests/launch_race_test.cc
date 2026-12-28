// SPDX-License-Identifier: BSD-3-Clause
// Compiled by launch_race_test.py with the production strong stream, barrier,
// prepare, finish and group launch implementations. Streams carry work bits.
#include <atomic>
#include <cassert>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <mutex>
#include <pthread.h>
#include <thread>
#include <vector>
#include "param.h"

#if defined(__SANITIZE_THREAD__) && defined(__GNUC__) && !defined(__clang__)
// GCC warns that TSan cannot model the queue and barrier's atomic fences.
// Keep that diagnostic visible without making the TSan build fail under -Werror.
#pragma GCC diagnostic warning "-Wtsan"
#endif

using ncclResult_t = int;
constexpr int ncclInProgress = 7;
constexpr int ncclSuccess = 0, ncclUnhandledHggcError = 1, ncclSystemError = 2;
constexpr int ncclInternalError = 3, ncclInvalidUsage = 5;
std::atomic<int> warnings{0}, streams{0}, events{0};
#define WARN(...) do { ++warnings; } while (0)
#define ERROR(...) do {} while (0)
#define INFO(...) do {} while (0)
#define NCCLCHECK(call) do { int rc = (call); if (rc) return rc; } while (0)
#define NCCLCHECKGOTO(call, res, label) do { res = (call); if (res) goto label; } while (0)
#define NCCLCHECKIGNORE(call, res) do { int rc = (call); if (rc && !(res)) res = rc; } while (0)
#define HGCHECK NCCLCHECK
#define HGGCCHECK NCCLCHECK
#define HGGCCHECKGOTO NCCLCHECKGOTO
#define HGGCCHECKIGNORE(call) do { int rc = (call); assert(!rc); } while (0)
static bool pcclParamIsCacheDisabled(const char*) { return false; }
// INSERT_PARAMS

using HGcontext = int*;
int devices[4];
thread_local int device;
int hggcGetDevice(int* d) { *d = device; return 0; }
int hggcSetDevice(int d) { device = d; return 0; }
int hgCtxGetCurrent(HGcontext* c) { *c = device < 0 ? nullptr : &devices[device]; return 0; }

using hggcHostFn_t = void(*)(void*);
struct Object { hggcHostFn_t fn; void* arg; };
struct Graph {
  unsigned long long id;
  std::vector<Object> dtors;
  explicit Graph(unsigned long long n) : id(n) {}
  ~Graph() { for (auto o : dtors) o.fn(o.arg); }
};
using hggcGraph_t = Graph*;
using hggcUserObject_t = Object;
using hggcGraphNode_t = unsigned;
struct Stream { Graph* graph; unsigned bits; };
using hggcStream_t = Stream*;
using hggcEvent_t = unsigned*;
using hggcStreamCaptureStatus = int;
struct hggcHostNodeParams { hggcHostFn_t fn; void* userData; };
constexpr int hggcEventDisableTiming = 1, hggcStreamCaptureStatusActive = 1;
constexpr int hggcStreamSetCaptureDependencies = 1, hggcStreamAddCaptureDependencies = 0;
constexpr int hggcUserObjectNoDestructorSync = 0, hggcGraphUserObjectMove = 0;
bool failEvent, failWait, failCreate, failRetain, deferRelease;
Object pendingRelease{};
int releases;
struct hggcEitInterface {
  static hggcEitInterface getInstance() { return {}; }
  int wrapHggcStreamCreateForCopyEngine(Stream** s) { *s = new Stream{}; ++streams; return 0; }
};
int hggcStreamDestroy(Stream* s) { delete s; --streams; return 0; }
int hggcStreamSynchronize(Stream*) { return 0; }
int hggcEventCreateWithFlags(unsigned** p, int) {
  if (failEvent) return 1;
  *p = new unsigned(0);
  ++events;
  return 0;
}
int hggcEventDestroy(unsigned* p) { delete p; --events; return 0; }
int hggcEventRecord(unsigned* e, Stream* s) { *e = s->bits; return 0; }
int hggcStreamWaitEvent(Stream* s, unsigned* e, int) {
  if (failWait) return 1;
  s->bits |= *e;
  return 0;
}
int hggcUserObjectCreate(Object* o, void* arg, hggcHostFn_t fn, int, int) {
  if (failCreate) return 1;
  *o = {fn, arg};
  return 0;
}
int hggcUserObjectRelease(Object o, int refs) {
  assert(refs == 1 && !pendingRelease.fn);
  ++releases;
  if (deferRelease) pendingRelease = o;
  else o.fn(o.arg);
  return 0;
}
int hggcGraphRetainUserObject(Graph* g, Object o, int, int) {
  if (failRetain) return 1;
  g->dtors.push_back(o);
  return 0;
}
int hggcStreamGetCaptureInfo(Stream* s, int* status, unsigned long long* id,
                             Graph** graph, unsigned const** nodes, void*, size_t* count) {
  *status = s->graph != nullptr;
  *id = s->graph ? s->graph->id : ULLONG_MAX;
  if (graph) *graph = s->graph;
  if (nodes) *nodes = &s->bits;
  if (count) *count = 1;
  return 0;
}
int hggcStreamGetCaptureInfo_v2(Stream* s, int* status, unsigned long long* id,
                                Graph** graph, unsigned const** nodes, size_t* count) {
  return hggcStreamGetCaptureInfo(s, status, id, graph, nodes, nullptr, count);
}
unsigned combine(unsigned const* nodes, size_t count) {
  unsigned bits = 0;
  for (size_t i = 0; i < count; ++i) bits |= nodes[i];
  return bits;
}
int hggcStreamUpdateCaptureDependencies(Stream* s, unsigned* nodes, size_t count, int reset) {
  if (reset) s->bits = 0;
  s->bits |= combine(nodes, count);
  return 0;
}
int hggcStreamUpdateCaptureDependencies(Stream* s, unsigned* nodes, void*, size_t count, int reset) {
  return hggcStreamUpdateCaptureDependencies(s, nodes, count, reset);
}
int hggcGraphAddEventWaitNode(unsigned* out, Graph*, unsigned*, int, unsigned* e) {
  *out = *e;
  return 0;
}
int hggcGraphAddEventRecordNode(unsigned* out, Graph*, unsigned* nodes, int n, unsigned* e) {
  *out = *e = combine(nodes, n);
  return 0;
}
int hggcGraphAddHostNode(unsigned*, Graph*, unsigned*, int, hggcHostNodeParams*) { return 0; }
thread_local std::vector<Object> deferred;
bool failHostSubmit;
int hggcLaunchHostFunc(Stream*, hggcHostFn_t fn, void* arg) {
  if (failHostSubmit) return ncclUnhandledHggcError;
  deferred.push_back({fn, arg});
  return 0;
}
// INSERT_STRONG_STREAM

constexpr int ncclGroupTaskTypeCollective = 0, ncclLaunchModeGroup = 1;
int ncclParamLaunchMode;
bool ncclCudaLaunchBlocking;
thread_local int ncclGroupError;
constexpr int ncclGroupTaskTypeSymRegister = 1, ncclGroupTaskTypeNum = 2;
using ncclComm_t = struct Comm*;
uint64_t clockNano() { return 0; }
extern thread_local struct ncclThreadSignal ncclThreadSignalLocalInstance;
// INSERT_QUEUES
thread_local struct ncclThreadSignal ncclThreadSignalLocalInstance;
struct ncclProxyOp { ncclProxyOp* enqNext; };
struct ncclTaskColl { ncclTaskColl* next; };
struct ncclTaskP2p { ncclTaskP2p* next; };
struct ncclTaskRma { ncclTaskRma* next; };
struct ncclMemManagerTask { ncclMemManagerTask* next; };
// groupCleanup also drains these queues for symmetric registration jobs.
struct RegistrationTask { RegistrationTask* next; void* reqs; };
using RegistrationQueue = ncclIntruQueue<RegistrationTask, &RegistrationTask::next>;
void freeDevCommRequirements(void*) { std::abort(); }
struct pcclSymkDevWorkArgs4K { void* unused; };
// INSERT_PLAN_PREFIX
  bool hasProxyOps;
  int workStorageType;
  size_t kernelArgsSize;
  void *workBufPersistent, *kernelSymkArgs;
  ncclIntruQueue<ncclProxyOp, &ncclProxyOp::enqNext> proxyOpQueue;
  ncclIntruQueue<ncclTaskRma, &ncclTaskRma::next> rmaTaskQueueCe;
  ncclIntruQueue<ncclTaskColl, &ncclTaskColl::next> collTaskQueue;
  ncclIntruQueue<ncclTaskP2p, &ncclTaskP2p::next> p2pTaskQueue;
  ncclIntruQueue<ncclCommCallback, &ncclCommCallback::next> cleanupQueue;
};
struct ncclCudaStreamList { Stream* stream; ncclCudaStreamList* next; };
struct ncclKernelPlanner {
  ncclCudaGraph capturingGraph;
  ncclCudaStreamList* streams;
  ncclKernelPlan* unlaunchedPlansHead;
  bool persistent;
  int collBytesTotal;
  struct Peer { int value; } *peers;
  ncclIntruQueue<ncclTaskRma, &ncclTaskRma::next>* rmaTaskQueues;
  ncclIntruQueue<ncclKernelPlan, &ncclKernelPlan::next> planQueue;
  ncclIntruQueue<ncclCommCallback, &ncclCommCallback::next> collCleanupQueue;
};
struct Shared { ncclStrongStream deviceStream, hostStream; unsigned* scratchEvent; int persistentRefs; };
struct Comm {
  int hggcDev, intraRanks;
  Comm *intraComm0, *groupNext[ncclGroupTaskTypeNum], *preconnectNext;
  int nRanks, localPersistentRefs, memScoped, asyncResult;
  int *abortFlag, *abortFlagDev;
  ncclCommCallback registration;
  struct { int numRmaCtx; bool blocking; } config;
  ncclMemoryPool memPool_ncclKernelPlan, memPool_ncclTaskRma, memPool_ncclProxyOp;
  ncclMemoryPool memPool_ncclTaskP2p, memPool_ncclTaskColl, memPool_kernelSymkArgs;
  struct { RegistrationQueue regTaskQueue, commCreateTaskQueue; } devrState;
  RegistrationQueue rmaCeInitTaskQueue;
  ncclIntruQueue<ncclMemManagerTask, &ncclMemManagerTask::next> suspendTaskQueue, resumeTaskQueue;
  ncclIntruQueueMpsc<ncclCommCallback, &ncclCommCallback::next> callbackQueue;
  uint32_t intraBarrierPhase;
  uint64_t intraBarrierCounter, intraBarrierGate;
  int hgtxMessageIndex, workFifoProduced, workFifoProducedLastRecorded, workFifoBytes, eventCallbackQueue;
  ncclHggcContext* context;
  Shared* sharedRes;
  ncclKernelPlanner planner;
  unsigned mark;
};
struct ncclAsyncJob {
  ncclAsyncJob* next;
  int (*func)(ncclAsyncJob*);
  int state;
  bool destroyFlag;
  int *abortFlag, *abortFlagDev, *childAbortFlag, *childAbortFlagDev;
  Comm* comm;
  void (*undo)(ncclAsyncJob*);
  void (*destructor)(void*);
};
void ncclMemoryStackPop(int* depth) { assert(--*depth == 0); }
int ncclCommSetAsyncError(Comm* c, int result) { return c->asyncResult = result; }
void ncclFree(void*) { std::abort(); }
constexpr int ncclDevWorkStorageTypeArgs = 1, ncclDevWorkStorageTypePersistent = 2;
// INSERT_CLEANUP
// INSERT_BARRIERS
struct Callback { unsigned* event; int fn; };
struct KernelFinishCallback { Callback base; int workFifoConsumed; };
int KernelFinishCallback_fn;
int ncclCalloc(KernelFinishCallback**, int) { std::abort(); }
void ncclIntruQueueEnqueue(int*, Callback*) { std::abort(); }
#define HGGCRT_CB
#define PCCL_HGTX3_FUNC_RANGE
using hggcStreamCaptureMode = int;
constexpr int hggcStreamCaptureModeRelaxed = 1;
int hggcThreadExchangeStreamCaptureMode(int*) { return 0; }
int hggcFree(void*) { std::abort(); }
int ncclProfilerStartGroupEvent(ncclKernelPlan*) { return 0; }
int ncclProfilerStartTaskEvents(ncclKernelPlan*) { return 0; }
int ncclProfilerStopGroupEvent(ncclKernelPlan*) { return 0; }
int ncclProfilerStopTaskEvents(ncclKernelPlan*) { return 0; }
int uploadProxyOps(Comm*, ncclKernelPlan*) { return 0; }
int ncclProxyStart(Comm*) { return 0; }
// INSERT_ENQUEUE
thread_local std::vector<unsigned> trace;
thread_local int uploads, planned;
thread_local std::promise<void>* entered;
thread_local std::shared_future<void>* resume;
int ncclLaunchPlan(Comm* c) {
  assert(device == c->hggcDev);
  ++planned;
  for (auto* plan = c->planner.unlaunchedPlansHead; plan;) {
    auto* next = plan->next;
    plan->comm = c;
    plan->reclaimer.fn = reclaimPlan;
    plan->persistent = c->planner.persistent;
    ncclIntruQueueEnqueue(&c->planner.planQueue, plan);
    if (!ncclIntruQueueEmpty(&c->planner.collCleanupQueue))
      ncclIntruQueueEnqueue(&plan->cleanupQueue, ncclIntruQueueDequeue(&c->planner.collCleanupQueue));
    if (plan->persistent) {
      ++c->localPersistentRefs;
      ++c->sharedRes->persistentRefs;
    }
    plan = next;
  }
  return 0;
}
int ncclLaunchKernelBefore_NoUncapturedHggc(Comm*, ncclKernelPlan*) {
  assert(trace.empty());
  ++uploads;
  return 0;
}
int ncclLaunchKernel(Comm* c, ncclKernelPlan*) {
  assert(device == c->hggcDev);
  trace.push_back(c->mark);
  if (entered) {
    entered->set_value();
    entered = nullptr;
    resume->get();
  }
  c->planner.streams->stream->bits |= c->mark;
  return 0;
}
#define ncclLaunchCeColl ncclLaunchKernel
#define pcclP2pDmaLaunch ncclLaunchKernel
#define ncclLaunchRma ncclLaunchKernel
// INSERT_GROUP

// Run the production groupLaunch with empty async jobs and one synthetic
// registration callback per captured communicator. Count outside the planner
// because groupCleanup resets it on failure.
using Jobs = ncclIntruQueue<ncclAsyncJob, &ncclAsyncJob::next>;
struct ncclGroupJob {
  ncclAsyncJob base;
  Comm* groupCommHead[ncclGroupTaskTypeNum];
  Comm* groupCommPreconnectHead;
  Jobs asyncJobs;
  bool abortFlag;
};
struct ncclSimInfo_t {};
struct ncclPreconnectJob { ncclAsyncJob base; Comm* comm; };
struct ncclGroupSymmetricJob { ncclAsyncJob base; Comm* comm; };
constexpr int ncclGroupJobRunning = 1;
int ncclP2pPreconnectFunc(ncclAsyncJob*) { std::abort(); }
int ncclCommGroupRegisterSymmetric(ncclAsyncJob*) { std::abort(); }
void ncclPreconnectDeinit(void*) { std::abort(); }
template<class T> int ncclCalloc(T**, int) { std::abort(); }
int asyncJobLaunch(Jobs* jobs, bool*) {
  assert(ncclIntruQueueEmpty(jobs));
  return ncclSuccess;
}
struct Counts { int prepared, registered, attached, released; };
thread_local Counts counts;
int ncclPrepareTasksAndCollPreconnect(Comm* c, ncclSimInfo_t*, Jobs*) {
  ++counts.prepared;
  return hggcSetDevice(c->hggcDev);
}
int releaseRegistration(Comm* c, ncclCommCallback* cb) {
  assert(cb == &c->registration);
  ++counts.released;
  return ncclSuccess;
}
int ncclTasksRegAndEnqueue(Comm* c) {
  assert(device == c->hggcDev);
  ++counts.registered;
  if (ncclCudaGraphValid(c->planner.capturingGraph)) {
    ++counts.attached;
    c->registration.fn = releaseRegistration;
    ncclIntruQueueEnqueue(&c->planner.collCleanupQueue, &c->registration);
  }
  return ncclSuccess;
}
// INSERT_LAUNCH

int runGroup(Comm* head, bool simulate = false) {
  ncclGroupJob job{};
  ncclSimInfo_t info{};
  job.groupCommHead[ncclGroupTaskTypeCollective] = head;
  counts = {};
  planned = uploads = 0;
  trace.clear();
  device = 3;
  return groupLaunch(&job.base, simulate ? &info : nullptr);
}

bool ordered, fatal;
struct Fixture {
  Comm c{};
  Shared shared{};
  Stream user{}, extra{};
  ncclCudaStreamList tail{&extra, nullptr}, first{&user, &tail};
  ncclKernelPlan plans[3]{};

  Fixture(int dev, unsigned mark, int n = 1, Graph* graph = nullptr, int mode = 2) {
    device = dev;
    c.hggcDev = dev;
    c.intraRanks = 1;
    c.intraComm0 = &c;
    c.sharedRes = &shared;
    c.mark = mark;
    assert(!ncclStrongStreamConstruct(&shared.deviceStream));
    assert(!ncclStrongStreamConstruct(&shared.hostStream));
    if (pcclParamLaunchOrderImplicit()) assert(!ncclHggcContextTrack(&c.context));
    assert((c.context != nullptr) == ordered);
    user.graph = extra.graph = graph;
    assert(!ncclCudaGetCapturingGraph(&c.planner.capturingGraph, &user, mode));
    c.planner.streams = &first;
    c.planner.persistent = graph != nullptr;
    c.memScoped = 1;
    c.planner.unlaunchedPlansHead = n ? plans : nullptr;
    for (int i = 1; i < n; ++i) plans[i-1].next = plans + i;
  }
  ~Fixture() {
    if (c.context) assert(!ncclHggcContextDrop(c.context));
    assert(!ncclStrongStreamDestruct(&shared.deviceStream));
    assert(!ncclStrongStreamDestruct(&shared.hostStream));
  }
  void link(Fixture& other, bool sibling) {
    c.groupNext[0] = &other.c;
    if (sibling) {
      c.intraRanks = other.c.intraRanks = 2;
      other.c.intraComm0 = &c;
    }
  }
  int launch() {
    trace.clear();
    planned = uploads = 0;
    device = 3;
    int result = doLaunches(&c);
    assert(device == 3);
    return result;
  }
};

void grouped(Graph* graph) {
  Fixture a(0, 1, 3, graph), b(1, 2, 1, graph), c(0, 4, 1, graph), d(1, 8, 1, graph);
  a.link(b, true);
  b.link(c, false);
  c.link(d, true);
  a.plans[1].isCeColl = a.plans[2].isCeP2p = c.plans[0].isRma = true;
  a.extra.bits = 16;
  if (ordered) {
    assert(a.c.context == c.c.context && a.c.context != b.c.context);
    assert(a.c.context->refCount == 2);
  }
  assert(!a.launch() && uploads == 6);
  assert((trace == std::vector<unsigned>{1, 2, 1, 1, 4, 8}));
  assert(a.user.bits == 17 && b.user.bits == 2);
  assert(c.user.bits == (ordered ? 21u : 4u));
  assert(d.extra.bits == (ordered ? 10u : 8u));
  assert(ncclIntruQueueEmpty(&a.c.planner.planQueue) && ncclIntruQueueEmpty(&c.c.planner.planQueue));
}

// A enters its kernel. B must finish before A resumes even when fatal is off.
// The thread that lost ownership (A) checks it at release.
void overlap(Graph* first, Graph* second, int dev, int mode) {
  Fixture a(0, 1, 1, first, mode), b(dev, 2, 1, second, mode);
  std::promise<void> ready, proceed;
  auto wait = proceed.get_future().share();
  int before = warnings;
  auto rc = std::async(std::launch::async, [&] {
    entered = &ready;
    resume = &wait;
    return a.launch();
  });
  ready.get_future().get();
  assert(!b.launch());
  proceed.set_value();
  bool report = ordered && fatal && mode == 2 && first == second && dev == 0;
  assert(rc.get() == (report ? ncclInvalidUsage : ncclSuccess));
  assert(warnings == before + int(report));
}

// Eight threads must all reach launch together. Only the final acquirer
// on each device can retain ownership until release.
void simultaneous() {
  std::promise<void> start;
  auto gate = start.get_future().share();
  std::promise<void> ready[8], finish;
  auto done = finish.get_future().share();
  std::future<int> jobs[8];
  int before = warnings;
  for (int i = 0; i < 8; ++i) {
    jobs[i] = std::async(std::launch::async, [&, i] {
      Fixture f(i % 2, 1u << i);
      auto wait = done;
      entered = &ready[i];
      resume = &wait;
      gate.wait();
      return f.launch();
    });
  }
  start.set_value();
  for (auto& r : ready) r.get_future().get();
  finish.set_value();
  int errors = 0;
  for (auto& job : jobs) {
    int rc = job.get();
    assert(rc == ncclSuccess || rc == ncclInvalidUsage);
    errors += rc != ncclSuccess;
  }
  assert(errors == (ordered && fatal ? 6 : 0));
  assert(warnings == before + errors);
}

void checkStrongStream() {
  ncclStrongStream ss{};
  assert(!ncclStrongStreamConstruct(&ss));
  auto live = ncclCudaGraphNone(2);
  assert(!ncclStrongStreamAcquireUncaptured(&ss, 2));
  std::thread t([&] {
    assert(!ncclStrongStreamAcquire(live, &ss));
    assert(!ncclStrongStreamRelease(live, &ss));
  });
  t.join();
  assert(ncclStrongStreamRelease(live, &ss) == (fatal ? ncclInvalidUsage : ncclSuccess));
  assert(!ncclStrongStreamAcquireUncaptured(&ss, 2));
  assert(!ncclStrongStreamRelease(live, &ss));
  // No context lock protects ordinary strong streams. Exercise only the
  // live owner while no event or graph updates are necessary.
  auto acquire = [&] {
    for (int i = 0; i < 100; ++i) {
      assert(!ncclStrongStreamAcquire(live, &ss));
      int rc = ncclStrongStreamRelease(live, &ss);
      assert(rc == ncclSuccess || (fatal && rc == ncclInvalidUsage));
    }
  };
  std::thread racer(acquire);
  acquire();
  racer.join();
  for (unsigned long long id = 100; id < 103; ++id) {
    Graph g(id);
    ncclCudaGraph graph{&g, id, 2};
    int before = releases;
    failCreate = true;
    assert(ncclStrongStreamAcquire(graph, &ss) == ncclUnhandledHggcError);
    failCreate = false;
    assert(!ss.graphHead && releases == before);
    deferRelease = id % 2;
    failRetain = true;
    assert(ncclStrongStreamAcquire(graph, &ss) == ncclUnhandledHggcError);
    failRetain = false;
    assert(!ss.graphHead && releases == before + 1 && g.dtors.empty());
    assert(!ncclStrongStreamAcquire(graph, &ss));
    assert(!ncclStrongStreamRelease(graph, &ss));
    if (deferRelease) {
      assert(pendingRelease.fn);
      pendingRelease.fn(pendingRelease.arg);
      pendingRelease = {};
      deferRelease = false;
    }
  }
  assert(!ncclStrongStreamDestruct(&ss));
}

void checkContext() {
  ncclHggcContext* context = nullptr;
  device = -1;
  assert(ncclHggcContextTrack(&context) == ncclUnhandledHggcError && !context);
  device = 0;
  failEvent = true;
  assert(ncclHggcContextTrack(&context) == ncclUnhandledHggcError && !context);
  failEvent = false;
  assert(!streams && !events);
  assert(!ncclHggcContextTrack(&context));
  std::vector<std::thread> workers;
  for (int i = 0; i < 8; ++i) workers.emplace_back([&] {
    for (int n = 0; n < 100; ++n) {
      ncclHggcContext* other;
      assert(!ncclHggcContextTrack(&other) && other == context);
      assert(!ncclHggcContextDrop(other));
    }
  });
  for (auto& worker : workers) worker.join();
  assert(context->refCount == 1);
  assert(!ncclHggcContextDrop(context));
  assert(!contextHead && !events && !streams);
}

// The first rank loses stream ownership after all ranks have submitted work.
// Later siblings must still publish completion before group cleanup.
void cleanupAfterRace(Graph* graph, bool hostCallback) {
  if (!ordered || !fatal) return;
  Fixture a(0, 1, 1, graph), sibling(1, 2, 1, graph), later(1, 4), other(0, 8, 1, graph);
  a.link(sibling, true);
  sibling.link(later, false);
  a.c.hgtxMessageIndex = sibling.c.hgtxMessageIndex = 42;
  sibling.plans[0].hasProxyOps = hostCallback;
  ncclCudaLaunchBlocking = hostCallback;
  std::promise<void> ready, proceed;
  auto wait = proceed.get_future().share();
  auto result = std::async(std::launch::async, [&] {
    entered = &ready;
    resume = &wait;
    int rc = a.launch();
    assert(rc == ncclInvalidUsage && (trace == std::vector<unsigned>{1, 2}));
    assert(a.extra.bits == a.user.bits && sibling.extra.bits == 2);
    assert(!a.c.hgtxMessageIndex && !sibling.c.hgtxMessageIndex);
    assert(ncclIntruQueueEmpty(&sibling.c.planner.planQueue));
    assert(*sibling.c.context->launchOrder.serialEvent == 2);
    ncclComm_t heads[ncclGroupTaskTypeNum] = {&a.c};
    ncclIntruQueue<ncclAsyncJob, &ncclAsyncJob::next> jobs{};
    groupCleanup(heads, &jobs, rc);
    groupCleanup(heads, &jobs, rc); // Blocking propagation can enter cleanup again.
    assert(!heads[0]);
    for (auto* f : {&a, &sibling, &later}) {
      assert(f->c.asyncResult == rc && f->c.memScoped == 0);
      assert(f->c.groupNext[0] == reinterpret_cast<Comm*>(0x1));
      assert(ncclIntruQueueEmpty(&f->c.planner.planQueue));
    }
    // The last clique never ran. Only this plan belongs to groupCleanup.
    assert(later.c.memPool_ncclKernelPlan.head != nullptr);
    assert(later.c.memPool_ncclKernelPlan.head->next == nullptr);
    assert(ncclIntruQueueMpscEmpty(&later.c.callbackQueue));
    assert(deferred.size() == unsigned(hostCallback));
    for (auto o : deferred) o.fn(o.arg);
    deferred.clear();
    if (graph) { // Simulate graph destruction after group cleanup.
      persistentDestructor(a.plans);
      persistentDestructor(sibling.plans);
    }
    for (auto* f : {&a, &sibling}) {
      auto& pool = f->c.memPool_ncclKernelPlan;
      assert(!ncclIntruQueueMpscEmpty(&f->c.callbackQueue));
      assert(pool.head == nullptr);
      assert(!ncclCommPollCallbacks(&f->c, false));
      assert(pool.head != nullptr && pool.head->next == nullptr);
      assert(ncclIntruQueueMpscEmpty(&f->c.callbackQueue));
      assert(!f->c.localPersistentRefs && !f->shared.persistentRefs);
    }
    return rc;
  });
  ready.get_future().get();
  assert(!other.launch());
  proceed.set_value();
  assert(result.get() == ncclInvalidUsage);
  ncclCudaLaunchBlocking = false;
}

void cleanupFailedSubmission() {
  Fixture f(0, 1);
  f.plans[0].hasProxyOps = true;
  ncclCudaLaunchBlocking = failHostSubmit = true;
  int rc = f.launch();
  ncclCudaLaunchBlocking = failHostSubmit = false;
  assert(rc == ncclUnhandledHggcError && deferred.empty());
  ncclComm_t heads[ncclGroupTaskTypeNum] = {&f.c};
  ncclIntruQueue<ncclAsyncJob, &ncclAsyncJob::next> jobs{};
  groupCleanup(heads, &jobs, rc);
  assert(ncclIntruQueueMpscEmpty(&f.c.callbackQueue));
  assert(f.c.memPool_ncclKernelPlan.head != nullptr && !f.c.memPool_ncclKernelPlan.head->next);
}

void captureConsistency(Graph& g, Graph& h) {
  // A mixed clique must fail before registration, including for earlier and
  // later captured cliques. Test both directions and both group entry paths.
  for (bool simulate : {false, true}) {
    for (bool reverse : {false, true}) {
      Fixture first(0, 1, 1, &g), x(0, 2, 1, reverse ? &g : nullptr);
      Fixture y(1, 4, 1, reverse ? nullptr : &h), last(1, 8, 1, &h);
      first.link(x, false);
      x.link(y, true);
      y.link(last, false);
      for (auto* f : {&first, &x, &y, &last}) f->c.config.blocking = simulate;
      int rc = runGroup(&first.c, simulate);
      assert(rc == ncclInvalidUsage && device == 3);
      assert(!counts.prepared && !counts.registered && !counts.attached && !counts.released);
      assert(!planned && !uploads && trace.empty());
      for (auto* f : {&first, &x, &y, &last}) {
        assert(!f->c.intraBarrierGate && !f->c.memScoped && !f->c.localPersistentRefs);
        if (!f->c.config.blocking) assert(f->c.asyncResult == rc);
      }
    }
  }
  // Capture state is per clique, and sibling devices can have distinct graph IDs.
  Fixture first(0, 1), x(0, 2, 1, &g), y(1, 4, 1, &h);
  first.link(x, false);
  x.link(y, true);
  assert(!runGroup(&first.c) && planned == 3 && uploads == 3 && trace.size() == 3);
  assert(counts.prepared == 3 && counts.registered == 3 && counts.attached == 2 && !counts.released);
  for (auto* f : {&x, &y}) {
    persistentDestructor(f->plans);
    assert(!ncclCommPollCallbacks(&f->c, false));
    assert(!f->c.localPersistentRefs);
  }
  assert(counts.released == 2);
}

int main(int argc, char** argv) {
  assert(argc == 4);
  ordered = std::atoi(argv[1]);
  ncclParamLaunchMode = std::atoi(argv[2]);
  fatal = std::atoi(argv[3]);
  assert(pcclParamLaunchOrderImplicit() == ordered && pcclParamLaunchRaceFatal() == fatal);
  checkContext();
  checkStrongStream();
  simultaneous();
  {
    Graph g(17), h(23);
    grouped(nullptr);
    grouped(&g);
    overlap(nullptr, nullptr, 0, 2);
    overlap(&g, &g, 0, 2);
    overlap(&g, &h, 0, 2);
    overlap(nullptr, &h, 0, 2);
    overlap(nullptr, nullptr, 1, 2);
    for (int mode : {0, 1}) {
      overlap(nullptr, nullptr, 0, mode);
      overlap(&g, &g, 0, mode);
    }
    Fixture a(0, 1), b(0, 2), empty(0, 4, 0);
    assert(!a.launch() && !empty.launch() && !uploads);
    assert(!b.launch() && b.user.bits == (ordered ? 3u : 2u));
    Fixture error(0, 8);
    failWait = true;
    assert(error.launch() == ncclUnhandledHggcError);
    failWait = false;
    cleanupAfterRace(nullptr, false);
    cleanupAfterRace(nullptr, true);
    cleanupAfterRace(&g, false);
    cleanupFailedSubmission();
    captureConsistency(g, h);
  }
  assert(!streams && !events && !contextHead);
  std::printf("order=%d barrier=%d fatal=%d PASS\n", ordered, ncclParamLaunchMode, fatal);
}
