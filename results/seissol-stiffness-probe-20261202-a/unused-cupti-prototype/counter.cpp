// Profile one warmed stiffness launch with the installed CUPTI range profiler.
// Called once per process, outside all timing series.
#include <cuda.h>
#include <cupti_target.h>
#include <cupti_profiler_target.h>
#include <cupti_profiler_host.h>
#include <cupti_range_profiler.h>
#include <cstdio>
#include <vector>

#define PARAM(type, name) type name{type##_STRUCT_SIZE}
#define CHECK(call) do { auto rc = (call); if (rc != CUPTI_SUCCESS) { \
    const char* message = nullptr; cuptiGetResultString(rc, &message); \
    std::fprintf(stderr, "%s: %s\n", #call, message); return 1; } } while (0)

extern "C" int collect(int (*launch)()) {
    CUcontext ctx;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || !ctx) return 2;
    PARAM(CUpti_Profiler_Initialize_Params, init);
    CHECK(cuptiProfilerInitialize(&init));
    PARAM(CUpti_Device_GetChipName_Params, chip);
    CHECK(cuptiDeviceGetChipName(&chip));
    PARAM(CUpti_RangeProfiler_Enable_Params, enable);
    enable.ctx = ctx;
    CHECK(cuptiRangeProfilerEnable(&enable));
    auto range = enable.pRangeProfilerObject;

    PARAM(CUpti_Profiler_Host_Initialize_Params, host);
    host.profilerType = CUPTI_PROFILER_TYPE_RANGE_PROFILER;
    host.pChipName = chip.pChipName;
    CHECK(cuptiProfilerHostInitialize(&host));
    std::vector<const char*> metrics;
    for (const char* metric : {"dram__bytes_read.sum", "dram__bytes_write.sum",
            "sm__inst_executed_pipe_tensor.sum", "smsp__inst_executed_pipe_fma.sum",
            "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
            "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
            "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum"}) {
        PARAM(CUpti_Profiler_Host_ConfigAddMetrics_Params, add);
        add.pHostObject = host.pHostObject;
        add.ppMetricNames = &metric;
        add.numMetrics = 1;
        if (cuptiProfilerHostConfigAddMetrics(&add) == CUPTI_SUCCESS) metrics.push_back(metric);
        else std::fprintf(stderr, "Unavailable metric: %s\n", metric);
    }
    if (metrics.empty()) return 3;
    PARAM(CUpti_Profiler_Host_GetConfigImageSize_Params, size);
    size.pHostObject = host.pHostObject;
    CHECK(cuptiProfilerHostGetConfigImageSize(&size));
    std::vector<uint8_t> config(size.configImageSize);
    PARAM(CUpti_Profiler_Host_GetConfigImage_Params, image);
    image.pHostObject = host.pHostObject;
    image.configImageSize = config.size();
    image.pConfigImage = config.data();
    CHECK(cuptiProfilerHostGetConfigImage(&image));
    PARAM(CUpti_RangeProfiler_GetCounterDataSize_Params, bytes);
    bytes.pRangeProfilerObject = range;
    bytes.pMetricNames = metrics.data();
    bytes.numMetrics = metrics.size();
    bytes.maxNumOfRanges = bytes.maxNumRangeTreeNodes = 1;
    CHECK(cuptiRangeProfilerGetCounterDataSize(&bytes));
    std::vector<uint8_t> data(bytes.counterDataSize);
    PARAM(CUpti_RangeProfiler_CounterDataImage_Initialize_Params, buffer);
    buffer.pRangeProfilerObject = range;
    buffer.counterDataSize = data.size();
    buffer.pCounterData = data.data();
    CHECK(cuptiRangeProfilerCounterDataImageInitialize(&buffer));
    PARAM(CUpti_RangeProfiler_SetConfig_Params, set);
    set.pRangeProfilerObject = range;
    set.pConfig = config.data();
    set.configSize = config.size();
    set.pCounterDataImage = data.data();
    set.counterDataImageSize = data.size();
    set.range = CUPTI_AutoRange;
    set.replayMode = CUPTI_KernelReplay;
    set.maxRangesPerPass = set.numNestingLevels = set.minNestingLevel = set.targetNestingLevel = 1;
    CHECK(cuptiRangeProfilerSetConfig(&set));
    PARAM(CUpti_RangeProfiler_Start_Params, start);
    start.pRangeProfilerObject = range;
    CHECK(cuptiRangeProfilerStart(&start));
    if (launch() != 0) return 4;
    PARAM(CUpti_RangeProfiler_Stop_Params, stop);
    stop.pRangeProfilerObject = range;
    CHECK(cuptiRangeProfilerStop(&stop));
    PARAM(CUpti_RangeProfiler_DecodeData_Params, decode);
    decode.pRangeProfilerObject = range;
    CHECK(cuptiRangeProfilerDecodeData(&decode));
    PARAM(CUpti_RangeProfiler_GetCounterDataInfo_Params, info);
    info.pCounterDataImage = data.data();
    info.counterDataImageSize = data.size();
    CHECK(cuptiRangeProfilerGetCounterDataInfo(&info));
    if (info.numTotalRanges != 1 || decode.numOfRangeDropped) return 5;
    std::vector<double> values(metrics.size());
    PARAM(CUpti_Profiler_Host_EvaluateToGpuValues_Params, eval);
    eval.pHostObject = host.pHostObject;
    eval.pCounterDataImage = data.data();
    eval.counterDataImageSize = data.size();
    eval.ppMetricNames = metrics.data();
    eval.numMetrics = metrics.size();
    eval.pMetricValues = values.data();
    CHECK(cuptiProfilerHostEvaluateToGpuValues(&eval));
    for (size_t i = 0; i < values.size(); ++i) std::printf("%s,%.0f\n", metrics[i], values[i]);
    PARAM(CUpti_RangeProfiler_Disable_Params, disable);
    disable.pRangeProfilerObject = range;
    CHECK(cuptiRangeProfilerDisable(&disable));
    PARAM(CUpti_Profiler_Host_Deinitialize_Params, finish);
    finish.pHostObject = host.pHostObject;
    CHECK(cuptiProfilerHostDeinitialize(&finish));
    return 0;
}
