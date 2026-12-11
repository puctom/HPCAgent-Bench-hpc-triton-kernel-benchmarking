ncu=
while IFS= read -r candidate; do
    if "$candidate" --version > "$out/ncu-version.txt" 2>&1; then ncu=$candidate; break; fi
done < <(find /opt/nvidia /usr/local -type f -name ncu -executable -print 2>/dev/null)
metrics=gpu__time_duration.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum
metrics="$metrics,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum"
metrics="$metrics,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,sm__inst_executed_pipe_tensor.sum"
metrics="$metrics,launch__registers_per_thread,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"
if [[ -n "$ncu" && "$experiment" == grouped ]] &&
    "$ncu" --query-metrics --query-metrics-mode suffix \
        --metrics lts__t_sectors_lookup_hit,lts__t_sectors_lookup_miss > "$out/ncu-l2-metrics.txt" 2>&1 &&
    rg -q 'lts__t_sectors_lookup_hit\.sum' "$out/ncu-l2-metrics.txt" &&
    rg -q 'lts__t_sectors_lookup_miss\.sum' "$out/ncu-l2-metrics.txt"; then
    metrics="$metrics,lts__t_sectors_lookup_hit.sum,lts__t_sectors_lookup_miss.sum"
fi
for name in "${eligible[@]}"; do
    echo "Profiling $name at L"
    cp "$out/sources/$name.py" "$sibling"
    if [[ -n "$ncu" ]]; then
        "$ncu" --replay-mode application --app-replay-match all --profile-from-start off --cache-control none --clock-control none \
            --csv --page raw --metrics "$metrics" python "$out/profile.py" "$out" "$name" counters > "$out/$name-counters.csv" 2>&1 ||
            printf '%s,Nsight Compute\n' "$name" >> "$out/failures.csv"
    fi
    trace="$out/$name-trace"
    if nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop \
        --output="$trace" python "$out/profile.py" "$out" "$name" trace > "$trace.log" 2>&1; then
        nsys export --type=sqlite --output="$trace.sqlite" "$trace.nsys-rep" >> "$trace.log" 2>&1
    else
        printf '%s,Nsight Systems\n' "$name" >> "$out/failures.csv"
    fi
done

python "$out/summarize.py" "$out"
