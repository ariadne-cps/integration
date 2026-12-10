#!/usr/bin/env bash
# Compare the pinned common-path revisions locally, using native C++ timings.
# Usage: bash benchmarks/compare_common_paths.sh [new-output-directory] [case ...]
set -euo pipefail
export LC_ALL=C

baseline=7d3ad6ee5755bb19fe4270c75ed13af8492055b5
candidate=0b142c58565468faff1b3ba890e664d66ca33e4a
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
rounds=${ROUNDS:-5}
seconds=${BENCHMARK_TIMEOUT:-300}
jobs=${JOBS:-$(getconf _NPROCESSORS_ONLN)}
compiler=${CXX:-c++}
profile=${PROFILE:-1}
die() { echo "$*" >&2; exit 1; }
[[ $rounds =~ ^[1-9][0-9]*$ && $rounds -ge 3 ]] || die "ROUNDS must be an integer >= 3"
[[ $seconds =~ ^[1-9][0-9]*$ ]] || die "BENCHMARK_TIMEOUT must be positive"
[[ $jobs =~ ^[1-9][0-9]*$ ]] || die "JOBS must be positive"
[[ $profile == 0 || $profile == 1 ]] || die "PROFILE must be 0 or 1"
if command -v timeout >/dev/null 2>&1; then
    limiter=timeout
elif command -v gtimeout >/dev/null 2>&1; then
    limiter=gtimeout
else
    die "Install GNU coreutils for timeout (macOS: brew install coreutils)"
fi
compiler=$(command -v "$compiler") || die "C++ compiler not found"
if [[ $# -gt 0 ]]; then
    out=$1
    shift
    mkdir "$out" || die "Output directory must be new (parent must exist)"
else
    out=$(mktemp -d "$root/build-common-path.XXXXXXXX")
fi
out=$(cd "$out" && pwd -P)
all_cases=(lalo-none lalo-translate lalo-qr lalo-reconditioning cvdp-series robe25-3-series)
if [[ $# -gt 0 ]]; then cases=("$@"); else cases=("${all_cases[@]}"); fi
seen_cases=" "
for name in "${cases[@]}"; do
    [[ $seen_cases != *" $name "* ]] || die "Duplicate case: $name"
    seen_cases="$seen_cases$name "
    case "$name" in
        lalo-none|lalo-translate|lalo-qr|lalo-reconditioning|cvdp-series|robe25-3-series) ;;
        *) die "Unknown case: $name" ;;
    esac
done
# Separate clones avoid changing the current checkout or sharing submodule worktrees.
origin=$(git -C "$root" remote get-url origin)
{
    date -u
    uname -a
    if [[ $(uname -s) == Darwin ]]; then
        sysctl machdep.cpu.brand_string hw.ncpu hw.memsize || true
    elif command -v lscpu >/dev/null 2>&1; then
        lscpu
    fi
    "$compiler" --version
    cmake --version
    printf 'rounds=%s timeout=%s jobs=%s profile=%s\n' "$rounds" "$seconds" "$jobs" "$profile"
    printf 'case=%s\n' "${cases[@]}"
} > "$out/environment.txt"

for rev in baseline candidate; do
    if [[ $rev == baseline ]]; then sha=$baseline; else sha=$candidate; fi
    git -C "$root" cat-file -e "$sha^{commit}" || die "Missing $sha: fetch the branch first"
    src="$out/source-$rev"
    build="$out/build-$rev"
    git clone --quiet --no-checkout --no-hardlinks "$root" "$src"
    git -C "$src" remote set-url origin "$origin"
    git -C "$src" checkout --quiet --detach "$sha"
    {
        git -C "$src" rev-parse HEAD
        git -C "$src" ls-tree HEAD ss/
    } >> "$out/environment.txt"
    echo "Building $rev ($sha)"
    if ! { cmake -S "$src" -B "$build" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$compiler" \
        -DWARNINGS_AS_ERRORS=ON -DBUILD_PYTHON_BINDINGS=OFF &&
        cmake --build "$build" --parallel "$jobs" --target \
            benchmark_LALO20 benchmark_CVDP benchmark_robe25; } > "$out/build-$rev.log" 2>&1; then
        die "Build failed: $out/build-$rev.log"
    fi
    git -C "$src" submodule status --recursive >> "$out/environment.txt"
    cp "$build/CMakeCache.txt" "$out/CMakeCache-$rev.txt"
done

lalo=(--integrator taylor-picard --equation-chart timed-parametric
    --instance 1 --max-step 1/8 --policy symbolic --generator-budget 32
    --carried-sweeper graded-threshold-1e-9 --sweeper-implementation legacy
    --coordinated-local-limit 1e-7 --coordinated-reach-total 2e-7
    --coordinated-endpoint-total 2e-7 --coordinated-sweep-divisor 32
    --coordinated-local-retries 2 --coordinated-step-retries 2
    --coordinated-prediction on --coordinated-local-recovery off
    --step-strategy history --growth-interval 4)

configure_case() {
    horizon=1/8
    target=0.125
    case "$1" in
        lalo-none|lalo-translate|lalo-qr)
            binary=benchmark_LALO20
            options=("${lalo[@]}" --affine-geometry "${1#lalo-}"
                --affine-prediction off --affine-scalar-prediction off) ;;
        lalo-reconditioning)
            binary=benchmark_LALO20
            horizon=3/8
            target=0.375
            options=("${lalo[@]}" --affine-geometry translate --affine-prediction on
                --affine-scalar-prediction off --maximum-spacial-error 2e-6
                --reconditioning-parameter-cap 64) ;;
        cvdp-series)
            binary=benchmark_CVDP
            options=(--integrator graded-series --policy symbolic --generator-budget 128
                --step-strategy history --growth-interval 4) ;;
        robe25-3-series)
            binary=benchmark_robe25
            options=(--instance 3 --integrator graded-series --policy symbolic
                --generator-budget 32 --step-strategy history --growth-interval 4) ;;
    esac
}

# AWK only extracts text from the native C++ reports; no numerical workload or
# timing is implemented here. Require exactly one quality row and timing table.
parse_report() {
    awk -v target="$target" -v q="$2" -v t="$3" '
    function numeric(s) {
        return s ~ /^[+-]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$/
    }
    {
        line=$0
        gsub(sprintf("%c",27) "\\[[0-?]*[ -/]*[@-~]", "", line)
        sub(/^[[:space:]]+/, "", line); sub(/[[:space:]]+$/, "", line)
        if (line ~ /^=+$/) { mode=""; next }
        if (line ~ /^-+$/) next
        n=split(line,a,/  +/)
        status=0; reached=0; steps=0; patches=0; med=0; count=0; stage=0; verified=0
        for(i=1;i<=n;i++) {
            if(a[i]=="Status") status=i
            if(a[i]=="Reached T") reached=i
            if(a[i]=="Steps") steps=i
            if(a[i]=="Patches") patches=i
            if(tolower(a[i])=="median (us)") med=i
            if(a[i]=="N") count=i
            if(a[i]=="Stage") stage=i
            if(a[i]=="Verified") verified=i
        }
        if(status && reached && ((steps && patches) || med)) {
            mode=med ? "timing" : "quality"
            if(mode=="timing") th++; else { qh++; print line > q }
            width=n; si=status; ri=reached; mi=med; ci=count; gi=stage; vi=verified
            next
        }
        if(mode=="") next
        if(n!=width) { mode=""; next }
        if(a[si]!="ok" || !numeric(a[ri]) || a[ri]+0!=target) { bad=1; next }
        if(mode=="quality") {
            if(vi && a[vi]!="-" && a[vi]!="yes") bad=1
            qr++; print line > q
        } else {
            key=gi ? a[gi] : "combined"
            if(!ci || a[ci]!="1" || !numeric(a[mi]) || a[mi]+0<=0 || seen[key]++) bad=1
            printf "%s\t%.12f\n",key,a[mi]/1000000 > t
        }
    }
    END { if(bad || qh!=1 || qr!=1 || th!=1 || seen["combined"]!=1) exit 1 }
    ' "$1"
}

run_case() {
    local rev=$1 phase=$2 number=$3
    local stem="$out/$name-$rev-$phase-$number"
    local p=0 progress=0 code=0
    if [[ $phase == profile ]]; then p=1; progress=2; fi
    local command=("$out/build-$rev/benchmarks/$binary" "${options[@]}"
        --horizon "$horizon" --max-steps 10000 --trajectory-samples 1 --warmups 0
        --summary median,count --profile "$p" --progress "$progress")
    printf '%q ' "${command[@]}" > "$stem.command"
    printf '\n' >> "$stem.command"
    # Shell wall time is diagnostic only; the summary uses native C++ durations.
    { time "$limiter" -k 5 "$seconds" "${command[@]}" > "$stem.log" 2>&1; } 2> "$stem.wall" || code=$?
    if [[ $code != 0 ]] || ! parse_report "$stem.log" "$stem.quality" "$stem.times"; then
        echo "$name $rev $phase $number: failed (exit $code); see $stem.log" >&2
        failed=1
        return
    fi
    if [[ ! -f "$out/$name.reference-quality" ]]; then
        cp "$stem.quality" "$out/$name.reference-quality"
    elif ! cmp -s "$stem.quality" "$out/$name.reference-quality"; then
        echo "$name $rev $phase $number: numerical outcome differs" >&2
        failed=1
    fi
    if [[ $phase == measure ]]; then
        sort "$stem.times" > "$stem.sorted"
        cut -f1 "$stem.sorted" > "$stem.stages"
        if [[ ! -f "$out/$name.reference-stages" ]]; then
            cp "$stem.stages" "$out/$name.reference-stages"
        elif ! cmp -s "$stem.stages" "$out/$name.reference-stages"; then
            failed=1
        fi
        awk -v rev="$rev" 'BEGIN{FS=OFS="\t"}{print $1,rev,$2}' \
            "$stem.sorted" >> "$out/$name.measurements.tsv"
    fi
    echo "$name $rev $phase $number: complete"
}

# POSIX awk summary: no GNU awk extensions, no Python.
summarize() {
    sort -k1,1 -k2,2 -k3,3n "$out/$name.measurements.tsv" |
    awk -F '\t' -v name="$name" -v rounds="$rounds" '
    function flush(  bm,cm) {
        if(stage=="") return
        if(nb!=rounds || nc!=rounds) { bad=1; return }
        bm=(b[int((nb+1)/2)]+b[int((nb+2)/2)])/2
        cm=(c[int((nc+1)/2)]+c[int((nc+2)/2)])/2
        printf "%s,%s,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.6f,matched\n",
            name,stage,bm,b[1],b[nb],cm,c[1],c[nc],cm/bm
    }
    {
        if($1!=stage) { flush(); stage=$1; nb=nc=0 }
        if($2=="baseline") b[++nb]=$3
        else if($2=="candidate") c[++nc]=$3
        else bad=1
    }
    END { flush(); if(bad || stage=="") exit 1 }
    '
}

summary="$out/summary.csv"
echo 'case,stage,baseline_median_s,baseline_min_s,baseline_max_s,candidate_median_s,candidate_min_s,candidate_max_s,candidate_over_baseline,outcome' > "$summary"
overall=0
for name in "${cases[@]}"; do
    configure_case "$name"
    failed=0
    : > "$out/$name.measurements.tsv"
    run_case baseline warmup 0
    run_case candidate warmup 0
    for ((i=1; i<=rounds; ++i)); do
        if ((i % 2)); then
            run_case baseline measure "$i"
            run_case candidate measure "$i"
        else
            run_case candidate measure "$i"
            run_case baseline measure "$i"
        fi
    done
    if [[ $profile == 1 && $name == lalo-* ]]; then
        run_case baseline profile 1
        run_case candidate profile 1
    fi
    if [[ $failed == 0 ]] && summarize > "$out/$name.summary.csv"; then
        cat "$out/$name.summary.csv" >> "$summary"
    else
        printf '%s,,,,,,,,,unmatched or incomplete\n' "$name" >> "$summary"
        overall=1
    fi
done
cat "$summary"
echo "Local evidence: $out"
exit "$overall"
