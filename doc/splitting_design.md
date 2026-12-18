# Numerical splitting in Integration

## 2026-12-17 — Numerical benchmark migration

Source: [Evolution splitting c644381](https://github.com/ariadne-cps/evolution/commit/c64438110d6d128da36b4d8ae5a3dfa9fe83137b).
The old branch and its [design journal](https://github.com/ariadne-cps/evolution/blob/c64438110d6d128da36b4d8ae5a3dfa9fe83137b/doc/splitting_design.md) remain historical references. Do not merge the Enclosure changes.

Numerical partitioning belongs in Integration; hybrid guards, resets, genealogy and semantic branching remain in Evolution. This increment is a benchmark harness, not a production partitioned request/result API.

Both benchmarks carry the native ValidatedIntegrationStep intact. Autonomous groups own separate charts; shared groups use one chart and many subdomains. CVDP23 uses mu=1, b'=0 with b in [1,3], ARCH radius partition, order 5/5, QR, 1e-7 step error, interval policy and history-based 0.02 cap. The existing benchmark_CVDP uses a different fixed-parameter instance and is unchanged. SPRE22 transfers only approaching-mode native QR/symbolic continuation (32 generators, 8e-5, default orders, directional continuation disabled), x/y partitioning and strict x<-100 guard. Its default horizon is 10, observation window 1. No hybrid automaton, prescribed-step composition diagnostic, plotting or recombination is imported. No successful full approaching run is assumed.

Initial charts use the integrator's FunctionPatch factory. CVDP autonomous child identities are created directly; SPRE uses restriction of the parent identity. The exact dyadic clock is retained, the dispatched cap rounded downward, and returned reach/endpoint parameter domains checked. A failure in any group rejects the common observation window. SPRE retains the legacy apply guard gate independently of the diagnostic bounding method.

Function supports range(domain, BoundingMethod::Native), Bernstein and Combined on polymorphic patches. Legacy apply is distinct from Native, whose subbox bound uses validated pullback. No diagnostic bounding result is fed back to the integrator. Each selected method observes the same native reach slabs and endpoint. Combined uses Function's intersection implementation.

## Reproduction

From the Integration build directory:

    cmake --build . --target benchmark_cvdp23 benchmark_spre22 -j 16

    ./benchmarks/benchmark_cvdp23 --mode both --duration 0.5 --range-evaluation all --concurrency 16 --samples 1 --warmups 0 --csv cvdp-t05-bounds.csv

    ./benchmarks/benchmark_spre22 --mode both --duration 10 --fixed-step 1 --partition-depth 2 --range-evaluation all --concurrency 16 --samples 1 --warmups 0 --csv spre-t10-bounds.csv

First run short smoke tests (duration 0.02 for CVDP and 1 for SPRE, partition-depth 1). Default range-evaluation is apply. The all setting runs apply, Native, and Bernstein/Combined at binary depths 0, 2, 4. A single Bernstein/Combined depth is selected with --bernstein-depth N. In SPRE apply is always evaluated as a separate row for the guard gate. Other options include --mode, --parallel-patches, --step-maximum-error, --qr-tolerance, --spatial-order, --temporal-order, --symbolic-remainder and --require-safe. Order zero selects the integrator default (SPRE). No --plot flag.

CSV has one row per sample, representation and bounding strategy. Widths are componentwise maxima of local box widths, not widths of the hull of all local images. Final widths/errors refer to the last fully accepted observation window; maxima/work can include a failed window. Native metrics and campaign_total_ms are repeated on all strategy rows; do not sum them over rows. Range work sums per-group elapsed strategy times (overlapping for autonomous groups), not CPU time. In shared mode it includes elapsed parallel batch evaluation/reduction. Campaign total includes all selected methods; a separate apply-only run is needed for exclusive wall-clock baseline.

Historical CVDP23 T=0.5: 467.435 s autonomous and 264.681 s shared; x2 final max local widths 0.110893 and 0.127289 respectively. Shared symbolic32 and order6 did not close the gap. These are historical measurements, not qualification of the new Function revision or migration.

Baseline revision: 10d8cd8596c84b2949da6b29b7425d405519adfd; Function d163749; Threading dbaf62b. All five functional Integration/splitting workflows passed on the baseline, before this migration. Functional workflows are enabled for splitting.

Validation of the migrated benchmarks: static source review only. No local build or benchmark executed. Verify numerical reproduction and exact coordinate mapping before choosing production partition and adaptive bounding policies. No production solver modifications in this increment.

## 2026-12-17 — Tree dependency and partition representation decision

Use Ariadne Tree's existing generic `DerivationTree<Object, Metadata>` (Tree main 3cc3bc0) for the numerical partition, with a binary invariant imposed by Integration. Node objects describe exact parameter boxes; metadata can record the selected split axis. Only the leaves form the current partition. The generic Boolean `BinaryTreeNode` has different membership and automatic reduction semantics and is not used. No new tree container, trajectory genealogy, autonomous model materialization or multiple-model abstraction is required.

Replace the direct Threading dependency with Tree, which already depends on the same Threading revision dbaf62b and the same Foundation revision 6fab105 as the Function chain. Logging remains transitive through Tree/Threading. The CMake dependency checks explicitly enforce compatible Build, Foundation and Logging revisions. This increment changes dependency wiring only; it does not yet introduce the production partition API or change step certification. Cross-platform build and CI remain to be verified.

### Python binding dependency closure

The installed Integration extension failed to import on Ubuntu with an undefined `tree_module(pybind11::module&)` symbol. Build generates the extension entry point from all registered Python modules, but the Integration binding interface still linked only Function after the C++ Tree dependency was introduced. Link `pyariadne-tree` through `pyariadne-integration` and explicitly require its target during configuration. This propagates Tree's registration and binding objects through the existing interface mechanism, without separately registering modules or duplicating Foundation. Add a Python regression exercising Tree creation, metadata, children and pruning through the combined Integration extension. Verify both build-tree and installed-extension imports in existing CI. No C++ algorithm changes.

## 2026-12-18 — Adaptive partition contract and isolated implementation

All five functional workflows passed at Integration 88d0405 after the Tree Python linking fix. The partition is a numerical certification aid, never a set of independently evolved models. Start with the root box only. The sole refinement limit is `maximum_partition_depth` (root depth zero; zero disables refinement). No total-leaf budget, predefined partition, quadtree, geometric threshold or local model materialization. A failed leaf at the maximum depth rejects the entire candidate. The original Enclosure zeroth-order split criterion chooses the largest radius-weighted sum of Jacobian column magnitudes on the failed box; ties select the first positive maximum. No positive score or no strict bisection means the leaf cannot be refined by this criterion.

`ParameterPartition` wraps `DerivationTree<ExactBoxType, PartitionMetadata>` with a binary invariant. Root and leaf queries expose only exact boxes. The shared immutable partition is copied by handle; a trial copies only the tree geometry and metadata into private storage. Node IDs are never exposed or transferred between owners. The certification callback must evaluate all required local conditions on the same immutable numerical candidate; a false return is a failure to prove, not a proof of invalidity. The shared state map is used only for the axis heuristic. No local function patch is constructed. The original derivative interface is obtained once if refinement is required.

On every trial first certify inherited leaves. If all succeed, independently certify the parent of each original pair of sibling leaves and prune only successful parents. Newly formed pairs are not reconsidered until another step. A failed coarsening does not reject the candidate. Otherwise refine only failed leaves; never recertify successful leaves of the same candidate and never attempt coarsening in that trial. Depth exhaustion, inability to bisect, or a propagated error leaves the input partition unchanged. A rejected candidate must not replace the previously accepted partition. A new duration or new candidate needs fresh certificates. This isolated layer is sequential; independent certificate evaluation can later be parallelized without concurrent tree mutation.

The caller establishes chart provenance and chooses the state map relevant to the candidate. The isolated API does not yet change the integrator, request/result or controller; it cannot reduce a time step itself. The next increment must identify exactly which existing numerical certificates can benefit from subdivision, pass the certified candidate's immutable map and domain predicate, and publish the partition only with the accepted step/history. Handle chart changes explicitly, rather than silently reusing boxes in a different coordinate system. No default positive depth is selected yet.

Tests exercise root-only success, axis selection and deterministic ties, uneven reactive refinement, partial and one-level coarsening, changed splitting direction after regrowth, depth-zero rejection, failed trial rollback, predicate exceptions, incompatible charts and singleton coordinates. Static source verification only; the new tests and actual numerical integration are not yet executed.

## 2026-12-18 — Common structured-step partition and range contract

All five functional workflows passed on d0c6a1b. Extend the existing common result and continuation request rather than introduce a parallel result family. A reach range query inserts the slab's complete time interval at the reported time index, preserves all non-time coordinates, and bounds the original map on the resulting subbox with the selected Function range method (initially Bernstein depth zero). The endpoint query uses the independent endpoint model. Both reject invalid subboxes; neither constructs a local map or changes the global native bound. The numerical time axis is never a partition axis.

The common result can record a partition only after an explicitly supplied domain-sensitive certificate succeeds for the same fixed candidate. Its inherited partition is copied into every previous-step request constructor, including externally conditioned continuations. A fresh request carries no partition. All reach parameter domains must exactly match the endpoint chart for this initial partition certification contract; no implicit handling of added coordinates. Reconditioning that retires a chart and local numerical restarts must clear the inherited metadata. A failed supplemental certificate leaves the result and inherited partition unchanged. No extra automatic acceptance condition or public controller predicate is configured here.

Important integration boundary: the existing CoordinatedAccuracyController charges uniform certified native local radii, Horner errors and fresh physical error bounds. A subdivision of the original carried parameter chart cannot in general reduce those already assigned remainders. The native local solver may operate on a different physical or affine chart. Do not retry the same uniform-radius check on each partition, nor treat a narrower enclosure of a previously certified flow as a new ODE proof. A useful next numerical certificate must bound a domain-sensitive defect, inclusion or error contribution before it becomes a uniform remainder, on the shared carried chart. Only then should depth exhaustion trigger a temporal retry in the controller. No new positive default depth, native acceptance condition, or artificial width target is introduced by this increment.

Regression: a shared polynomial tube x(t,p)=p-p^2+t (p in [0,1], t in [0,1/8], time in coordinate zero) and its independent endpoint. The root Bernstein control hull cannot prove the supplemental bound [-1/8,7/16], whereas both halves can. Test depth-zero failure, successful reactive bisection, inheritance, failure rollback, certified coarsening, original map identity, range-domain errors and rejection of box-only results. This is a mathematical range-certificate regression, not evidence that native step acceptance has become partition-aware. New tests require CI verification.
