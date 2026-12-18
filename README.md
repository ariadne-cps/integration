# Ariadne Integration

[![Format Status](https://github.com/ariadne-cps/integration/actions/workflows/format.yml/badge.svg)](https://github.com/ariadne-cps/integration/actions/workflows/format.yml)
[![macOS Status](https://github.com/ariadne-cps/integration/actions/workflows/macos.yml/badge.svg)](https://github.com/ariadne-cps/integration/actions/workflows/macos.yml)
[![Ubuntu Status](https://github.com/ariadne-cps/integration/actions/workflows/ubuntu.yml/badge.svg)](https://github.com/ariadne-cps/integration/actions/workflows/ubuntu.yml)
[![Windows Status](https://github.com/ariadne-cps/integration/actions/workflows/win.yml/badge.svg)](https://github.com/ariadne-cps/integration/actions/workflows/win.yml)
[![Sanitizers Status](https://github.com/ariadne-cps/integration/actions/workflows/sanitizers.yml/badge.svg)](https://github.com/ariadne-cps/integration/actions/workflows/sanitizers.yml)
[![Coverage Status](https://github.com/ariadne-cps/integration/actions/workflows/coverage.yml/badge.svg)](https://github.com/ariadne-cps/integration/actions/workflows/coverage.yml)
[![codecov](https://codecov.io/gh/ariadne-cps/integration/branch/main/graph/badge.svg)](https://codecov.io/gh/ariadne-cps/integration)

Ariadne Integration is the standalone C++20 integration layer of [Ariadne](https://github.com/ariadne-cps/ariadne). It provides validated and approximate ODE integrators, flow bounders and differential inclusion integrators on top of Ariadne Function.

Validated solvers share the `IntegratorInterface::step` API, with structured reach and endpoint results and optional affine preconditioning.

## Build

```bash
git clone --recurse-submodules https://github.com/ariadne-cps/integration.git
cd integration
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel --target everything
ctest --test-dir build --output-on-failure
```

Include `ariadne-integration.hpp` in C++ or import `pyariadne_integration` when Python bindings are built.

## Dependencies

- [Ariadne Function](https://github.com/ariadne-cps/function)
- [Ariadne Threading](https://github.com/ariadne-cps/threading)
- [Ariadne Build](https://github.com/ariadne-cps/build)
- [Ariadne Benchmarking](https://github.com/ariadne-cps/benchmarking)
- [Ariadne Testing](https://github.com/ariadne-cps/testing)

Dependencies are managed through Git submodules.

## Documentation

- [Design documentation](doc/)
- [Common integration interface and affine continuation](doc/integrator_interface_design.md)
- [Exponential series integration and numerical configurations](doc/exponential_series_integrator_design.md)
- [C++ and Python tutorials](tutorial/)

Public headers are in `include/`, implementations in `src/`, tests in `tests/`, and benchmarks in `benchmarks/`. Python bindings and tests are in `python/`.

## Contribution guidelines

If you would like to contribute to Ariadne Integration, please contact the developer:

- Luca Geretti <luca.geretti@univr.it>
