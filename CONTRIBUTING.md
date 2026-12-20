# Contributing to TDLS

## Reporting bugs

Open an issue on the [issue tracker](https://github.com/trsxvz/TDLS/issues).
Please include the TDLS version or commit identifier, the compiler and
its version, and a minimal reproducer when possible.

## Proposing changes

Contributions are welcome through pull requests. Before submitting,
format the code with the repository `.clang-format` (the CI runs
clang-format 22) and make sure the test suite passes:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target check
```

A change that users can notice gets an entry in the `Unreleased`
section of [CHANGELOG.md](CHANGELOG.md), under `Added`, `Changed`,
`Deprecated`, `Removed` or `Fixed`.

If you used an AI assistant to prepare a contribution, the scientific
reasoning and the responsibility for the correctness of what you
submit remain yours.

By contributing, you agree that your contributions are licensed under
the BSD 3-Clause License of the project (see the LICENSE file).

## Getting help

See [SUPPORT.md](SUPPORT.md).
