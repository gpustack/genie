# Genie

One executable, `genie`, carries the command line and the HTTP service. The
Metal kernel library is embedded in the binary, so an installed `genie` needs
no repository tree and no Python runtime.

## Documentation

- [Documentation Index](docs/README.md)
- [Serving and Generation](docs/serve.md)
- [Model Conversion](docs/convert.md)
- [Benchmarking](docs/bench.md)

## Build and Package

```sh
make build
make package
```

Run `make help` for the full list of development commands.

## License

MIT. See `LICENSE`.
