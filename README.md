# ds-radar

Compare two snapshots of a dataset - last week's training data and today's
scoring batch, yesterday's warehouse extract and today's - and see what moved:
per-column distribution drift, schema changes, and spikes in missing values or
cardinality.

> Status: early development, nothing is released yet. See [ROADMAP.md](ROADMAP.md).

## Install (development)

```bash
git clone https://github.com/amina-sb/ds-radar
cd ds-radar
pip install -e ".[dev]"
pytest
```

## License

MIT
