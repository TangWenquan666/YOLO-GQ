# Verification checks

Run the CPU unit suite:

```
python -m unittest discover -s tests -v
```

Run the disposable-data integration check:

```
python tests/smoke.py
```

The integration check creates small temporary images and labels, trains for one epoch, reloads the saved checkpoint, validates with the Ultralytics validator and predicts an image. Its metrics are smoke-test output, not model benchmarks.
