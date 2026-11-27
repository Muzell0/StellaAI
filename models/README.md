# models/

Big model files live here and are ignored by git, with one exception: wake word models named
`hey_*.onnx` (they're tiny), so you can commit `hey_stella.onnx` and every machine gets it.

- `hey_stella.onnx`: Stella's wake word. Train it with [docs/WAKE_WORD.md](../docs/WAKE_WORD.md).
  As soon as this file exists, Stella switches from the name check to the wake word automatically.
