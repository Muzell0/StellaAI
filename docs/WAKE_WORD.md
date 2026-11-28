# Training the "Hey Stella" wake word

Until this is done, Stella uses the **name check**: she listens to everything with Whisper and
answers when what you say starts (or ends) with "Stella". That works, but a trained wake word is
better: a tiny model that only reacts to "Hey Stella", ignores all other speech, and uses almost
no CPU.

You don't record anything. Training generates thousands of synthetic voices saying "Hey Stella"
in different accents and tones, mixes them with background noise, and trains a ~200 KB model.

## 1. Open the notebook

This uses a community Colab notebook made in 2026, because the official openWakeWord notebook
broke over the years: https://github.com/alfiedennen/openwakeword-colab-2026

Click the **Open in Colab** badge on that page. Sign in with any Google account. It runs on
Google's computers, not yours.

## 2. Pick a GPU

**Runtime > Change runtime type > T4 GPU** (free), then **Save**.

- Free T4: about **2.5 hours**. Keep the tab open and visible; Colab can disconnect a free
  session if the tab sits in the background too long.
- Colab Pro (L4 + High RAM): about 75 to 90 minutes, if you have it.

## 3. Edit two lines (Cell 10)

```python
TARGET_PHRASE = ['hey stella', 'hey stela']
MODEL_NAME    = 'hey_stella'
```

The second spelling nudges the synthetic voices into slightly different pronunciations, which
makes the model more robust. The model name must be `hey_stella` so the file comes out as
`hey_stella.onnx`.

## 4. Run it

**Runtime > Run all**, then let it cook. The last cell downloads `hey_stella.onnx` through
your browser.

## 5. Drop it in

Move the file into the project's `models` folder:

```
C:\Users\angelo\StellaAI\models\hey_stella.onnx
```

Restart Stella (`python main.py`). The boot screen should say
`Hands-free: say "Hey Stella" (wake word model: hey_stella)`.

## 6. Commit it

It's small and git is set up to allow it, so every machine gets it on `git pull`:

```powershell
git add models/hey_stella.onnx
git commit -m "Add trained Hey Stella wake word"
git push
```

## Tuning

In `config.yaml` under `wake:`:

- **She misses you:** lower `threshold` from `0.5` to `0.4`.
- **She wakes up randomly:** raise `threshold` to `0.6` or `0.7`.
- **Still bad either way:** retrain with more samples. The notebook README covers that
  (`n_samples` in Cell 20).

Each wake shows its score on screen, like `(wake word 0.83)`, so you can see how sure it was.
Attempts that came close but didn't wake her show up too, like `(almost woke: 0.38)`. If you
keep seeing almost-wakes when you really said "Hey Stella", set `threshold` a bit below those
numbers.

## Try the system before training

Want to test hands-free with a wake word right now? openWakeWord has a built-in "Hey Jarvis"
model. In `config.yaml` set `model: hey_jarvis` and run `python main.py --wake oww`, then say
"Hey Jarvis". Set it back to `models/hey_stella.onnx` afterward.
