# Voices

Voice clips for Stella's Chatterbox voice live here. WAVs are gitignored, so clips (yours, a
friend's, or designed ones) stay on your machine.

- `seeds/` is made by `python scripts/voice_audition.py` (Kokoro voices used as clone seeds).
- Drop your own ~10 to 15 second clip here (clean, one speaker, no music), audition it with
  `python scripts/voice_audition.py --clip voices/yourclip.wav`, then set
  `tts.chatterbox.voice_clip` in config.local.yaml.

Only use voices you have the right to use: your own, a friend who said yes, or one you designed.
See docs/VOICES.md.
