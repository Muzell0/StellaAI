# Voices

Voice clips for Stella's Chatterbox voice live here. WAVs are gitignored, so clips (yours, a
friend's, or designed ones) stay on your machine.

- `seeds/` is made by `python scripts/voice_audition.py` (Kokoro voices used as clone seeds).
- Drop your own ~10 to 15 second clip here (clean, one speaker, no music), audition it with
  `python scripts/voice_audition.py --clip voices/yourclip.wav`, then set
  `tts.chatterbox.voice_clip` in config.local.yaml.

Her own voice: `python scripts/make_voice.py` records a clip (`record`), tidies a downloaded one
(`prep`), checks one (`check`), or blends Kokoro voices into `voices/stella.pt` (`blend`). Point
`tts.custom_voice` in config.local.yaml at the result. See "Her own voice" in docs/VOICES.md.

Only use voices you have the right to use: your own, a friend who said yes, or one you designed.
See docs/VOICES.md.
