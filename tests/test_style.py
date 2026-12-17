"""How she talks: assistant-speak scrubbing, repetition notes, greetings, spoken numbers, voice tags."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.style import StyleTracker, is_assistant_ism, pick_greeting, scrub  # noqa: E402
from stella.text import num_words, speakable, voice_tags  # noqa: E402


def test_scrub_cuts_assistant_speak():
    huw = ("I'm glad you noticed. The new UI is designed to make interactions smoother. While I don't have "
           "personal opinions, I'm optimized to adapt to different interfaces. If there's anything specific "
           "you'd like to change, feel free to share. I'm here to help.")
    out = scrub(huw)
    assert out == "I'm glad you noticed. The new UI is designed to make interactions smoother."
    assert scrub("Done. Ten minutes.") == "Done. Ten minutes."
    assert scrub("I'm here to help.") == "I'm here to help."          # never scrub her down to nothing
    assert is_assistant_ism("Let me know if you need anything else.") and not is_assistant_ism("Let me check.")


def hist(*replies, user="hey"):
    out = []
    for r in replies:
        out += [{"role": "user", "content": user}, {"role": "assistant", "content": r}]
    return out


def test_tracker_catches_overused_nickname_opener_and_topic():
    t = StyleTracker("Angelo")
    note = t.note(hist("Oh, sure thing boss. Don't skip your EMT classes.",
                       "Oh, fine boss. Still, EMT class tomorrow.",
                       "Oh, okay. Sounds good."), "what's for dinner")
    assert '"boss"' in note
    assert 'don\'t open with "Oh"' in note
    assert '"emt"' in note


def test_tracker_quiet_when_she_varies():
    t = StyleTracker("Angelo")
    assert t.note(hist("Four.", "Done, ten minutes.", "Opening it.")) == ""
    assert t.note(hist("Only one reply so far.")) == ""
    # he brought the topic up himself, so it's fair game
    assert '"emt"' not in t.note(hist("EMT stuff is hard.", "Your EMT class is at six."), "tell me about EMT")


def test_greetings_fit_the_time_and_name():
    rng = random.Random(3)
    late = {pick_greeting("Angelo", 2, rng=rng) for _ in range(30)}
    assert any("late" in g.lower() or "asleep" in g.lower() for g in late)
    assert all("{user}" not in g for g in late)
    assert pick_greeting("Angelo", 9, resumed=True, rng=rng).endswith(("up.", "online.", "were we?"))
    assert all("{user}" not in pick_greeting("", h, rng=rng) for h in range(24))


def test_numbers_out_loud():
    assert num_words(0) == "zero" and num_words(41) == "forty-one" and num_words(1234) == "one thousand two hundred thirty-four"
    assert speakable("It's 11:31 PM.") == "It's eleven thirty-one PM."
    assert speakable("Meet at 4:05 then") == "Meet at four oh five then"
    assert speakable("GPU at 41°C, 9% load") == "GPU at forty-one degrees celsius, nine percent load"
    assert speakable("about 3.5 gigs for $20") == "about three point five gigs for twenty dollars"
    assert speakable("the 21st of March, 2026") == "the twenty-first of March, twenty twenty-six"
    assert speakable("No numbers.") == "No numbers."


def test_voice_tags():
    can = {"laugh", "chuckle", "sigh", "gasp"}
    assert voice_tags("I know. [chuckle] But thanks.", can) == "I know. [chuckle] But thanks."
    assert voice_tags("Fine. *sighs* Okay.", can) == "Fine. [sigh] Okay."
    assert voice_tags("I know. [chuckle] But thanks.", ()) == "I know. But thanks."      # Kokoro would say "chuckle"
    assert voice_tags("A [link] stays", can) == "A [link] stays"


def test_examples_teach_tone_not_facts():
    """A small model copies example answers word for word ("Eleven thirty-one..." when asked the time),
    so the character bible must never contain anything a tool should answer."""
    import re
    text = (Path(__file__).resolve().parent.parent / "prompts" / "stella_examples.md").read_text(encoding="utf-8").lower()
    assert not re.search(r"\d", text)
    for factual in ("what time", "timer", "weather", "o'clock", "thirty", "minutes", "remind me to"):
        assert factual not in text, factual
    assert not re.search(r"\b(open|play|pause|skip|launch)\s+(my|the|some|spotify|youtube|music|chrome|discord)\b", text)


LEG = "You're gonna be busy, so don't let me catch you skipping leg day or anything."


def test_stuck_catchphrase_is_caught_three_ways():
    from stella.style import dedupe_history, drop_repeats, is_repeat, repeated_lines
    replies = [f"We were talking about your classes. {LEG}", f"January. {LEG}", "Four."]
    assert repeated_lines(replies) == [LEG]
    note = StyleTracker("Angelo").note(hist(*replies, user="I meant leg day"))
    assert "reusing a line" in note and "leg day" not in note                 # 1. she's told, without hearing it again
    cleaned = dedupe_history(hist(*replies))
    assert LEG not in cleaned[3]["content"] and cleaned[3]["content"] == "January."  # 2. memory cleaned
    assert is_repeat("You’re gonna be busy, so don’t let me catch you skipping leg day.", replies)   # 3. not said
    assert drop_repeats(f"Go get your ass to class. {LEG}", replies) == "Go get your ass to class."
    assert not is_repeat("Done.", ["Done.", "Done."])                          # short lines are fine to repeat


def test_sweep_numbers_people_say_in_pairs():
    assert speakable("RTX 4080, Ryzen 9 7900, port 8765") == "RTX forty eighty, Ryzen nine seventy-nine hundred, port eighty-seven sixty-five"
    assert speakable("1,234 notes at 4000 rpm") == "one thousand two hundred thirty-four notes at four thousand rpm"
    assert speakable("version 1.2.3 on 127.0.0.1") == "version one dot two dot three on one hundred twenty-seven dot zero dot zero dot one"


def test_sweep_scrub_keeps_real_questions():
    assert scrub("Got it. Let me know if you want me to save that to your vault.").endswith("vault.")
    assert scrub("Sure. Let me know if you need anything else.") == "Sure."


def test_sweep_name_needs_three_of_four():
    t = StyleTracker("Angelo")
    assert "his name" not in t.note(hist("Angelo, good plan.", "Sure thing, Angelo.", "Fine."))
    assert "his name" in t.note(hist("Angelo, good plan.", "Sure, Angelo.", "Fine, Angelo.", "Ok."))


def test_tool_words_are_not_dragged_in_topics():
    t = StyleTracker("Angelo")
    note = t.note(hist("Want me to save that to your vault?", "Done, it's in your vault.", "January."),
                  "when do classes start")
    assert "vault" not in note


def test_from_angelos_real_log():
    """Built from his actual conversation log, where the leg day line got stuck for five replies."""
    from stella.brain import clean_pasted
    from stella.style import dedupe_history, drop_repeats
    leg = "You’re gonna be busy, so don’t let me catch you skipping leg day or anything."
    a = f"We were talking about your EMT classes starting in January. {leg}"
    b = f"We were talking about your EMT classes starting in January and what to expect. {leg}"
    # a reply that's ALL repeats keeps its least repetitive sentence, not the whole thing
    assert drop_repeats(b, [a]) == "We were talking about your EMT classes starting in January and what to expect."
    seen = [m["content"] for m in dedupe_history(hist(a, b, f"January. {leg}")) if m["role"] == "assistant"]
    assert sum("skipping leg day" in s for s in seen) == 0     # stuck lines are purged entirely
    note = StyleTracker("Angelo").note(hist(a, b, f"January. {leg}"), "what's up")
    assert "reusing a line" in note and '"don"' not in note and '"anything"' not in note
    assert clean_pasted("\\- Who I am: \\*Angelo\\*, {user\\_name}") == "- Who I am: *Angelo*, {user_name}"


def test_stuck_line_is_gone_from_memory_entirely():
    from stella.style import QUICK_REPLIES, dedupe_history, least_repeated
    leg = "You’re gonna be busy, so don’t let me catch you skipping leg day or anything."
    h = hist(f"We were talking about EMT. {leg}", f"January. {leg}", "Four.")
    seen = [m["content"] for m in dedupe_history(h) if m["role"] == "assistant"]
    assert not any("leg day" in s for s in seen)          # not even the first copy
    assert seen == ["We were talking about EMT.", "January.", "Four."]
    # a reply that's nothing but the stuck line: a quick neutral reply, not the catchphrase
    assert least_repeated([leg], [f"January. {leg}", f"Sure. {leg}"]) in QUICK_REPLIES   # stuck: said twice
    assert least_repeated([leg], [f"January. {leg}"]) == leg                              # said once: fine again
    assert least_repeated(["Totally new thought here, honestly."], [leg]) == "Totally new thought here, honestly."


def test_uh_huh_replay():
    """His exact 5:53 run: he said "Uh-huh", her whole reply was the stuck line, and the fallback said it anyway."""
    from stella import core
    leg = "You're gonna be busy, so don't let me catch you skipping leg day or anything."

    class Brain:
        history = []
        for r in (f"January. {leg}", f"We were talking about EMT. {leg}"):
            history += [{"role": "user", "content": "x"}, {"role": "assistant", "content": r}]
        last_tool_calls = []

        def stream_reply(self, text, nudge=""):
            yield leg

    class Spk:
        on_first_audio = None
        said = []
        def say(self, t): self.said.append(t)
        def wait(self): pass

    spk = Spk()
    core.Stella({"assistant": {"name": "Stella"}, "debug": {}, "tts": {}}, Brain(), spk).respond("Uh-huh.", 0.0)
    from stella.style import QUICK_REPLIES
    assert len(spk.said) == 1 and spk.said[0] in QUICK_REPLIES


def test_sound_tag_cant_smuggle_a_catchphrase():
    """His 6:03 boot: "[chuckle] You're gonna be busy," got past the filter because "chuckle" looked new."""
    from stella.style import is_repeat
    leg = "You’re gonna be busy, so don’t let me catch you skipping leg day or anything."
    assert is_repeat("[chuckle] You’re gonna be busy,", [f"January. {leg}"])
    assert not is_repeat("[chuckle] Okay, that one was actually funny.", [f"January. {leg}"])
