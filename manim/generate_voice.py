"""Generate English AI voiceovers (MP3), subtitles (SRT), and beat timings.

Uses Microsoft Edge Neural TTS (`edge-tts`, voice `en-US-AndrewNeural`) so the
entire team can reproduce the exact narration clips and timestamps.

Outputs:
  - manim/assets/voice/<scene>.mp3
  - manim/assets/subtitles/<scene>.srt
  - manim/assets/voice/timings.json
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import edge_tts
from mutagen.mp3 import MP3

VOICE = "en-US-AndrewNeural"
RATE = "-5%"  # ~140-145 wpm, matching the group storyboard target

MANIM_DIR = Path(__file__).resolve().parent
VOICE_DIR = MANIM_DIR / "assets" / "voice"
SUB_DIR = MANIM_DIR / "assets" / "subtitles"


# Each scene is a list of (beat_key, spoken_sentences).
# Spoken text spells out "AdaBoost M1" / "AdaBoost M2" so TTS does not say "dot".
SCENES: dict[str, list[tuple[str, list[str]]]] = {
    "s01_problem": [
        ("bank", [
            "Imagine you work at a bank and have to flag fraudulent transfers.",
        ]),
        ("rules", [
            "You only have simple rules of thumb, like large transfers are suspicious.",
            "Each rule is only a little better than guessing.",
        ]),
        ("error", [
            "On our simulated data, the best single rule, flag anything above forty million dong, "
            "still gets sixteen point five percent of transfers wrong, "
            "because it misses every fraud that happens at night.",
        ]),
        ("question", [
            "This raises a question from learning theory.",
            "If we can always find a rule that is slightly better than chance, "
            "can we combine many such rules into one classifier that is almost always right?",
            "Theory said yes.",
        ]),
        ("paper", [
            "Whether it works on real data is what Yoav Freund and Robert Schapire tested in 1996, "
            "with an algorithm called AdaBoost.",
        ]),
        ("message", [
            "The idea in one sentence: many weak rules, each focusing on the mistakes of the ones before it, "
            "vote together, with weights, to form one strong classifier.",
        ]),
    ],
    "s02_prior": [
        ("intro", [
            "AdaBoost builds on two earlier ideas.",
        ]),
        ("bbm", [
            "The first is Boost-by-Majority, by Yoav Freund in 1995.",
            "It runs the weak learner many times on reweighted data and takes a simple majority vote.",
        ]),
        ("gamma", [
            "It is proven to work, but only if we know in advance how much better than chance the weak learner is.",
            "That number, gamma, is usually unknown, and rounds that do better than gamma bring no extra benefit.",
        ]),
        ("bagging", [
            "The second is Bagging, by Leo Breiman in 1996.",
            "It trains the same learner on many random resamples of the data and lets them vote.",
            "This reduces variance, so it helps unstable learners such as decision trees.",
        ]),
        ("fraud", [
            "But it cannot fix a learner that is too simple.",
            "On our fraud data, fifty bagged rules still make sixteen point five percent errors, "
            "because every resample picks the same rule.",
        ]),
        ("table", [
            "AdaBoost keeps the reweighting, needs no gamma, and weighs each vote by how accurate that rule was.",
        ]),
    ],
    "s03_adaboost_m1": [
        ("points_and_weights", [
            "Let's watch AdaBoost M1 train on twelve examples with two features.",
            "Blue circles and orange squares show the two classes.",
            "Each marker's area represents its weight.",
            "At the start, every example has the same weight, one twelfth.",
        ]),
        ("stump_scan", [
            "Our weak learner is a decision stump.",
            "It can split the plane with one horizontal or vertical line.",
        ]),
        ("first_regions", [
            "The first stump puts everything below this line in the orange class "
            "and everything above it in the blue class.",
        ]),
        ("first_mistakes", [
            "Two orange squares land on the blue side.",
        ]),
        ("first_epsilon", [
            "The weighted error is the sum of the weights of those two mistakes.",
            "Since both weigh one twelfth, the first weighted error is one sixth.",
        ]),
        ("first_beta", [
            "We use that error to calculate beta, which is one fifth here.",
        ]),
        ("multiply_weights", [
            "Multiply each correct example's weight by beta.",
            "Each wrong example keeps its weight at this step.",
        ]),
        ("normalize_weights", [
            "Then divide all the weights by their new total so they add up to one again.",
        ]),
        ("new_weights", [
            "After normalization, each mistake carries a quarter of the total weight.",
            "Each correct example carries one twentieth.",
            "The next stump has a stronger incentive to get those two squares right.",
        ]),
        ("round2_split", [
            "Fit the stump again with the new weights.",
            "This time the best split is vertical.",
        ]),
        ("round2_fixed", [
            "It fixes both earlier mistakes, but it puts three orange squares on the wrong side.",
        ]),
        ("round2_epsilon", [
            "Each of those carries only one twentieth of the weight, "
            "so the new weighted error is fifteen percent.",
        ]),
        ("round3_split", [
            "We repeat the update and fit a third stump on the resulting weights.",
        ]),
        ("vote_formula", [
            "How do we classify a point after training?",
            "Each stump predicts a class and gives that class a vote equal to the log of one over beta.",
            "A smaller weighted error gives a larger vote.",
        ]),
        ("vote_bars", [
            "For this point, the first and second stumps vote blue, and the third votes orange.",
        ]),
        ("vote_winner", [
            "The blue votes add up to about three point three four.",
            "Orange gets about two point zero one.",
            "Blue wins.",
        ]),
        ("boundary_r1", [
            "Do the same vote everywhere and you get the ensemble's decision boundary.",
            "After one round it makes two training mistakes.",
        ]),
        ("boundary_r2", [
            "After two rounds it makes three.",
        ]),
        ("boundary_r3", [
            "After the third round it gets all twelve training points right in this example.",
            "The error need not drop on every round.",
        ]),
        ("outro", [
            "Next, we'll look at the theoretical bound on training error.",
        ]),
    ],
    "s04_bound": [
        ("edge", [
            "How fast does the training error fall?",
            "Write each weighted error as one half minus gamma t.",
            "Gamma t is the edge of h t over random guessing.",
        ]),
        ("bound", [
            "Freund and Schapire proved that the training error of h final is at most the product, "
            "over all rounds, of the square root of one minus four gamma t squared.",
        ]),
        ("factors", [
            "Each factor is below one, so every round lowers the bound.",
            "In our twelve-point example, three rounds bring it down to about zero point three four.",
        ]),
        ("exponential", [
            "If every edge is at least gamma, the bound falls exponentially, "
            "like e to the minus two gamma squared T.",
        ]),
        ("conditions", [
            "But this needs every epsilon t below one half, and it bounds training error, not test error.",
        ]),
    ],
    "s05_adaboost_m2": [
        ("catch", [
            "AdaBoost M1 has a catch when there are more than two classes.",
            "Every weak hypothesis still needs an error below one half.",
            "With two classes, that is just better than a coin flip.",
        ]),
        ("letter", [
            "With twenty-six letters, a one-threshold rule can name only a few of them, "
            "so it is wrong far more than half the time.",
            "On the letter dataset, our M1 stops after its first round, at ninety-three percent test error.",
        ]),
        ("plausibility", [
            "AdaBoost M2 asks for less.",
            "Instead of naming one class, the weak hypothesis gives every label a plausibility "
            "between zero and one.",
            "It may say: this is an O or a Q, but surely not a C.",
        ]),
        ("pairs", [
            "The weights now sit on pairs: an example together with one of its wrong labels.",
        ]),
        ("pseudoloss", [
            "The pseudo-loss measures how plausible the wrong labels look compared with the right one.",
            "A rule only needs pseudo-loss below one half.",
        ]),
        ("update", [
            "Pairs that still confuse it gain weight, so the next rule learns to tell exactly those labels apart.",
        ]),
        ("vote", [
            "The final vote adds up each label's plausibility, weighted by log of one over beta t.",
        ]),
        ("result", [
            "On letter, test error drops from ninety-three to thirty-five percent.",
        ]),
    ],
    "s07_conclusion": [
        ("weakness", [
            "AdaBoost also has a weakness: it trusts the labels.",
        ]),
        ("noise", [
            "Back to our fraud data.",
            "Twenty-seven transfers, four and a half percent, carry the wrong label.",
        ]),
        ("grow", [
            "No rule can fit them, so their weight keeps growing.",
            "After fifty rounds they hold thirty-seven percent of all the weight, "
            "and later rules bend towards the noise.",
        ]),
        ("cleve", [
            "On the noisy cleve heart data, our test error is lowest near twenty rounds, "
            "at seventeen point six percent, then creeps up to eighteen point nine.",
        ]),
        ("brownboost", [
            "BrownBoost, by Freund in 2001, gives up on examples that stay wrong for too long.",
        ]),
        ("summary", [
            "To sum up: many weak classifiers, each focusing on the mistakes of the ones before it, "
            "vote with weights to form one strong classifier.",
        ]),
    ],
    "s08_references": [
        ("list", [
            "This video is based on the sources on screen.",
            "Full references are in the description.",
        ]),
        ("thanks", [
            "Thanks for watching.",
        ]),
    ],
}


def format_srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def display_caption(text: str) -> str:
    text = text.replace("AdaBoost M1", "AdaBoost.M1")
    text = text.replace("AdaBoost M2", "AdaBoost.M2")
    return text


def wrap_subtitle(text: str, max_chars: int = 58) -> str:
    words = text.split()
    lines: list[str] = []
    cur: list[str] = []
    for w in words:
        if cur and sum(len(x) for x in cur) + len(cur) + len(w) > max_chars:
            lines.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(" ".join(cur))
    return "\n".join(lines)


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


async def synthesize_scene(scene_name: str, beats: list[tuple[str, list[str]]]) -> dict:
    all_sentences = [s for _, sents in beats for s in sents]
    full_text = " ".join(all_sentences)

    mp3_path = VOICE_DIR / f"{scene_name}.mp3"
    srt_path = SUB_DIR / f"{scene_name}.srt"

    comm = edge_tts.Communicate(full_text, VOICE, rate=RATE, boundary="SentenceBoundary")
    boundaries: list[dict] = []
    audio_chunks: list[bytes] = []

    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            audio_chunks.append(chunk["data"])
        elif chunk["type"] == "SentenceBoundary":
            start = chunk["offset"] / 1e7
            dur = chunk["duration"] / 1e7
            boundaries.append({
                "start": start,
                "end": start + dur,
                "text": chunk["text"].strip(),
            })

    mp3_path.write_bytes(b"".join(audio_chunks))
    total_duration = float(MP3(str(mp3_path)).info.length)

    # Write clean SRT subtitles from sentence boundaries
    srt_lines: list[str] = []
    for idx, b in enumerate(boundaries, start=1):
        srt_lines.append(str(idx))
        srt_lines.append(f"{format_srt_time(b['start'])} --> {format_srt_time(b['end'])}")
        srt_lines.append(wrap_subtitle(display_caption(b["text"])))
        srt_lines.append("")
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    # Map each beat to its exact end timestamp by matching sentence boundaries in order
    beat_records: list[dict] = []
    b_idx = 0
    prev_end = 0.0
    for beat_key, sents in beats:
        expected = norm(" ".join(sents))
        matched_start = boundaries[b_idx]["start"] if b_idx < len(boundaries) else prev_end
        acc = ""
        matched_end = prev_end
        while b_idx < len(boundaries):
            acc += norm(boundaries[b_idx]["text"])
            matched_end = boundaries[b_idx]["end"]
            b_idx += 1
            if len(acc) >= len(expected) - 2:
                break
        beat_records.append({
            "beat": beat_key,
            "start": round(matched_start, 2),
            "end": round(matched_end, 2),
        })
        prev_end = matched_end

    # Compute per-beat durations whose sum equals total_duration (with tail padding on final beat)
    beat_durations: dict[str, float] = {}
    beat_ends: dict[str, float] = {}
    cursor = 0.0
    for i, rec in enumerate(beat_records):
        end_t = total_duration if i == len(beat_records) - 1 else rec["end"]
        dur = max(0.5, round(end_t - cursor, 2))
        beat_durations[rec["beat"]] = dur
        cursor = round(cursor + dur, 2)
        beat_ends[rec["beat"]] = cursor

    return {
        "scene": scene_name,
        "voice": VOICE,
        "rate": RATE,
        "mp3": str(mp3_path.relative_to(MANIM_DIR)).replace("\\", "/"),
        "srt": str(srt_path.relative_to(MANIM_DIR)).replace("\\", "/"),
        "duration": round(total_duration, 2),
        "word_count": len(full_text.split()),
        "sentences_detected": len(boundaries),
        "sentences_expected": len(all_sentences),
        "beat_durations": beat_durations,
        "beat_ends": beat_ends,
    }


async def main() -> None:
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    SUB_DIR.mkdir(parents=True, exist_ok=True)

    summary = {}
    for scene_name, beats in SCENES.items():
        info = await synthesize_scene(scene_name, beats)
        summary[scene_name] = info
        print(
            f"{scene_name:18s} | {info['duration']:6.2f}s | "
            f"{info['word_count']:3d} words | "
            f"sents {info['sentences_detected']}/{info['sentences_expected']}"
        )

    timings_path = VOICE_DIR / "timings.json"
    timings_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    total = sum(v["duration"] for v in summary.values())
    print(f"\nTotal narrated runtime (7 scenes): {int(total // 60)}:{total % 60:05.2f} ({total:.2f}s)")
    print(f"Saved timings to {timings_path}")


if __name__ == "__main__":
    asyncio.run(main())

