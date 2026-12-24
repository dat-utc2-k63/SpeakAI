"""Build `whisper_data/speakai_conv` from the 5 reference 1-1 conversations (Teacher + Student)
and idempotently merge them into `whisper_data/merged/{train,val}.jsonl`.

Audio clips are decoded from the raw MP3 files without denoising so they match
natural microphone acoustics like `edacc` and `l2_arctic_vi`.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import random
import sys
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEAKER_DIARIZE_ROOT = REPO_ROOT / "speaker-diarize"
for p in (REPO_ROOT, SPEAKER_DIARIZE_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from speaker_diarize.audio_io import load_audio

TARGET_SR = 16000
SEED = 42
SOURCE_TAG = "speakai_conv"

AUDIO_SRC_DIR = REPO_ROOT / "test-audio" / "data_AI_Speaking" / "audio_2_nguoi"
AUDIO_NEW_SRC_DIR = REPO_ROOT / "test-audio" / "data_AI_Speaking" / "audio_tung_nguoi_new"
OUT_BASE_DIR = REPO_ROOT / "whisper_data" / SOURCE_TAG
OUT_AUDIO_DIR = OUT_BASE_DIR / "audio"
OUT_META_PATH = OUT_BASE_DIR / "metadata.jsonl"

MERGED_DIR = REPO_ROOT / "whisper_data" / "merged"
TRAIN_JSONL = MERGED_DIR / "train.jsonl"
VAL_JSONL = MERGED_DIR / "val.jsonl"

# Verified turn annotations: (turn_idx, role, start_sec, end_sec, transcript)
# Overlapping artifact turns Du #21 and Duc #09 are intentionally excluded.
CONVERSATIONS: Dict[str, Tuple[str, List[Tuple[int, str, float, float, str]]]] = {
    "du": (
        "Du.mp3",
        [
            (1, "teacher", 0.05, 2.20, "hello what's your name"),
            (2, "student", 2.20, 3.75, "my name is du"),
            (3, "teacher", 3.75, 6.50, "okay how do you spell your name du"),
            (4, "student", 6.50, 8.60, "d u"),
            (5, "teacher", 8.60, 12.20, "oh okay so how many people are there in your family"),
            (6, "student", 12.20, 15.30, "there are three people in my family"),
            (7, "teacher", 15.30, 16.70, "who are they"),
            (8, "student", 16.70, 20.50, "my mom my dad and me"),
            (9, "teacher", 20.50, 25.10, "all right so um what is your favorite fruit"),
            (10, "student", 25.10, 33.90, "my favorite food is fruit fruit is apple"),
            (11, "teacher", 33.90, 36.75, "so good okay so what is your favorite food"),
            (12, "student", 36.75, 39.25, "my favorite food is pizza"),
            (13, "teacher", 39.25, 44.45, "hmm and how about your drinks what is your favorite drink"),
            (14, "student", 44.45, 46.85, "my favorite drink is"),
            (15, "teacher", 46.85, 48.70, "what is it"),
            (16, "student", 48.70, 50.00, "coca cola"),
            (17, "teacher", 50.00, 54.95, "oh you like coca cola all right so what color do you like"),
            (18, "student", 54.95, 57.65, "i like tur turco turquoise"),
            (19, "teacher", 57.65, 63.80, "yes turquoise okay like turquoise color and how about the weather what"),
            (20, "student", 63.80, 64.55, "i like"),
            (22, "student", 66.00, 67.95, "favorite weather is sunny"),
            (23, "teacher", 67.95, 72.70, "mm hmm and how about the animals what is your favorite animal"),
            (24, "student", 72.70, 76.35, "my favorite animal is the blue whale"),
            (25, "teacher", 76.35, 81.25, "oh the blue whale and by the way why do you like blue whale"),
            (26, "student", 81.25, 86.90, "because it's bigger than the other animals at once"),
            (27, "teacher", 86.90, 90.50, "okay very good du goodbye"),
        ],
    ),
    "duc": (
        "Duc.mp3",
        [
            (1, "teacher", 0.05, 2.00, "hi what's your name"),
            (2, "student", 2.00, 3.65, "my name is duc"),
            (3, "teacher", 3.65, 10.00, "okay duc how do you spell your name how do you spell your name"),
            (4, "student", 10.00, 12.45, "d d u c"),
            (5, "teacher", 12.45, 16.60, "okay and how many people are there in your family"),
            (6, "student", 16.60, 21.45, "uh it's three three"),
            (7, "teacher", 21.45, 22.15, "there are"),
            (8, "student", 22.15, 26.85, "there are three people in my family"),
            (10, "teacher", 26.85, 28.15, "and who are they"),
            (11, "student", 28.15, 34.60, "it uh mother father and me"),
            (12, "teacher", 34.60, 38.30, "me okay so what is your favorite fruit"),
            (13, "student", 38.30, 43.35, "my favorite fruit is strawberry"),
            (14, "teacher", 43.35, 45.70, "and what is your favorite food"),
            (15, "student", 45.70, 54.75, "my favorite food is uh my favorite food is fish"),
            (16, "teacher", 54.75, 57.20, "and what is your favorite drinks"),
            (17, "student", 57.20, 60.20, "my favorite drink is coca"),
            (18, "teacher", 60.20, 63.65, "and how about the color what color do you like"),
            (19, "student", 63.65, 66.30, "i like green"),
            (20, "teacher", 66.30, 71.45, "and what is the weather uh do you like what weather do you"),
            (21, "student", 71.45, 73.00, "i like snowy"),
            (22, "teacher", 73.00, 79.50, "okay you like snowy okay and how about the animals duc what is your favorite animal"),
            (23, "student", 79.50, 82.20, "my favorite animal is mantis"),
            (24, "teacher", 82.20, 84.95, "hmm okay why do you like mantis"),
            (25, "student", 84.95, 90.60, "because they they can eat insects"),
            (26, "teacher", 90.60, 92.65, "okay very good duc goodbye goodbye"),
        ],
    ),
    "khoa": (
        "Khoa.mp3",
        [
            (1, "teacher", 0.05, 1.65, "hi what's your name"),
            (2, "student", 1.65, 2.95, "my name is khoa"),
            (3, "teacher", 2.95, 4.90, "how do you spell your name"),
            (4, "student", 4.90, 10.25, "k h a a o a"),
            (5, "teacher", 10.25, 14.90, "okay and how many people are there in your family"),
            (6, "student", 14.90, 20.30, "there are five people in my house"),
            (7, "teacher", 20.30, 21.95, "who are they"),
            (8, "student", 21.95, 29.80, "my sister my mother my grandma my aunt and me"),
            (9, "teacher", 29.80, 33.10, "okay so what is your favorite fruit"),
            (10, "student", 33.10, 38.00, "my favorite fruit is grapes"),
            (11, "teacher", 38.00, 40.00, "what is your favorite food"),
            (12, "student", 40.00, 46.95, "my favorite food is rice and meat"),
            (13, "teacher", 46.95, 51.90, "and how about your drinks what is your favorite drinks"),
            (14, "student", 51.90, 55.05, "my favorite drink is orange juice"),
            (15, "teacher", 55.05, 57.55, "and what is your favorite color"),
            (16, "student", 57.55, 60.00, "my favorite color is red"),
            (17, "teacher", 60.00, 62.00, "what is your favorite weather"),
            (18, "student", 62.00, 64.35, "my favorite weather is windy"),
            (19, "teacher", 64.35, 70.30, "mm hmm and how about the animals khoa what is your favorite animal"),
            (20, "student", 70.30, 72.85, "my favorite animal is cat"),
            (21, "teacher", 72.85, 74.80, "and why do you like cat"),
            (22, "student", 74.80, 77.50, "because it's very cute"),
            (23, "teacher", 77.50, 84.05, "hmm very good cat is very cute thank you so much for your time khoa goodbye"),
            (24, "student", 84.05, 84.75, "bye"),
            (25, "teacher", 84.75, 85.25, "okay"),
        ],
    ),
    "sophia": (
        "Sophia.mp3",
        [
            (1, "teacher", 0.05, 2.85, "hi what's your name"),
            (2, "student", 2.85, 4.95, "my name is sophia"),
            (3, "teacher", 4.95, 7.30, "hello sophia how do you spell your name"),
            (4, "student", 7.30, 12.05, "s o p h i a"),
            (5, "teacher", 12.05, 16.50, "okay and how many people are there in your family sophia"),
            (6, "student", 16.50, 19.70, "there are four people in my family"),
            (7, "teacher", 19.70, 21.10, "and who are they"),
            (8, "student", 21.10, 25.10, "my mom my dad my baby brother and me"),
            (9, "teacher", 25.10, 29.25, "okay and what is your favorite fruit"),
            (10, "student", 29.25, 30.55, "fruit or food"),
            (11, "teacher", 30.55, 31.50, "fruit"),
            (12, "student", 31.50, 33.80, "my favorite fruit is coconut"),
            (13, "teacher", 33.80, 37.40, "all right so what is your favorite food"),
            (14, "student", 37.40, 39.90, "my favorite food is sausage"),
            (15, "teacher", 39.90, 44.00, "hmm and how about drinks what is your favorite drink"),
            (16, "student", 44.00, 46.60, "my favorite drink is orange juice"),
            (17, "teacher", 46.60, 49.80, "mm hmm and what is your favorite color"),
            (18, "student", 49.80, 52.90, "my favorite color is pink"),
            (19, "teacher", 52.90, 55.45, "and what is your favorite weather"),
            (20, "student", 55.45, 58.85, "my favorite weather is snowy"),
            (21, "teacher", 58.85, 69.85, "okay and how about the um how do you call it like the animals what is your favorite animals"),
            (22, "student", 69.85, 73.10, "my favorite animal is cat"),
            (23, "teacher", 73.10, 79.55, "hmm all right you like cat and why do you like cat sophia"),
            (24, "student", 79.55, 86.80, "i like cats because it's cute and small"),
            (25, "teacher", 86.80, 90.55, "okay very good thank you so much sophia goodbye"),
        ],
    ),
    "vinh": (
        "Vinh.mp3",
        [
            (1, "teacher", 0.05, 1.85, "hi what's your name"),
            (2, "student", 1.85, 3.00, "my name is vinh"),
            (3, "teacher", 3.00, 5.15, "how do you spell your name"),
            (4, "student", 5.15, 8.40, "v i n h"),
            (5, "teacher", 8.40, 9.85, "how old are you"),
            (6, "student", 9.85, 12.00, "i'm eight years old"),
            (7, "teacher", 12.00, 14.90, "okay vinh how many people are there in your family"),
            (8, "student", 14.90, 16.35, "i six people"),
            (9, "teacher", 16.35, 17.00, "there are"),
            (10, "student", 17.00, 19.15, "there are six people in my family"),
            (11, "teacher", 19.15, 22.55, "who are they vinh"),
            (12, "student", 22.55, 25.45, "my mom dad three sister"),
            (13, "teacher", 25.45, 30.30, "three sisters and me okay and what is your favorite fruit"),
            (14, "student", 30.30, 36.65, "my favorite fruit is watermelon"),
            (15, "teacher", 36.65, 38.40, "what is your favorite food"),
            (16, "student", 38.40, 42.30, "my favorite food is chicken"),
            (17, "teacher", 42.30, 46.60, "okay and what is your favorite drink"),
            (18, "student", 46.60, 48.05, "my fav"),
            (19, "teacher", 48.05, 49.20, "drink"),
            (20, "student", 49.20, 51.45, "my favorite is soda"),
            (21, "teacher", 51.45, 54.70, "mm okay and what is your favorite color"),
            (22, "student", 54.70, 56.95, "my favorite color is black"),
            (23, "teacher", 56.95, 62.75, "oh you like black and what is your favorite weather"),
            (24, "student", 62.75, 66.35, "my favorite weather is sunny"),
            (25, "teacher", 66.35, 69.35, "okay and what is your favorite animal"),
            (26, "student", 69.35, 72.35, "my favorite animal is lion"),
            (27, "teacher", 72.35, 75.00, "mm okay why do you like lion"),
            (28, "student", 75.00, 77.85, "i like"),
            (29, "teacher", 77.85, 79.05, "lion"),
            (30, "student", 79.05, 86.05, "lion lion because the strong it's strong"),
            (31, "teacher", 86.05, 91.55, "okay very good you like lion because it's strong okay thank you so much vinh goodbye"),
        ],
    ),
    # --- 6 new 1-1 conversations from audio_tung_nguoi_new (verified via native audio + TwoSpeakerSplitter) ---
    "khoa_new": (
        "Khoa.mp3",
        [
            (1, "teacher", 0.10, 1.85, "hello"),
            (2, "student", 1.85, 4.00, "hello"),
            (3, "teacher", 4.00, 5.45, "how are you today"),
            (4, "student", 5.45, 6.75, "i'm good"),
            (5, "teacher", 6.75, 9.05, "oh and what is your name"),
            (6, "student", 9.20, 10.90, "my name is khoa"),
            (7, "teacher", 10.90, 14.00, "khoa so what are you wearing today"),
            (8, "student", 14.00, 20.80, "i wearing i'm wearing white t shirt and white shorts"),
            (9, "teacher", 20.80, 23.95, "okay and what is your favorite uh food"),
            (10, "student", 23.95, 27.00, "my favorite food is rice"),
            (11, "teacher", 27.00, 29.85, "mm what is your favorite drinks"),
            (12, "student", 29.85, 33.70, "my favorite drinks is orange juice"),
            (13, "teacher", 33.70, 39.35, "orange juice how many people are there in your family"),
            (14, "student", 39.35, 42.45, "there are five people in my family"),
            (15, "teacher", 42.45, 44.95, "mm and who are they"),
            (16, "student", 44.95, 51.30, "my grandma my aunt my mother my sister and me"),
            (17, "teacher", 51.30, 55.60, "mm okay and do you like cats"),
            (18, "student", 55.60, 58.05, "yes i do"),
            (19, "teacher", 58.05, 60.75, "and why do you like cat"),
            (20, "student", 60.75, 64.80, "i like cat because it's cute"),
            (21, "teacher", 64.80, 67.25, "okay very good goodbye"),
            (22, "student", 67.40, 68.00, "goodbye"),
        ],
    ),
    "kim": (
        "Kim.mp3",
        [
            (1, "teacher", 0.05, 2.25, "hello"),
            (2, "student", 2.25, 3.00, "hello"),
            (3, "teacher", 3.00, 4.65, "how are you today"),
            (4, "student", 4.65, 6.15, "i'm fine thank you"),
            (5, "teacher", 6.15, 8.15, "oh by the way what is your name"),
            (6, "student", 8.15, 9.50, "my name is kim"),
            (7, "teacher", 9.50, 13.15, "hi kim what are you wearing today kim"),
            (8, "student", 13.15, 21.15, "i wearing a orange t shirt and a blue short"),
            (9, "teacher", 21.15, 22.75, "okay what's your favorite uh food"),
            (10, "student", 22.75, 24.40, "my favorite food is pizza"),
            (11, "teacher", 24.40, 26.90, "what is your favorite drink kim"),
            (12, "student", 26.90, 29.70, "my favorite drink is lemonade"),
            (13, "teacher", 29.70, 32.60, "mm and how many people are there in your family"),
            (14, "student", 32.60, 36.40, "there are four people in my family"),
            (15, "teacher", 36.40, 41.60, "and who are they kim"),
            (16, "student", 41.60, 44.90, "mother my mother my father my sister and me"),
            (17, "teacher", 44.90, 46.85, "mm and by the way kim do you like cats"),
            (18, "student", 46.85, 52.30, "yes i do"),
            (19, "teacher", 52.30, 56.45, "mm why do you like cat"),
            (20, "student", 56.45, 58.90, "because it's so cute"),
            (21, "teacher", 58.90, 60.85, "okay very good goodbye kim"),
            (22, "student", 60.85, 64.70, "goodbye teacher"),
        ],
    ),
    "tri": (
        "Trí.mp3",
        [
            # Overlapping "hello everyone / hello" (0.0-1.5s) and loud scream "a!" (33.2-34.5s) excluded.
            (1, "student", 1.75, 2.95, "hello"),
            (2, "teacher", 3.00, 4.95, "hi how are you today"),
            (3, "student", 5.05, 6.85, "i'm good"),
            (4, "teacher", 6.95, 9.55, "you're good so what's your name"),
            (5, "student", 9.65, 11.10, "my name is tri"),
            (6, "teacher", 11.25, 13.70, "right so what are you wearing today tri"),
            (7, "student", 14.00, 17.30, "i'm wearing orange t shirt and black short"),
            (8, "teacher", 17.30, 21.15, "all right so what is your favorite uh food"),
            (9, "student", 21.35, 25.60, "my favorite food is rice and egg"),
            (10, "teacher", 25.80, 28.90, "what is your favorite drink"),
            (11, "student", 29.00, 32.80, "my favorite drink is cacao juice"),
            (12, "teacher", 34.80, 37.30, "how many people are there in your family"),
            (13, "student", 37.35, 40.50, "there are three people in my family"),
            (14, "teacher", 40.55, 42.15, "who are they"),
            (15, "student", 42.20, 46.90, "there are dad mom and me"),
            (16, "teacher", 47.05, 50.70, "okay do you like cats tri"),
            (17, "student", 50.70, 52.90, "no no i don't"),
            (18, "teacher", 52.90, 60.05, "oh and why why you don't like um cats tri"),
            (19, "student", 60.05, 62.65, "because because it's dangerous"),
            (20, "teacher", 62.65, 69.00, "dangerous yeah goodbye"),
        ],
    ),
    "truc_anh": (
        "Trúc Anh.mp3",
        [
            (1, "teacher", 0.05, 1.00, "hello"),
            (2, "student", 1.00, 2.00, "hi"),
            (3, "teacher", 2.00, 3.75, "how are you today"),
            (4, "student", 3.75, 6.05, "i'm fine thank you"),
            (5, "teacher", 6.05, 7.65, "and what's your name"),
            (6, "student", 7.85, 10.20, "my name is truc anh"),
            (7, "teacher", 10.20, 15.05, "hi truc anh okay so what are you wearing today truc anh"),
            (8, "student", 15.05, 21.35, "i wearing pink t shirt and brown skirt"),
            (9, "teacher", 21.35, 24.90, "okay and what's your favorite uh food"),
            (10, "student", 24.90, 28.10, "my favorite food is ice cream"),
            (11, "teacher", 28.10, 30.10, "and what's your favorite drink"),
            (12, "student", 30.30, 35.80, "my favorite drink is coconut water"),
            (13, "teacher", 35.80, 38.30, "how many people are there in your family"),
            (14, "student", 38.60, 42.60, "there are five people in my family"),
            (15, "teacher", 42.60, 43.65, "who are they"),
            (16, "student", 43.65, 50.35, "they are my dad my mom my aunt my baby sister and me"),
            (17, "teacher", 50.35, 53.00, "okay truc anh do you like cats"),
            (18, "student", 53.00, 54.50, "yes i do"),
            (19, "teacher", 54.50, 55.80, "why do you like cats"),
            (20, "student", 55.80, 57.55, "because it's cute"),
            (21, "teacher", 57.55, 62.65, "cute okay goodbye truc anh"),
            (22, "student", 62.65, 63.65, "bye"),
        ],
    ),
    "yen": (
        "Yến.mp3",
        [
            # Overlapping greeting "hello / hello teacher" (0.0-2.0s) excluded.
            (1, "teacher", 2.00, 4.00, "hi how are you today"),
            (2, "student", 4.00, 5.45, "i'm good and you"),
            (3, "teacher", 5.45, 10.95, "you're good i'm great thanks for asking and what is your name"),
            (4, "student", 10.95, 12.10, "my name's yen"),
            (5, "teacher", 12.10, 16.45, "okay yen so yen what are you wearing today"),
            (6, "student", 16.45, 22.75, "i'm wearing a pink t shirt and a blue short"),
            (7, "teacher", 22.75, 28.10, "okay very good so yen what is your favorite uh food"),
            (8, "student", 28.10, 30.30, "my favorite food is"),
            (9, "teacher", 30.30, 31.25, "my"),
            (10, "student", 31.25, 37.00, "my favorite food is fried and chicken"),
            (11, "teacher", 37.00, 38.60, "fried chicken"),
            (12, "student", 38.60, 40.00, "fried chicken"),
            (13, "teacher", 40.00, 43.45, "okay so what is your favorite uh drink"),
            (14, "student", 43.45, 48.60, "my favorite drink is orange juice"),
            (15, "teacher", 48.60, 52.15, "all right so how many people are there in your family"),
            (16, "student", 52.15, 57.45, "there are four people in my family"),
            (17, "teacher", 57.45, 59.05, "mm and who are they"),
            (18, "student", 59.05, 67.75, "is mom mama father sister and me"),
            (19, "teacher", 67.75, 71.45, "okay and yen do you like cats"),
            (20, "student", 71.45, 73.10, "yes i do"),
            (21, "teacher", 73.10, 75.20, "mm why do you like cats"),
            (22, "student", 75.20, 77.90, "because it's cute"),
            (23, "teacher", 77.90, 81.85, "all right very good goodbye yen see you again"),
            (24, "student", 81.85, 83.15, "goodbye teacher"),
        ],
    ),
    "duc_new": (
        "Đức.mp3",
        [
            (1, "teacher", 0.05, 3.15, "hello how are you today"),
            (2, "student", 3.15, 5.85, "i'm fine thank you"),
            (3, "teacher", 5.85, 7.50, "okay what's your name"),
            (4, "student", 7.50, 9.40, "my name is duc"),
            (5, "teacher", 9.40, 11.60, "and what are you wearing today"),
            (6, "student", 11.60, 12.75, "yes"),
            (7, "teacher", 12.75, 14.80, "what are you wearing today"),
            (8, "student", 14.80, 24.25, "i wearing short i wearing black short and green shirt"),
            (9, "teacher", 24.25, 26.35, "what's your favorite food"),
            (10, "student", 26.35, 42.55, "my favorite food my favorite food is orange my favorite food is chicken"),
            (11, "teacher", 42.55, 46.15, "okay and what's your favorite drink"),
            (12, "student", 46.15, 50.90, "my favorite drink is orange juice"),
            (13, "teacher", 50.90, 53.65, "how many people are there in your family"),
            (14, "student", 53.65, 57.40, "there are three people in my family"),
            (15, "teacher", 57.40, 59.60, "mm who are they"),
            (16, "student", 59.60, 65.90, "uh mother my mother my father and me"),
            (17, "teacher", 65.90, 68.30, "okay do you like cats"),
            (18, "student", 68.30, 69.65, "no i don't"),
            (19, "teacher", 69.65, 70.70, "why"),
            (20, "student", 70.70, 73.15, "because it's naughty"),
            (21, "teacher", 73.15, 76.15, "okay that's all goodbye goodbye"),
        ],
    ),
}


def _read_jsonl(path: Path) -> List[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


NEW_CONV_KEYS = {"khoa_new", "kim", "tri", "truc_anh", "yen", "duc_new"}


def build_and_merge() -> None:
    OUT_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    all_records: List[dict] = []
    grouped_for_split: Dict[Tuple[str, str], List[dict]] = defaultdict(list)

    for conv_key, (filename, turns) in CONVERSATIONS.items():
        src_dir = AUDIO_NEW_SRC_DIR if conv_key in NEW_CONV_KEYS else AUDIO_SRC_DIR
        mp3_path = src_dir / filename
        if not mp3_path.is_file():
            raise FileNotFoundError(f"Missing source audio: {mp3_path}")

        waveform, sr = load_audio(str(mp3_path))
        waveform = np.asarray(waveform, dtype=np.float32)
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        total_samples = waveform.shape[0]
        print(f"[{conv_key}] Loaded {mp3_path.name} ({total_samples / sr:.2f}s, {len(turns)} turns)")

        for idx, role, start_sec, end_sec, text in turns:
            s_idx = max(0, int(round(start_sec * sr)))
            e_idx = min(total_samples, int(round(end_sec * sr)))
            clip = waveform[s_idx:e_idx]
            if clip.size == 0:
                raise ValueError(f"Empty clip: {conv_key} #{idx} [{start_sec}, {end_sec}]")

            out_name = f"{conv_key}_{idx:02d}_{role}.wav"
            out_wav = OUT_AUDIO_DIR / out_name
            sf.write(str(out_wav), clip, sr, subtype="PCM_16")
            duration = round(clip.shape[0] / float(sr), 2)

            record = {
                "audio_path": f"whisper_data/{SOURCE_TAG}/audio/{out_name}",
                "text": text.strip().lower(),
                "source": SOURCE_TAG,
                "duration": duration,
            }
            all_records.append(record)
            grouped_for_split[(conv_key, role)].append(record)

    _write_jsonl(OUT_META_PATH, all_records)
    print(f"[OK] Wrote {len(all_records)} clips & metadata -> {OUT_META_PATH}")

    # Deterministic ~95/5 split across speakai_conv (role-balanced)
    rng = random.Random(SEED)
    by_role: Dict[str, List[dict]] = defaultdict(list)
    for key in sorted(grouped_for_split.keys()):
        role = key[1]
        bucket = list(grouped_for_split[key])
        rng.shuffle(bucket)
        by_role[role].extend(bucket)

    val_target = max(1, round(len(all_records) * 0.05))
    role_pools = {r: list(items) for r, items in sorted(by_role.items())}
    for pool in role_pools.values():
        rng.shuffle(pool)

    new_val: List[dict] = []
    new_train: List[dict] = []
    roles = list(role_pools.keys())
    idx_role = 0
    while len(new_val) < val_target and any(role_pools.values()):
        r = roles[idx_role % len(roles)]
        idx_role += 1
        if role_pools[r]:
            new_val.append(role_pools[r].pop())
    for pool in role_pools.values():
        new_train.extend(pool)

    existing_train = [r for r in _read_jsonl(TRAIN_JSONL) if r.get("source") != SOURCE_TAG]
    existing_val = [r for r in _read_jsonl(VAL_JSONL) if r.get("source") != SOURCE_TAG]

    merged_train = existing_train + new_train
    merged_val = existing_val + new_val
    rng_merge = random.Random(SEED)
    rng_merge.shuffle(merged_train)
    rng_merge.shuffle(merged_val)

    _write_jsonl(TRAIN_JSONL, merged_train)
    _write_jsonl(VAL_JSONL, merged_val)

    print(
        f"[OK] Merged train.jsonl: {len(existing_train)} existing + {len(new_train)} {SOURCE_TAG} = {len(merged_train)}"
    )
    print(
        f"[OK] Merged val.jsonl  : {len(existing_val)} existing + {len(new_val)} {SOURCE_TAG} = {len(merged_val)}"
    )


if __name__ == "__main__":
    build_and_merge()
