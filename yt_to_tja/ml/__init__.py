"""Machine learning pipeline for beat-aligned Audio-to-TJA chart generation."""

from __future__ import annotations

TICKS_PER_BEAT = 12  # 48 ticks per 4/4 measure (losslessly handles 16ths + 12th/24th triplets)

# Token vocabulary for per-tick autoregressive chart generation:
# 0: empty, 1: Don, 2: Ka, 3: Big Don, 4: Big Ka,
# 5: Roll start, 6: Big roll start, 7: Balloon start,
# 8: Roll/balloon end, 9: Roll/balloon continuation (mapped back to '0' in .tja)
TOK_EMPTY = 0
TOK_DON = 1
TOK_KA = 2
TOK_BIG_DON = 3
TOK_BIG_KA = 4
TOK_ROLL_START = 5
TOK_BIG_ROLL_START = 6
TOK_BALLOON_START = 7
TOK_ROLL_END = 8
TOK_ROLL_CONT = 9
TOK_BOS = 10  # Start-of-sequence input token for autoregressive decoder

NUM_NOTE_CLASSES = 10  # Output classes 0..9
VOCAB_SIZE = 11        # Input embedding size 0..10 (includes BOS)

COURSE_TO_ID = {
    "Easy": 0,
    "Normal": 1,
    "Hard": 2,
    "Oni": 3,
    "Edit": 4,
}
ID_TO_COURSE = {v: k for k, v in COURSE_TO_ID.items()}

GENRE_TO_ID = {
    "Pop": 0,
    "Anime": 1,
    "Vocaloid": 2,
    "Children and Folk": 3,
    "Variety": 4,
    "Classical": 5,
    "Game Music": 6,
    "Namco Original": 7,
    "Unknown": 8,
}
NUM_COURSES = len(COURSE_TO_ID)
NUM_GENRES = len(GENRE_TO_ID)
MAX_LEVEL = 10

BASE_AUDIO_FEAT_DIM = 196  # 3x48 multi-scale log-Mel + 48 onset flux + 4 band/RMS energy summaries (0..195)
STEM_FEAT_DIM = 16         # 4-stem Demucs (drums/bass/other/vocals) RMS + flux + chorus contrast + percussion/mix cues (196..211)
AUDIO_FEAT_DIM = BASE_AUDIO_FEAT_DIM + STEM_FEAT_DIM  # 212 total channels (v3); v1/v2 checkpoints slice [:196]
