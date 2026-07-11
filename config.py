TICKS: int = 12  # per quarternote
NUM_BARS: int = 4  # 1 bar prompt 3 bars generation
NUM_BEATS: int = 4  # only 4/4 bars
MAX_NOTE_DURATION: int = 8  # double whole note
NUM_STRINGS: int = 6  # regular guitar ;)
SEQUENCE_LENGTH: int = 1024  # Includes most patterns of the dataset
MODEL_TYPE: str = "gpt-nano"
CONDITIONING_SIZE: int = 2 + 4 + 6  # mod2 + mod4 + texture distance
MODULO_COND_SIZE: int = 2 + 4
EMBEDDING_SIZE: int = 48  # Just copying gpt-nano
DIAG_MATRIX_SIZE: int = (
    (6 + 1) * 4 * 8
)  # 6 strings + 1 coeff for new diagram, 8 eighth notes, 4 bars
MAX_GENERATION: int = 2048
BAR_TOKEN: int = 9
REST_TOKEN: int = 0
PAD_TOKEN_STR: str = "<PAD>"
END_TOKEN_STR: str = "<end>"
MAX_ONSET_TOKEN: int = 154
MIN_ONSET_TOKEN: int = 107
RANDOM_SEED: int = 2222
