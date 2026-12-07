from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "documentos"
ART = BASE / "artifacts"
ART.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15

LABEL = "pierde_vida"
GROUP = "partida_id"
KEY = ["partida_id", "turno"]

DIRS_VALID = {"N", "S", "E", "O"}

NUMERIC_COLS = [
    "pacman_x", "pacman_y", "vidas", "puntuacion", "comida_restante",
    "pildoras_restantes", "tiempo_poder", "dist_comida", "dist_pildora",
    "movimientos_validos", "dist_min_registrada", "fantasmas_cercanos",
]

BOOL_COLS = ["poder_activo", LABEL]