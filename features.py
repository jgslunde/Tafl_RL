"""
Network input planes for the Tafl games (tafl.py).

A FeatureSpec says which planes a network gets. The plane order is fixed:

    [attackers, defenders, king] for the current position,
    [attackers, defenders, king] for the previous position, ... (history_length positions in all;
                                                                missing ones are zero planes)
    [current player]                                           (0 = attackers, 1 = defenders)
    [ones, corners, throne]                                    if constant_planes
    [reach_attackers, reach_defenders, reach_king]             if mobility_planes
    [defender_region]                                          if region_plane
    [king_region]                                              if king_region_plane
    [repetition]                                               if repetition_plane

With history_length = 1 and nothing else, this is the classic 4-plane input of the older networks.
Every plane holds only 0 and 1, so the replay buffer can store states as uint8.

The extra planes are computed from the board by the game engine, which is cheap compared with a
network call, and hand the network facts that a small convolutional network finds hard to compute
on its own:
- constant planes tell it where the board ends and where the special squares are (zero padding
  cannot tell an off-board square from an empty one);
- reach planes mark the squares each side can move to this turn (pseudo-legal moves, i.e. without
  the repetition rule), which is the first step of every capture, block and escape threat;
- the defender-region plane marks the squares connected to a defender or the king without
  crossing an attacker (the encirclement rule asks whether this region touches the edge);
- the king-region plane marks the squares the king can walk to through empty squares, which in an
  exit fort is exactly the fort's inside;
- the repetition plane is all ones when one more occurrence of the current position ends the game
  (the board alone cannot show this, as the same board can be a first or a later occurrence).
The corner and throne planes are empty in rule sets without corner squares or throne.
A browser implementation must build the same planes in the same order; see plane_names().
"""

from dataclasses import dataclass, asdict
from typing import List, Optional

import numpy as np
import scipy.ndimage

# Piece codes, the same in all game variants
EMPTY, ATTACKER, DEFENDER, KING = 0, 1, 2, 3

PIECE_PLANE_NAMES = ("attackers", "defenders", "king")


@dataclass
class FeatureSpec:
    """Which input planes a network gets (see the module docstring for the order)."""
    history_length: int = 1
    constant_planes: bool = False
    mobility_planes: bool = False
    region_plane: bool = False
    king_region_plane: bool = False
    repetition_plane: bool = False

    def __post_init__(self):
        if self.history_length < 1:
            raise ValueError("history_length must be at least 1")

    def plane_names(self) -> List[str]:
        """Names of the planes, in input order."""
        names = []
        for t in range(self.history_length):
            names += [f"{piece}_t{t}" for piece in PIECE_PLANE_NAMES]
        names.append("player")
        if self.constant_planes:
            names += ["ones", "corners", "throne"]
        if self.mobility_planes:
            names += ["reach_attackers", "reach_defenders", "reach_king"]
        if self.region_plane:
            names.append("defender_region")
        if self.king_region_plane:
            names.append("king_region")
        if self.repetition_plane:
            names.append("repetition")
        return names

    @property
    def num_planes(self) -> int:
        return len(self.plane_names())

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "FeatureSpec":
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown feature settings: {sorted(unknown)}")
        return cls(**data)


# ---------------------------------------------------------------------------------------------
# Plane computations
# ---------------------------------------------------------------------------------------------

def special_squares(game):
    """Boolean (corner, throne) masks of a game; empty when its rules have no such squares."""
    n = game.board.shape[0]
    corners = np.zeros((n, n), dtype=bool)
    for r, c in game.corners:
        corners[r, c] = True
    throne = np.zeros((n, n), dtype=bool)
    if game.rules.throne:
        throne[game.throne] = True
    return corners, throne


# The constant planes of each board: (size, corners, throne) -> read-only array
_CONSTANT_PLANES = {}


def constant_planes(game) -> np.ndarray:
    """[ones, corners, throne] as float planes (one read-only array, shared by all positions)."""
    key = (game.size, tuple(game.corners), game.rules.throne)
    if key not in _CONSTANT_PLANES:
        corners, throne = special_squares(game)
        planes = np.stack([np.ones_like(corners), corners, throne]).astype(np.float32)
        planes.setflags(write=False)
        _CONSTANT_PLANES[key] = planes
    return _CONSTANT_PLANES[key]


# The bit masks of reach_planes for each board: (size, corners, throne, throne passable) -> masks
_REACH_MASKS = {}
# bytes.translate tables that turn one piece code into the character "1" and every other into "0"
_TO_BITS = {piece: bytes(ord("0") + (code == piece) for code in range(256))
            for piece in (EMPTY, ATTACKER, DEFENDER, KING)}


def reach_planes(game) -> np.ndarray:
    """
    [reach_attackers, reach_defenders, reach_king]: the squares each side can move to this turn,
    ignoring whose turn it is. reach_defenders includes the king's moves. Pieces other than the
    king may not land on the throne or a corner, and pass over the empty throne only where the
    rules allow it; the king may land anywhere empty. This equals the moves of Tafl.get_legal_moves.
    """
    # Bitboards, for speed (about 6 us on 7x7, against 30-50 us with numpy arrays): square
    # r * n + c is bit r * n + c of a Python integer. The attackers, the defenders and the king
    # sit side by side in one integer, in lanes of `width` bits, so that one shift moves all three.
    # Above its n * n squares a lane keeps n spare bits, so that a step off the board lands in the
    # spare bits and not in the next lane; the masks below are zero there and clear such steps.
    n = game.size
    key = (n, tuple(game.corners), game.rules.throne, game.rules.throne_passable)
    if key not in _REACH_MASKS:
        width = -(-(n * n + n) // 8) * 8  # rounded up to whole bytes
        corners, throne = special_squares(game)
        first_column = np.zeros((n, n), dtype=bool)
        first_column[:, 0] = True
        bits = lambda mask: sum(1 << i for i, on in enumerate(mask.ravel()) if on)
        lanes = lambda attackers, defenders, king: attackers | defenders << width | king << 2 * width
        not_first, not_last = bits(~first_column), bits(~first_column[:, ::-1])
        never_land = bits(corners | throne)  # for pieces other than the king
        never_pass = 0 if game.rules.throne_passable else bits(throne)  # the same
        _REACH_MASKS[key] = (width, lanes(not_first, not_first, not_first),
                             lanes(not_last, not_last, not_last),
                             lanes(never_land, never_land, 0), lanes(never_pass, never_pass, 0))
    width, not_first_column, not_last_column, never_land, never_pass = _REACH_MASKS[key]

    # The board has one byte per square; read backwards, square 0 becomes the lowest bit
    board = game.board.tobytes()[::-1]
    bits = lambda piece: int(board.translate(_TO_BITS[piece]), 2)
    empty = bits(EMPTY)
    pieces = bits(ATTACKER) | bits(DEFENDER) << width | bits(KING) << 2 * width
    free = (empty | empty << width | empty << 2 * width) & ~never_pass

    # Slide all pieces one square at a time in each direction until every one is blocked. A step
    # east from the last column wraps to the first column of the next row, which the mask clears
    # (and a step west likewise).
    reach = 0
    for shift, mask in ((1, free & not_first_column), (n, free)):  # east, south
        front = pieces
        while front:
            front = (front << shift) & mask
            reach |= front
    for shift, mask in ((1, free & not_last_column), (n, free)):  # west, north
        front = pieces
        while front:
            front = (front >> shift) & mask
            reach |= front
    reach &= ~never_land
    reach |= (reach >> 2 * width) << width  # the king's moves are defender moves too

    # Back to planes: one character per bit, lowest bit first
    digits = np.frombuffer(format(reach, f"0{3 * width}b").encode()[::-1], dtype=np.uint8)
    return (digits.reshape(3, width)[:, :n * n] - ord("0")).reshape(3, n, n).astype(np.float32)


def defender_region_plane(game) -> np.ndarray:
    """
    Squares connected to a defender or the king through squares that hold no attacker (their own
    squares included). The attackers have encircled the defenders exactly when this region does
    not reach the edge.
    """
    board = game.board
    # Number the connected areas of non-attacker squares (neighbours share a side), then keep the
    # areas that hold a defender or the king (area 0 is the attackers' squares)
    areas, _ = scipy.ndimage.label(board != ATTACKER)
    defender_areas = np.unique(areas[board >= DEFENDER])
    return np.isin(areas, defender_areas[defender_areas > 0]).astype(np.float32)


def king_region_plane(game) -> np.ndarray:
    """
    The king's square and the empty squares connected to it (neighbours share a side): where he can
    go in any number of moves if no other piece moves. In an exit fort this is the fort's inside.
    """
    board = game.board
    areas, _ = scipy.ndimage.label((board == EMPTY) | (board == KING))
    return np.isin(areas, areas[board == KING]).astype(np.float32)


def repetition_plane(game) -> np.ndarray:
    """All ones if one more occurrence of the current position ends the game, else all zeros."""
    occurrences = game.position_history.count(game.position_history[-1])
    return np.full(game.board.shape, occurrences >= game.rules.repetition_count - 1, dtype=np.float32)


class StateHistory:
    """
    The piece planes [attackers, defenders, king] of the last history_length positions, newest
    first, for networks with history planes. Positions before the start of the game are zero planes.
    """

    def __init__(self, history_length: int, board_size: int):
        self.history_length, self.board_size = history_length, board_size
        self.history: List[np.ndarray] = []  # each (3, N, N), newest first

    def push(self, piece_planes: np.ndarray):
        """Add the piece planes of the newest position."""
        self.history = [piece_planes.copy()] + self.history[:self.history_length - 1]

    def get_state_with_history(self, current_player: int) -> np.ndarray:
        """The piece planes of all history positions, then the player plane: (3T + 1, N, N)."""
        n = self.board_size
        state = np.zeros((3 * self.history_length + 1, n, n), dtype=np.float32)
        for t, planes in enumerate(self.history):
            state[3 * t:3 * t + 3] = planes
        state[-1] = current_player
        return state

    def clone(self) -> "StateHistory":
        new_history = StateHistory(self.history_length, self.board_size)
        new_history.history = [planes.copy() for planes in self.history]
        return new_history

    @staticmethod
    def from_game(game, history_length: int) -> "StateHistory":
        """The history of a game, rebuilt from game.position_history (whose entries are
        (board bytes, player to move), the current position last). This gives the same planes as
        pushing every position during play."""
        history = StateHistory(history_length, game.board.shape[0])
        for board_bytes, _ in game.position_history[-history_length:]:  # oldest first; push prepends
            board = np.frombuffer(board_bytes, dtype=game.board.dtype).reshape(game.board.shape)
            history.push(np.stack([board == piece for piece in (ATTACKER, DEFENDER, KING)]).astype(np.float32))
        return history


def build_features(game, spec: FeatureSpec, history: Optional[StateHistory] = None) -> np.ndarray:
    """
    The network input of a position, shape (spec.num_planes, N, N), float32.

    Args:
        game: the position (a tafl.Tafl game)
        spec: which planes to build
        history: a StateHistory whose newest entry is this position, for history_length > 1. If
                 None, the history is rebuilt from game.position_history.
    """
    if spec.history_length > 1:
        if history is None:
            history = StateHistory.from_game(game, spec.history_length)
        planes = [history.get_state_with_history(game.current_player)]
    else:
        planes = [game.get_state()]
    if spec.constant_planes:
        planes.append(constant_planes(game))
    if spec.mobility_planes:
        planes.append(reach_planes(game))
    if spec.region_plane:
        planes.append(defender_region_plane(game)[None])
    if spec.king_region_plane:
        planes.append(king_region_plane(game)[None])
    if spec.repetition_plane:
        planes.append(repetition_plane(game)[None])
    return np.concatenate(planes, axis=0) if len(planes) > 1 else planes[0]
