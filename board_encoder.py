"""Board <-> tensor and move <-> policy-index conversion (AlphaZero style).

Input tensor  : 22 planes of 8x8, always from the point of view of the side to move
                (the board is flipped vertically when Black is to move).
Policy output : 73 move planes x 64 from-squares = 4672 logits, ``index = plane * 64 + from_square``.

Input planes
------------
 0- 5  side-to-move pieces  P N B R Q K
 6-11  opponent pieces      P N B R Q K
12     position has occurred once before   (2-fold)
13     position has occurred twice before  (3-fold)
14-15  side-to-move castling rights  (king side, queen side)
16-17  opponent castling rights      (king side, queen side)
18     en-passant target square
19     half-move clock / 100          (constant plane, stored as 0..255)
20     full-move number / 200         (constant plane, stored as 0..255)
21     1 if White is to move          (constant plane)

Move planes (73)
----------------
  0-55  "queen moves": 8 directions x 7 distances  (also king moves, castling, queen promotions)
 56-63  knight moves
 64-72  under-promotions: 3 capture/forward directions x (knight, bishop, rook)
"""
from __future__ import annotations

from typing import List, Tuple

import chess
import numpy as np

NUM_PLANES = 22
NUM_MOVE_PLANES = 73
POLICY_SIZE = 64 * NUM_MOVE_PLANES  # 4672
SCALAR_PLANES = (19, 20)            # stored quantised to 0..255
NUM_BINARY_PLANES = 19              # planes 0..18 are strictly 0/1
PACKED_SIZE = NUM_BINARY_PLANES * 64 // 8 + 3  # 152 bytes of bits + 3 constant planes = 155

_PIECES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
_PIECE_VALUE = {chess.PAWN: 1.0, chess.KNIGHT: 3.0, chess.BISHOP: 3.25, chess.ROOK: 5.0, chess.QUEEN: 9.0, chess.KING: 0.0}

# ----------------------------------------------------------------------------- move tables
_QUEEN_DIRS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]  # (d_file, d_rank)
_KNIGHT_DELTAS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
_UNDERPROMO = (chess.KNIGHT, chess.BISHOP, chess.ROOK)


def _build_plane_table() -> List[List[int]]:
    table = [[-1] * 64 for _ in range(64)]
    for frm in range(64):
        ff, fr = frm & 7, frm >> 3
        for d, (dx, dy) in enumerate(_QUEEN_DIRS):
            for dist in range(1, 8):
                tf, tr = ff + dx * dist, fr + dy * dist
                if 0 <= tf < 8 and 0 <= tr < 8:
                    table[frm][tr * 8 + tf] = d * 7 + (dist - 1)
        for k, (dx, dy) in enumerate(_KNIGHT_DELTAS):
            tf, tr = ff + dx, fr + dy
            if 0 <= tf < 8 and 0 <= tr < 8:
                table[frm][tr * 8 + tf] = 56 + k
    return table


_PLANE = _build_plane_table()
_UNDER = {(dx, p): 64 + (dx + 1) * 3 + i for dx in (-1, 0, 1) for i, p in enumerate(_UNDERPROMO)}


def move_to_index(move: chess.Move, flip: bool) -> int:
    """Policy index of a move. ``flip`` must be True when Black is to move."""
    frm, to = move.from_square, move.to_square
    if flip:
        frm ^= 56
        to ^= 56
    promo = move.promotion
    if promo is not None and promo != chess.QUEEN:
        plane = _UNDER[((to & 7) - (frm & 7), promo)]
    else:
        plane = _PLANE[frm][to]
    return plane * 64 + frm


def legal_moves_with_indices(board: chess.Board) -> Tuple[List[chess.Move], np.ndarray]:
    flip = board.turn == chess.BLACK
    moves = list(board.legal_moves)
    idx = np.fromiter((move_to_index(m, flip) for m in moves), dtype=np.int64, count=len(moves))
    return moves, idx


def index_to_move(board: chess.Board, index: int) -> chess.Move | None:
    """Inverse mapping (searches the legal moves; returns None if the index is not a legal move)."""
    flip = board.turn == chess.BLACK
    for m in board.legal_moves:
        if move_to_index(m, flip) == index:
            return m
    return None


# ----------------------------------------------------------------------------- board planes
def _bb_to_plane(mask: int, flip: bool) -> np.ndarray:
    arr = np.unpackbits(np.frombuffer(mask.to_bytes(8, "little"), dtype=np.uint8), bitorder="little").reshape(8, 8)
    return arr[::-1] if flip else arr


def encode_board(board: chess.Board) -> np.ndarray:
    """Return a ``(22, 8, 8)`` uint8 array (see module docstring). Use :func:`planes_to_float` for the NN."""
    out = np.zeros((NUM_PLANES, 8, 8), dtype=np.uint8)
    us = board.turn
    them = not us
    flip = us == chess.BLACK
    for i, pt in enumerate(_PIECES):
        out[i] = _bb_to_plane(board.pieces_mask(pt, us), flip)
        out[6 + i] = _bb_to_plane(board.pieces_mask(pt, them), flip)
    if board.is_repetition(2):
        out[12] = 1
        if board.is_repetition(3):
            out[13] = 1
    out[14] = board.has_kingside_castling_rights(us)
    out[15] = board.has_queenside_castling_rights(us)
    out[16] = board.has_kingside_castling_rights(them)
    out[17] = board.has_queenside_castling_rights(them)
    if board.ep_square is not None:
        sq = board.ep_square ^ 56 if flip else board.ep_square
        out[18, sq >> 3, sq & 7] = 1
    out[19] = min(board.halfmove_clock, 100) * 255 // 100
    out[20] = min(board.fullmove_number, 200) * 255 // 200
    out[21] = 1 if us == chess.WHITE else 0
    return out


def planes_to_float(planes: np.ndarray) -> np.ndarray:
    """uint8 planes ``(..., 22, 8, 8)`` -> float32 network input (scalar planes scaled to [0, 1])."""
    x = planes.astype(np.float32)
    for p in SCALAR_PLANES:
        x[..., p, :, :] /= 255.0
    return x


def pack_planes(planes: np.ndarray) -> np.ndarray:
    """``(N, 22, 8, 8)`` uint8 -> ``(N, 155)`` uint8 (bit-packed; ~9x smaller replay buffer)."""
    n = planes.shape[0]
    bits = np.packbits(planes[:, :NUM_BINARY_PLANES].reshape(n, -1), axis=1)
    scalars = planes[:, NUM_BINARY_PLANES:, 0, 0]
    return np.concatenate([bits, scalars], axis=1)


def unpack_planes(packed: np.ndarray) -> np.ndarray:
    n = packed.shape[0]
    nbytes = NUM_BINARY_PLANES * 64 // 8
    bits = np.unpackbits(packed[:, :nbytes], axis=1).reshape(n, NUM_BINARY_PLANES, 8, 8)
    out = np.empty((n, NUM_PLANES, 8, 8), dtype=np.uint8)
    out[:, :NUM_BINARY_PLANES] = bits
    out[:, NUM_BINARY_PLANES:] = packed[:, nbytes:, None, None]
    return out


# ----------------------------------------------------------------------------- misc helpers
def material_balance(board: chess.Board, color: chess.Color | None = None) -> float:
    """Material difference in pawns from ``color``'s point of view (default: side to move)."""
    color = board.turn if color is None else color
    total = 0.0
    for pt in _PIECES[:5]:
        total += _PIECE_VALUE[pt] * (
            chess.popcount(board.pieces_mask(pt, color)) - chess.popcount(board.pieces_mask(pt, not color))
        )
    return total
