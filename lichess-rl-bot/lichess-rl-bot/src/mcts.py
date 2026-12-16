"""Neural-network guided Monte Carlo Tree Search (PUCT, AlphaZero style).

* Leaves are collected in small batches (virtual loss) so the network is called on ``batch_size`` positions at once.
* Nodes do not store boards: a single board is pushed/popped while descending, so memory stays tiny and
  repetition / 50-move detection always sees the real game history.
* Value convention: ``Node.value_sum / Node.visits`` is the value from the point of view of the player TO MOVE at
  that node; a parent therefore scores a child with ``-child.q``.
* Each ``MCTS`` instance (and every board it copies) is owned by one thread; the only shared object is the
  evaluator, which is internally locked.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Protocol, Tuple

import chess
import numpy as np

from .board_encoder import POLICY_SIZE, encode_board, legal_moves_with_indices
from .config import MCTSCfg


class Evaluator(Protocol):
    def evaluate(self, planes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """planes uint8 (B,22,8,8) -> (policy logits (B,4672), values (B,) in [-1, 1] for the side to move)."""


class MaterialEvaluator:
    """Network-free evaluator (uniform priors + squashed material balance) used to bootstrap a fresh network."""

    WEIGHTS = np.array([1.0, 3.0, 3.25, 5.0, 9.0, 0.0], dtype=np.float32)

    def __init__(self, scale: float = 4.0):
        self.scale = scale

    def evaluate(self, planes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        counts = planes[:, :12].astype(np.float32).sum(axis=(2, 3))
        diff = counts[:, :6] @ self.WEIGHTS - counts[:, 6:12] @ self.WEIGHTS
        return np.zeros((planes.shape[0], POLICY_SIZE), dtype=np.float32), np.tanh(diff / self.scale)


class Node:
    __slots__ = ("prior", "pidx", "visits", "value_sum", "children", "expanded", "pending", "terminal")

    def __init__(self, prior: float, pidx: int):
        self.prior = prior
        self.pidx = pidx
        self.visits = 0
        self.value_sum = 0.0
        self.children: Dict[chess.Move, "Node"] = {}
        self.expanded = False
        self.pending = False
        self.terminal: Optional[float] = None


@dataclass
class SearchResult:
    moves: List[chess.Move]
    pidx: np.ndarray
    visits: np.ndarray
    priors: np.ndarray
    root_value: float
    simulations: int
    elapsed: float

    def best_move(self) -> chess.Move:
        return self.moves[int(np.lexsort((self.priors, self.visits))[-1])]

    def sample_move(self, temperature: float, rng: np.random.Generator) -> chess.Move:
        if temperature <= 0.05 or len(self.moves) == 1:
            return self.best_move()
        p = np.power(self.visits, 1.0 / temperature)
        p /= p.sum()
        return self.moves[int(rng.choice(len(self.moves), p=p))]

    def policy_target(self, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Sparse visit distribution: (policy indices int16 [k], probabilities float16 [k]), zero padded."""
        order = np.argsort(-self.visits, kind="stable")[:top_k]
        v = self.visits[order]
        v = v / v.sum()
        idx = np.zeros(top_k, dtype=np.int16)
        val = np.zeros(top_k, dtype=np.float16)
        idx[: len(order)] = self.pidx[order]
        val[: len(order)] = v
        return idx, val


class MCTS:
    def __init__(self, evaluator: Evaluator, cfg: MCTSCfg, rng: Optional[np.random.Generator] = None):
        self.evaluator = evaluator
        self.cfg = cfg
        self.rng = rng if rng is not None else np.random.default_rng()
        self._tree_moves: Optional[List[chess.Move]] = None
        self._tree_root: Optional[Node] = None

    def reset(self) -> None:
        self._tree_moves = None
        self._tree_root = None

    # ------------------------------------------------------------------ public API
    def search(
        self,
        board: chess.Board,
        num_simulations: Optional[int] = None,
        time_limit: Optional[float] = None,
        add_noise: bool = False,
        reuse_tree: bool = False,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> SearchResult:
        t0 = time.perf_counter()
        target = int(num_simulations or self.cfg.simulations)
        root_board = board.copy()  # keeps the move stack => repetition detection stays correct
        root = self._reusable_root(root_board) if reuse_tree else None
        if root is None:
            root = Node(1.0, -1)
            self._expand_root(root, root_board)
        if add_noise:
            self._add_dirichlet_noise(root)

        done = 0
        if len(root.children) > 1:  # a forced move needs no search
            while done < target:
                if should_stop is not None and should_stop():
                    break
                if time_limit is not None and done > 0 and time.perf_counter() - t0 >= time_limit:
                    break
                done += self._run_batch(root, root_board, min(self.cfg.batch_size, target - done))

        if reuse_tree:
            self._tree_moves = list(root_board.move_stack)
            self._tree_root = root
        items = list(root.children.items())
        visits = np.array([c.visits for _, c in items], dtype=np.float64)
        priors = np.array([c.prior for _, c in items], dtype=np.float64)
        if visits.sum() <= 0:
            visits = priors.copy() if priors.sum() > 0 else np.ones(len(items))
        return SearchResult(
            moves=[m for m, _ in items],
            pidx=np.array([c.pidx for _, c in items], dtype=np.int64),
            visits=visits,
            priors=priors,
            root_value=root.value_sum / max(root.visits, 1),
            simulations=done,
            elapsed=time.perf_counter() - t0,
        )

    # ------------------------------------------------------------------ tree reuse
    def _reusable_root(self, board: chess.Board) -> Optional[Node]:
        old, root = self._tree_moves, self._tree_root
        if old is None or root is None:
            return None
        new = list(board.move_stack)
        n = len(old)
        if len(new) < n or len(new) - n > 3 or new[:n] != old:
            return None
        node = root
        for mv in new[n:]:
            node = node.children.get(mv)
            if node is None:
                return None
        return node if node.expanded and node.children and node.terminal is None else None

    # ------------------------------------------------------------------ expansion helpers
    def _expand_root(self, root: Node, board: chess.Board) -> None:
        moves, pidx = legal_moves_with_indices(board)
        if not moves:
            raise ValueError("MCTS.search called on a position without legal moves")
        logits, values = self.evaluator.evaluate(encode_board(board)[None])
        self._expand(root, moves, pidx, logits[0])
        root.visits = 1
        root.value_sum = float(values[0])

    def _expand(self, node: Node, moves: List[chess.Move], pidx: np.ndarray, logits: np.ndarray) -> None:
        z = logits[pidx].astype(np.float64)
        if self.cfg.policy_temperature != 1.0:
            z /= self.cfg.policy_temperature
        z -= z.max()
        np.exp(z, out=z)
        z /= z.sum()
        children = node.children
        for m, i, p in zip(moves, pidx.tolist(), z.tolist()):
            children[m] = Node(p, i)
        node.expanded = True

    def _add_dirichlet_noise(self, root: Node) -> None:
        kids = list(root.children.values())
        noise = self.rng.dirichlet([self.cfg.dirichlet_alpha] * len(kids))
        eps = self.cfg.dirichlet_eps
        for child, n in zip(kids, noise):
            child.prior = (1.0 - eps) * child.prior + eps * float(n)

    # ------------------------------------------------------------------ simulation
    def _select_child(self, node: Node, is_root: bool) -> Tuple[chess.Move, Node]:
        sqrt_n = math.sqrt(max(node.visits, 1))
        parent_q = node.value_sum / node.visits if node.visits > 0 else 0.0
        fpu_q = parent_q - (self.cfg.fpu_reduction_root if is_root else self.cfg.fpu_reduction)
        c = self.cfg.c_puct
        best_score = -1e18
        best: Tuple[chess.Move, Node] | None = None
        for move, child in node.children.items():
            q = -child.value_sum / child.visits if child.visits > 0 else fpu_q
            score = q + c * child.prior * sqrt_n / (1 + child.visits)
            if score > best_score:
                best_score, best = score, (move, child)
        assert best is not None
        return best

    @staticmethod
    def _terminal_value(board: chess.Board, moves: List[chess.Move]) -> Optional[float]:
        if not moves:
            return -1.0 if board.is_check() else 0.0
        if board.is_insufficient_material() or board.halfmove_clock >= 100 or board.is_repetition(2):
            return 0.0
        return None

    @staticmethod
    def _backup(path: List[Node], value: float, virtual: bool) -> None:
        for node in reversed(path):
            if virtual:  # replace the virtual loss (+1 visit, +1 value) by the real value
                node.value_sum += value - 1.0
            else:
                node.visits += 1
                node.value_sum += value
            value = -value

    @staticmethod
    def _apply_virtual_loss(path: List[Node]) -> None:
        for node in path:
            node.visits += 1
            node.value_sum += 1.0

    @staticmethod
    def _revert_virtual_loss(path: List[Node]) -> None:
        for node in path:
            node.visits -= 1
            node.value_sum -= 1.0

    def _run_batch(self, root: Node, board: chess.Board, n: int) -> int:
        leaves: List[Tuple[Node, List[Node], List[chess.Move], np.ndarray, np.ndarray]] = []
        sims = 0
        for _ in range(n):
            node, path, depth = root, [root], 0
            while node.expanded and node.terminal is None:
                move, child = self._select_child(node, node is root)
                board.push(move)
                depth += 1
                path.append(child)
                node = child
            try:
                if node.terminal is not None:
                    self._backup(path, node.terminal, virtual=False)
                    sims += 1
                    continue
                if node.pending:  # same leaf already queued in this batch -> evaluate what we have first
                    break
                moves, pidx = legal_moves_with_indices(board)
                tv = self._terminal_value(board, moves)
                if tv is not None:
                    node.terminal = tv
                    self._backup(path, tv, virtual=False)
                    sims += 1
                    continue
                node.pending = True
                self._apply_virtual_loss(path)
                leaves.append((node, path, moves, pidx, encode_board(board)))
                sims += 1
            finally:
                for _ in range(depth):
                    board.pop()

        if leaves:
            try:
                logits, values = self.evaluator.evaluate(np.stack([lf[4] for lf in leaves]))
            except BaseException:
                for node, path, *_ in leaves:
                    node.pending = False
                    self._revert_virtual_loss(path)
                raise
            for i, (node, path, moves, pidx, _) in enumerate(leaves):
                self._expand(node, moves, pidx, logits[i])
                node.pending = False
                self._backup(path, float(values[i]), virtual=True)
        return sims
