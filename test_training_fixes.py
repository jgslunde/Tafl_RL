"""
Tests for the training-pipeline fixes:
1. Symmetry augmentation: every augmented policy target matches its augmented board.
2. StateHistory.from_game rebuilds the same history planes as tracking them move by move.
3. MCTS._evaluate (softmax over legal moves) equals the masked softmax over all moves.
4. play_game plays under the given rule set (here: defenders first).
5. FPU: an unvisited child is valued at the parent's value, seen from the player to move.
6. History planes: the network input during search has the same layout as the training states.
7. One MCTS simulation gives a finite policy (the network priors).
8. select_move and select_move_with_stats use the temperature value, and a time limit works.
9. play_game counts a win on the last allowed ply as a win.
10. An unarmed king neither captures nor helps to capture.
11. Random rollouts return the result for the player to move at the start of the rollout.
12. load_state_dict_compatible keeps the player plane when the history length differs.
13. SimulationBalancer: min_win_rate 0.5 reproduces the earlier rule; a band [m, 1-m] only pushes
    outside it, drifts back to an equal split inside it, and counts draws as half a win.
14. The replay buffer's symmetry tables equal augment_sample; the ring buffer keeps the newest data.
15. train_network: clear error for a too small buffer; small buffers, empty validation sets and
    draws work.
16. Temperature 0.001 gives finite probabilities, and a search puts the network into eval mode.
    (Also: self-play gives each position the game's ending and its plies left.)
17. 9x9 and 11x11 networks with history planes search their games.
18. The cached legal moves equal freshly generated ones.
19. Checkpoints are written atomically, hold all settings and return their training history.
20. The GUI takes the rule set, search settings and move limit from a checkpoint.
21. Self-play plays a winning move without a search only with win_in_one_shortcut.
22. Forced playouts force root visits; policy target pruning removes forced visits that did not
    prove their move good.
23. search_value_weight blends the search value of each position into its value target.

Run with: python test_training_fixes.py (exit code 1 if a test fails)
"""

import math
import os
import signal
import sys
from dataclasses import replace

import numpy as np
import torch

import agent as agent_module
from agent import Agent, RandomAgent, play_game
from features import FeatureSpec, StateHistory
from mcts import MCTS, MCTSNode, RandomRolloutMCTS
from network_config import NetworkConfig
from tafl import ATTACKER, DEFENDER, EMPTY, ENDINGS, KING, RULESETS, Tafl, move_index, policy_size
from tafl_network import TaflNet, move_index_tables
from train import (augment_sample, symmetry_permutations, ReplayBuffer, SimulationBalancer,
                   TrainingConfig, generate_self_play_data, train_network, save_checkpoint,
                   load_checkpoint, LOSS_KEYS, _play_self_play_game_worker, _stop_self_play,
                   evaluate_vs_earlier, fit_elo_curve)

# Brandubh without the throne and with a king captured by two attackers everywhere: the positions
# of the tests below were written for these rules
SIMPLE_7X7 = replace(RULESETS["brandubh_2"], name="simple_7x7", throne=False, king_capture="weak",
                     encirclement=False)


def small_network(board_size: int, history_length: int = 1) -> TaflNet:
    """A tiny untrained network (one res block of 8 channels)."""
    return TaflNet(NetworkConfig(channels=8, blocks=["res"],
                                 features=FeatureSpec(history_length=history_length)), board_size)


def random_position(rules, rng, max_plies=14):
    """Play a random number of random moves and return a non-finished game."""
    while True:
        game = Tafl(rules)
        for _ in range(rng.integers(1, max_plies)):
            moves = game.get_legal_moves()
            game.make_move(moves[rng.integers(len(moves))])
            if game.game_over:
                break
        if not game.game_over:
            return game


def set_position(game, pieces: dict, player: int):
    """Put `pieces` ({(row, col): piece}) on an empty board with `player` to move; returns the game."""
    game.board[:] = EMPTY
    for (r, c), piece in pieces.items():
        game.board[r, c] = piece
    game.current_player = player
    game.position_history = [game._position_key()]
    return game


def test_augmentation_consistent():
    """Each of the 8 symmetries must put policy mass only on moves that are legal-looking on its board."""
    rng = np.random.default_rng(0)
    for rules in (RULESETS["brandubh_2"], RULESETS["sami_tablut"]):
        n = rules.board_size
        to_square, _ = move_index_tables(n)
        for _ in range(20):
            game = random_position(rules, rng)
            state, player, legal = game.get_state(), game.current_player, game.get_legal_moves()
            policy = np.zeros(policy_size(n), dtype=np.float32)
            for move in legal:
                policy[move_index(move, n)] = 1.0 / len(legal)
            augmented = augment_sample(state, policy, 0.5, board_size=n)
            assert len(augmented) == 8
            for aug_state, aug_policy, aug_value in augmented:
                assert aug_value == 0.5 and np.isclose(aug_policy.sum(), 1.0)
                for idx in np.nonzero(aug_policy)[0]:
                    (fr, fc), (tr, tc) = divmod(idx // (4 * (n - 1)), n), divmod(to_square[idx], n)
                    # Plane 0 = attackers; planes 1 + 2 = defenders and king
                    own_piece = aug_state[0, fr, fc] if player == 0 else aug_state[1, fr, fc] + aug_state[2, fr, fc]
                    assert own_piece > 0, f"{rules.name}: move {idx} does not start on own piece"
                    assert aug_state[0:3, tr, tc].sum() == 0, f"{rules.name}: move {idx} ends on a piece"
    print("  augmentation: all 8 symmetries consistent on 7x7 and 9x9")
    return True


def test_from_game_matches_tracked_history():
    """from_game must give the same planes as pushing piece planes after every move (as in self-play)."""
    rng = np.random.default_rng(1)
    for history_length in (1, 4):
        game = Tafl("brandubh_2")
        tracked = StateHistory(history_length=history_length, board_size=7)
        tracked.push(game.get_piece_planes())
        for _ in range(30):
            rebuilt = StateHistory.from_game(game, history_length)
            expected = tracked.get_state_with_history(game.current_player)
            assert np.array_equal(rebuilt.get_state_with_history(game.current_player), expected)
            moves = game.get_legal_moves()
            game.make_move(moves[rng.integers(len(moves))])
            if game.game_over:
                break
            tracked.push(game.get_piece_planes())
    print("  from_game: rebuilt history equals tracked history")
    return True


def test_evaluate_matches_masked_softmax():
    """Softmax over legal moves must equal the masked softmax over all moves, restricted to legal moves."""
    torch.manual_seed(0)
    rng = np.random.default_rng(2)
    network = small_network(7).eval()
    mcts = MCTS(network, num_simulations=10)
    for _ in range(10):
        game = random_position("brandubh_2", rng)
        legal = game.get_legal_moves()
        probs, value = mcts._evaluate(game, legal)
        with torch.inference_mode():
            logits = network(torch.from_numpy(game.get_state()).unsqueeze(0))[0]
        logits = logits.numpy()[0]
        mask = np.zeros(policy_size(7), dtype=np.float32)
        mask[[move_index(m, 7) for m in legal]] = 1.0
        masked = MCTS._softmax(logits * mask + (1 - mask) * (-1e8))[[move_index(m, 7) for m in legal]]
        assert np.allclose(probs, masked, atol=1e-6) and np.isclose(probs.sum(), 1.0)
    print("  _evaluate: legal-move softmax equals masked softmax")
    return True


class Scripted:
    """An agent that plays given moves and records the rule set and player of every call."""

    def __init__(self, moves=None):
        self.moves, self.calls = list(moves or []), []

    def select_move(self, game, temperature=0.0):
        self.calls.append((game.rules.name, game.current_player))
        return self.moves.pop(0) if self.moves else game.get_legal_moves()[0]


def test_play_game_uses_rules():
    """play_game must play under the given rule set: in Sami Tablut with defenders first, the
    defenders' agent moves first."""
    attackers, defenders = Scripted(), Scripted()
    play_game(attackers, defenders, "sami_tablut", display=False, max_moves=3)
    assert defenders.calls[0] == ("sami_tablut", 1) and len(defenders.calls) == 2
    print("  play_game: game played under the given rule set")
    return True


def test_fpu_uses_parent_value():
    """An unvisited child must be valued at parent value + fpu_reduction (the sign used to be flipped)."""
    game = Tafl("brandubh_2")
    for parent_q, expect_unvisited in [(+0.8, True), (-0.8, False)]:
        root = MCTSNode(game.clone())
        root.expand(np.ones(len(game.get_legal_moves())))
        visited_move = next(iter(root.children))
        # The visited child is worth 0.5 less than the parent (seen from the player to move) when the
        # parent is winning, and 0.5 more when it is losing
        child_q = parent_q - 0.5 if parent_q > 0 else parent_q + 0.5
        child = root.children[visited_move]
        child.visit_count, child.total_value, child.mean_value = 1, -child_q, -child_q
        root.visit_count, root.total_value, root.mean_value = 2, 2 * parent_q, parent_q
        move, _ = root.select_child(c_puct=0.01, fpu_reduction=0.0)
        assert (move != visited_move) == expect_unvisited, f"parent Q {parent_q}: wrong child chosen"
    print("  FPU: unvisited children use the parent's value")
    return True


def test_root_fpu_reduction():
    """The search uses root_fpu_reduction at the root and fpu_reduction below it; without
    root_fpu_reduction both are fpu_reduction."""
    used = []  # (is the root, FPU reduction) of every selection step
    original_select = MCTSNode.select_child

    def recording_select(self, c_puct, fpu_reduction, **kwargs):
        used.append((self.parent is None, fpu_reduction))
        return original_select(self, c_puct, fpu_reduction, **kwargs)

    MCTSNode.select_child = recording_select
    try:
        for root_fpu, expected_root in [(0.0, 0.0), (None, -0.3)]:
            used.clear()
            mcts = MCTS(small_network(7), num_simulations=30, fpu_reduction=-0.3,
                        root_fpu_reduction=root_fpu)
            mcts.search(Tafl("brandubh_2"))
            assert {fpu for is_root, fpu in used if is_root} == {expected_root}
            assert {fpu for is_root, fpu in used if not is_root} == {-0.3}
    finally:
        MCTSNode.select_child = original_select
    print("  FPU: root_fpu_reduction at the root, fpu_reduction below")
    return True


def test_forced_playouts():
    """Forced playouts: a root child below sqrt(2 * prior * N) visits is chosen before a better
    one. Pruning removes a child that only had its forced visits, and takes at most the forced
    visits from a good child. In a real search every root child reaches its forced visits."""
    game = Tafl("brandubh_2")
    n_moves = len(game.get_legal_moves())

    def root_with(priors, stats):
        """A root with the given priors and (visits, value for the player at the root) per child."""
        root = MCTSNode(game.clone())
        root.expand(np.array(priors))
        children = list(root.children.values())
        for child, (visits, q) in zip(children, stats):
            child.visit_count, child.mean_value = visits, -q  # mean_value is seen from the child
        root.visit_count = 1 + sum(child.visit_count for child in children)
        return root, children

    # Selection: child 0 is clearly best; child 1 has 2 visits, below its forced sqrt(2 P N) >= 2.2
    root, children = root_with(np.ones(n_moves), [(50, 0.5), (2, -0.5)] + [(3, -0.5)] * (n_moves - 2))
    root.visit_count = 100
    assert root.select_child(1.5, 0.0)[1] is children[0]
    assert root.select_child(1.5, 0.0, forced_playouts=True)[1] is children[1]

    # Pruning: child 0 is the most visited; child 1 (4 visits, a bad value) had only its forced
    # visits and is dropped; child 2 (30 visits, nearly as good as child 0) loses its forced visits
    priors = [0.3, 0.1, 0.1] + [0.5 / (n_moves - 3)] * (n_moves - 3)
    root, children = root_with(priors, [(50, 0.5), (4, -0.5), (30, 0.45)])
    mcts = MCTS(small_network(7), c_puct=1.5, forced_playouts=True)
    shares = mcts._pruned_visit_distribution(root)
    moves = list(root.children)
    # Child 2's score stays below child 0's down to about 9.5 visits, so all its forced visits go
    kept = 30 - math.sqrt(2 * 0.1 * root.visit_count)
    assert shares[moves[1]] == 0 and abs(shares[moves[2]] - kept / (50 + kept)) < 1e-9
    assert abs(sum(shares.values()) - 1) < 1e-9

    # A real search with root noise: every root child gets its forced visits (the floor is checked
    # against N one simulation earlier, as the floor rises with N)
    np.random.seed(1)
    mcts = MCTS(small_network(7), num_simulations=300, add_dirichlet_noise=True, forced_playouts=True)
    shares = mcts.search(game)
    n = mcts.root.visit_count
    assert all(c.visit_count >= math.sqrt(2 * c.prior * (n - 1)) - 1e-9 for c in mcts.root.children.values())
    # Pruning only removes visits, and never from the most visited child
    visits = {m: c.visit_count for m, c in mcts.root.children.items()}
    best = max(visits, key=visits.get)
    scale = visits[best] / shares[best]  # pruned visits per unit of share
    assert all(shares[m] * scale <= v + 1e-9 for m, v in visits.items())
    assert abs(sum(shares.values()) - 1) < 1e-9
    print("  forced playouts: forced root visits, pruned policy target")
    return True


def test_search_reuses_kept_root():
    """A search from a kept root keeps its subtree, runs only the missing simulations, and adds
    noise to the kept root's priors; a root for another position is refused."""
    game = Tafl("brandubh_2")
    mcts = MCTS(small_network(7), num_simulations=60)
    calls = []
    original_evaluate = mcts._evaluate
    mcts._evaluate = lambda *args: calls.append(1) or original_evaluate(*args)
    visits = mcts.search(game)
    move = max(visits, key=visits.get)
    kept = mcts.root.children[move]
    kept.parent = None
    kept_visits, priors = kept.visit_count, {m: c.prior for m, c in kept.children.items()}
    assert kept_visits > 1
    calls.clear()
    np.random.seed(0)
    mcts.add_dirichlet_noise = True
    try:
        mcts.search(game, root=kept)
        raise AssertionError("a kept root for another position was accepted")
    except AssertionError as error:
        assert "another position" in str(error)
    game.make_move(move)
    mcts.search(game, root=kept)
    assert mcts.root is kept and kept.visit_count == 60 and 0 < len(calls) <= 60 - kept_visits
    assert any(abs(c.prior - priors[m]) > 1e-6 for m, c in kept.children.items()), "no noise"
    assert abs(sum(c.prior for c in kept.children.values()) - 1) < 1e-6
    print("  tree reuse: kept subtree, only the missing simulations, noise on the kept root")
    return True


def test_search_input_matches_training_state():
    """During search the network must see [current, previous, ...], like the stored training states."""

    class RecordingNet(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net, self.inputs = net, []

        def forward(self, x):
            self.inputs.append(x[0].numpy().copy())
            return self.net(x)

    torch.manual_seed(0)
    rng = np.random.default_rng(3)
    history_length = 3
    game = Tafl("brandubh_2")
    history = StateHistory(history_length, 7)
    history.push(game.get_piece_planes())
    for _ in range(3):  # track the history as self-play does
        game.make_move(game.get_legal_moves()[rng.integers(5)])
        history.push(game.get_piece_planes())
    train_state = history.get_state_with_history(game.current_player)

    for state_history in (history, None):  # self-play path, and the from_game path (Agent, play.py)
        net = RecordingNet(small_network(7, history_length).eval())
        MCTS(net, num_simulations=4, history_length=history_length).search(game, state_history=state_history)
        assert np.array_equal(net.inputs[0], train_state), "root input differs from the training state"
        # First child: its own planes, then the root's planes, then the one before
        assert np.array_equal(net.inputs[1][3:9], train_state[0:6]), "child input has the wrong history"
        assert not np.array_equal(net.inputs[1][0:3], net.inputs[1][3:6]), "child position appears twice"
    print("  history planes: search input matches the training layout")
    return True


def test_single_simulation_policy_is_finite():
    """With one simulation no child is visited; the visit distribution must fall back to the priors."""
    mcts = MCTS(small_network(7).eval(), num_simulations=1)
    probs = np.array(list(mcts.search(Tafl("brandubh_2")).values()))
    assert np.all(np.isfinite(probs)) and np.isclose(probs.sum(), 1.0)
    print("  one simulation: finite policy")
    return True


def test_temperature_and_time_limit():
    """A low temperature must almost always pick the most visited move (it used to act like 1.0)."""
    game = Tafl("brandubh_2")
    a, b = game.get_legal_moves()[:2]
    agent = Agent(small_network(7).eval(), num_simulations=2)
    agent.mcts.search = lambda g, state_history=None, time_limit=None: {a: 0.9, b: 0.1}
    np.random.seed(0)
    assert sum(agent.mcts.select_move(game, temperature=0.1) == b for _ in range(2000)) < 20
    assert sum(agent.select_move_with_stats(game, temperature=0.1)[0] == b for _ in range(2000)) < 20

    # Time-limited search (used by play.py --time-per-move). One second, so that even a fully loaded
    # node runs more than num_simulations simulations
    agent = Agent(small_network(7).eval(), num_simulations=2)
    move, _, _ = agent.select_move_with_stats(game, time_limit=1.0)
    assert move in game.get_legal_moves() and agent.mcts.root.visit_count > 2
    print("  temperature: low temperature picks the most visited move; time limit works")
    return True


def test_play_game_counts_last_ply_win():
    """A king capture on the last allowed ply must count as an attacker win, not as a draw."""
    start = {(3, 3): KING, (3, 1): ATTACKER, (1, 4): ATTACKER, (5, 0): ATTACKER, (6, 5): DEFENDER}
    # Ply 3 (the last allowed ply with max_moves=3) sandwiches the king between (3,2) and (3,4)
    attackers, defenders = Scripted([(3, 1, 3, 2), (1, 4, 3, 4)]), Scripted([(6, 5, 6, 4)])
    original_tafl = agent_module.Tafl
    agent_module.Tafl = lambda rules: set_position(original_tafl(rules), start, player=0)
    try:
        game = play_game(attackers, defenders, SIMPLE_7X7, display=False, max_moves=3)
    finally:
        agent_module.Tafl = original_tafl
    assert game.winner == 0 and game.end_reason == "king_captured", \
        f"got {game.winner}, {game.end_reason}"
    print("  play_game: a win on the last allowed ply counts")
    return True


def test_unarmed_king_does_not_capture():
    """An unarmed king must not capture, also not with a corner or as the second piece."""
    unarmed = replace(SIMPLE_7X7, king_armed=False)
    # King moves next to its own defender, which stands next to a corner
    game = set_position(Tafl(unarmed), {(0, 1): DEFENDER, (2, 2): KING, (5, 5): ATTACKER, (6, 4): ATTACKER}, 1)
    game.make_move((2, 2, 0, 2))
    assert game.board[0, 1] == DEFENDER, "king captured its own defender"
    # King moves next to an attacker that stands next to a corner
    game = set_position(Tafl(unarmed), {(0, 1): ATTACKER, (2, 2): KING, (5, 5): ATTACKER, (6, 4): DEFENDER}, 1)
    game.make_move((2, 2, 0, 2))
    assert game.board[0, 1] == ATTACKER, "king captured against a corner"
    # A defender moves so that an attacker is between it and the king
    for rules, expect_captured in [(unarmed, False), (SIMPLE_7X7, True)]:
        game = set_position(Tafl(rules), {(0, 2): KING, (0, 3): ATTACKER, (2, 4): DEFENDER, (5, 5): ATTACKER}, 1)
        game.make_move((2, 4, 0, 4))
        assert (game.board[0, 3] == EMPTY) == expect_captured, f"king_armed={rules.king_armed}: wrong capture"
    # 9x9: a defender stepping next to its own king (attacker on the other side) must not end the game
    game = set_position(Tafl(replace(RULESETS["sami_tablut"], king_armed=False)),
                        {(4, 4): KING, (4, 5): ATTACKER, (6, 3): DEFENDER, (2, 4): ATTACKER}, 1)
    game.make_move((6, 3, 4, 3))
    assert not game.game_over, "defender captured its own king"
    print("  unarmed king: does not capture")
    return True


def test_rollout_value_sign():
    """The defender's only legal move wins, so a rollout from its turn must return +1."""
    game = set_position(Tafl("brandubh_2"), {(0, 1): KING, (0, 2): ATTACKER, (1, 1): ATTACKER}, 1)
    assert game.get_legal_moves() == [(0, 1, 0, 0)]
    assert RandomRolloutMCTS()._rollout(game) == 1.0
    print("  random rollout: value for the player to move")
    return True


def test_load_compatible_keeps_player_plane():
    """Loading a 13-plane checkpoint into a 4-plane network must keep the player-plane weights."""
    big, small = small_network(7, history_length=4), small_network(7)
    state_dict = big.state_dict()
    small.load_state_dict_compatible(state_dict)
    old, new = state_dict['stem.0.weight'], small.state_dict()['stem.0.weight']
    assert torch.equal(new[:, :3], old[:, :3]) and torch.equal(new[:, 3], old[:, 12])
    assert state_dict['stem.0.weight'].shape[1] == 13, "caller's state dict was modified"
    print("  load_state_dict_compatible: player plane kept")
    return True


def test_sim_balancer_band():
    """The simulation balancer with a win-rate band, and its special case 0.5 (the earlier rule)."""
    # min_win_rate 0.5 and no draws: same counts as the earlier rule
    def earlier_rule(attacker_sims, total, rate, attacker_wins, defender_wins):
        attacker_rate = attacker_wins / (attacker_wins + defender_wins)
        transfer = rate * abs((1 - attacker_rate) - attacker_rate) * total / 2
        attacker_sims += transfer if attacker_rate < 0.5 else -transfer
        return int(round(max(1, min(total - 1, attacker_sims))))

    rng = np.random.default_rng(4)
    balancer, expected = SimulationBalancer(1000, 1000, adjustment_rate=0.2), 1000
    for _ in range(50):
        attacker_wins = int(rng.integers(0, 513))
        balancer.update(attacker_wins, 512 - attacker_wins)
        expected = earlier_rule(expected, 2000, 0.2, attacker_wins, 512 - attacker_wins)
        assert (balancer.attacker_sims, balancer.defender_sims) == (expected, 2000 - expected)

    # Band [0.2, 0.8] with adjustment rate 0.1 and 2000 simulations in total
    balancer = SimulationBalancer(1000, 1000, adjustment_rate=0.1, min_win_rate=0.2)
    steps = [((90, 10, 0), 980),   # score 0.9: 0.1 * (0.9 - 0.8) * 2000 = 20 simulations to the defender
             ((70, 0, 30), 970),   # draws count half: score 0.85, 10 more to the defender
             ((50, 50, 0), 973),   # inside the band: 10 % of the way back to 1000
             ((10, 90, 0), 993)]   # score 0.1: 20 simulations to the attacker
    for (attacker_wins, defender_wins, draws), attacker_sims in steps:
        balancer.update(attacker_wins, defender_wins, draws)
        assert (balancer.attacker_sims, balancer.defender_sims) == (attacker_sims, 2000 - attacker_sims)

    # Settling in a toy game whose attacker score rises with the attacker's share f of the simulations:
    # score = 1 / (1 + exp(-(bias + log(f / (1 - f))))), so at an equal split the score is 1 / (1 + exp(-bias))
    for bias, min_win_rate, start, target in [(np.log(9), 0.2, 1000, 'edge'),   # 90 % at equal split
                                               (np.log(7 / 3), 0.2, 300, 'equal'),  # 70 %: no handicap needed
                                               (np.log(9), 0.5, 1000, 'half')]:   # earlier rule: towards 50 %
        balancer, scores = SimulationBalancer(start, 2000 - start, adjustment_rate=0.2, min_win_rate=min_win_rate), []
        for _ in range(300):
            f = balancer.attacker_sims / 2000
            scores.append(1 / (1 + np.exp(-(bias + np.log(f / (1 - f))))))
            attacker_wins = int(round(scores[-1] * 10000))
            balancer.update(attacker_wins, 10000 - attacker_wins)
        late_score = np.mean(scores[-50:])
        if target == 'edge':
            assert 0.8 <= late_score < 0.83, f"score {late_score:.3f} should stay just above the band edge 0.8"
        elif target == 'equal':
            assert abs(balancer.attacker_sims - 1000) <= 3, f"split {balancer.attacker_sims} should return to equal"
        else:
            assert abs(late_score - 0.5) < 0.01, f"score {late_score:.3f} should settle at 0.5"
    print("  simulation balancer: earlier rule kept at 0.5; band, drift back and draws work")
    return True


def test_replay_buffer_symmetries():
    """The symmetry tables used when a batch is drawn must give the boards and policies of
    augment_sample, and the ring buffer must keep the newest positions."""
    rng = np.random.default_rng(5)
    for rules in (RULESETS["brandubh_2"], RULESETS["sami_tablut"]):
        n = rules.board_size
        cell_perm, move_perm = symmetry_permutations(n)
        for _ in range(5):
            state = random_position(rules, rng).get_state()
            policy = rng.random(policy_size(n)).astype(np.float32)
            for k, (aug_state, aug_policy, _) in enumerate(augment_sample(state, policy, 0, n)):
                turned = state.reshape(4, -1)[:, cell_perm[k]].reshape(state.shape)
                assert np.array_equal(turned, aug_state)
                assert np.array_equal(policy[move_perm[k]], aug_policy)
    buffer = ReplayBuffer(5 * 8, (4, 7, 7), 1176, num_symmetries=8)  # room for 5 positions
    for values in (np.arange(3), np.arange(3, 7)):
        n = len(values)
        buffer.add(np.zeros((n, 4, 7, 7)), np.zeros((n, 1176)), values, np.zeros(n), np.zeros(n), values)
    assert len(buffer) == 40 and sorted(buffer.values) == [2, 3, 4, 5, 6] and buffer.next_index == 2
    print("  replay buffer: symmetry tables equal augment_sample; ring buffer keeps the newest")
    return True


def test_train_network_small_buffers():
    """A too small buffer must give a clear error; small ones must train. Draws and unequal loss
    boosts must work. The newest add() is held out for validation."""
    config = TrainingConfig()
    config.batch_size, config.batches_per_epoch, config.num_epochs = 4, 2, 1
    game = Tafl("brandubh_2")
    policy = np.zeros(1176, dtype=np.float32)
    policy[move_index(game.get_legal_moves()[0], 7)] = 1.0
    original_compile = torch.compile
    torch.compile = lambda model, **kwargs: model  # no compilation in this test
    try:
        # Half of a buffer filled by one add() is held out, so 4 positions leave too few to train
        cases = [(4, 1, False, None), (8, 1, True, False), (12, 8, True, False)]
        for num_positions, num_symmetries, trains, val_is_empty in cases:
            buffer = ReplayBuffer(64, (4, 7, 7), 1176, num_symmetries)
            buffer.add(np.repeat(game.get_state()[None], num_positions, axis=0),
                       np.repeat(policy[None], num_positions, axis=0), np.ones(num_positions),
                       np.arange(num_positions) % 3 - 1,  # draws, attacker wins and defender wins
                       np.array([0, 3, 4, 6])[np.arange(num_positions) % 4],  # allowed endings
                       np.arange(num_positions) * 10.0)  # plies left
            network = small_network(7)
            optimizer = torch.optim.AdamW(network.parameters())
            try:
                losses = train_network(network, buffer, optimizer, config,
                                       attacker_boost=2.0, defender_boost=0.5)
            except ValueError:
                assert not trains, f"{num_positions} positions: training should have run"
                continue
            assert trains, f"{num_positions} positions: a too small buffer must raise ValueError"
            assert all(np.isfinite(losses[key])
                       for key in ('policy_loss', 'ending_loss', 'moves_left_loss'))
            assert np.isnan(losses['val_policy_loss']) == val_is_empty
            # The per-epoch table: the same keys, one value per epoch
            assert set(losses) == set(LOSS_KEYS) and list(losses['epochs']) == LOSS_KEYS[:-1]
            assert all(len(values) == config.num_epochs for values in losses['epochs'].values())

        # The newest add() is the validation set and is not trained on: its policy target is
        # scaled up so much that it would dominate any loss it reached
        buffer = ReplayBuffer(64, (4, 7, 7), 1176, num_symmetries=1)
        for scale in (1.0, 1000.0):
            buffer.add(np.repeat(game.get_state()[None], 8, axis=0), np.repeat(scale * policy[None], 8, axis=0),
                       np.ones(8), np.zeros(8), np.zeros(8), np.ones(8))
        network = small_network(7)
        losses = train_network(network, buffer, torch.optim.AdamW(network.parameters()), config)
        assert losses['policy_loss'] < 50 < losses['val_policy_loss']
    finally:
        torch.compile = original_compile
    print("  train_network: clear error for a too small buffer; small buffers and draws train; "
          "the newest iteration is held out")
    return True


def test_ending_boost():
    """ending_boost weights all positions of the games with that ending, early ones too, and an
    unknown ending name is an error. The learning rate is 0, so every call sees the same network."""
    config = TrainingConfig()
    config.batch_size, config.batches_per_epoch, config.num_epochs = 8, 1, 1
    game = Tafl("brandubh_2")
    policy = np.zeros(1176, dtype=np.float32)
    policy[move_index(game.get_legal_moves()[0], 7)] = 1.0
    captured = ENDINGS.index("king_captured")  # an ending brandubh_2 allows
    original_compile = torch.compile
    torch.compile = lambda model, **kwargs: model  # no compilation in this test
    try:
        network = small_network(7)
        optimizer = torch.optim.AdamW(network.parameters(), lr=0.0, weight_decay=0.0)

        def policy_loss(boost: dict, plies_left: float) -> float:
            # 4 king-captured positions with a huge policy loss and 4 other ones; the 8 positions of
            # the second add() are the held-out validation set, so a batch is exactly the first 8
            buffer = ReplayBuffer(16, (4, 7, 7), 1176, num_symmetries=1)
            buffer.add(np.repeat(game.get_state()[None], 8, axis=0),
                       np.array([1000.0 * policy] * 4 + [policy] * 4), np.ones(8), np.zeros(8),
                       np.array([captured] * 4 + [0] * 4), np.full(8, plies_left))
            buffer.add(np.repeat(game.get_state()[None], 8, axis=0), np.repeat(policy[None], 8, axis=0),
                       np.ones(8), np.zeros(8), np.zeros(8), np.ones(8))
            return train_network(network, buffer, optimizer, config, ending_boost=boost)['policy_loss']

        plain = policy_loss({}, 1.0)
        assert policy_loss({"encircled": 3.0}, 1.0) == plain  # no position has this ending
        # Weights 3 and 1, divided by their mean 2: the boosted positions count 1.5x, the others
        # 0.5x, also 50 plies before the end
        for plies_left in (1.0, 50.0):
            assert 1.45 < policy_loss({"king_captured": 3.0}, plies_left) / plain < 1.5
        try:
            policy_loss({"king_capture": 3.0}, 1.0)
            assert False, "an unknown ending must raise ValueError"
        except ValueError:
            pass
    finally:
        torch.compile = original_compile
    print("  ending boost: weights all positions of games with that ending; unknown names fail")
    return True


def test_self_play_targets():
    """Self-play must give every position of a game the game's ending and the number of plies from
    the position to the end, and return a game record with the final board."""
    config = TrainingConfig()
    config.num_games_per_iteration, config.num_workers, config.temp_dir = 1, 1, None
    config.num_mcts_sims_attacker = config.num_mcts_sims_defender = 2
    config.network = NetworkConfig(channels=8, blocks=["res"])
    original_compile = torch.compile
    torch.compile = lambda model, **kwargs: model  # no compilation in this test
    try:
        for max_game_length in (6, 300):  # a draw by the move limit, then (usually) a real ending
            config.max_game_length = max_game_length
            positions, games, stats = generate_self_play_data(Agent(TaflNet(config.network, 7)), config)
            assert stats['unique_states'] is None and stats['mcts_timing']['network_eval'] > 0
            (states, policies, values, winners, endings, moves_left), record = positions, games[0]
            assert np.all(endings == ENDINGS.index(record['ending']))
            # The stored positions follow each other ply by ply (random opening plies come first and
            # are not stored), up to one ply before the end
            assert moves_left[-1] == 1 and np.all(np.diff(moves_left) == -1)
            assert len(record['board']) == 7 and record['type'] == 'selfplay'
            assert record['ending'] != 'move_limit' or record['plies'] == max_game_length
    finally:
        torch.compile = original_compile
    print("  self-play: ending and moves-left targets, game record")
    return True


def test_mixed_search_sizes():
    """A full search has the full size and noise, and only its position is stored; a cheap one has
    neither and is not stored. A forced win is exact and is stored too. The value target is
    discounted per ply to the end, across the plies that were not stored."""
    config = TrainingConfig()
    config.num_games_per_iteration, config.num_workers, config.temp_dir = 1, 1, None
    config.num_mcts_sims_attacker, config.num_mcts_sims_defender = 5, 7
    config.full_search_share, config.cheap_search_sims = 0.25, 3
    config.max_game_length, config.add_dirichlet_noise = 60, True
    config.reward_discount, config.draw_penalty_attacker, config.draw_penalty_defender = 0.9, 0.5, -0.5
    config.network = NetworkConfig(channels=8, blocks=["res"])
    searches = []
    original_compile, original_search = torch.compile, MCTS.search

    def recording_search(self, game, **kwargs):
        searches.append((self.num_simulations, self.add_dirichlet_noise, game.current_player))
        return original_search(self, game, **kwargs)

    torch.compile, MCTS.search = (lambda model, **kwargs: model), recording_search
    try:
        # The game is random (the workers seed themselves), and a short one may not use all three
        # search sizes; then another game is played
        for attempt in range(5):
            searches.clear()
            positions = generate_self_play_data(Agent(TaflNet(config.network, 7)), config)[0]
            if len(searches) > 10 and {sims for sims, _, _ in searches} == {3, 5, 7}:
                break
        values, winners, moves_left = positions[2], positions[3], positions[5]
        undiscounted = np.where(winners == -1, 0.5, 1.0)  # |value| of a draw or a decided game
        assert np.allclose(np.abs(values), undiscounted * 0.9 ** (moves_left - 1))
        assert len(searches) > 10 and {sims for sims, _, _ in searches} == {3, 5, 7}
        assert all(noise == (sims != 3) for sims, noise, _ in searches), "noise on full searches only"
        assert all(sims == 3 or sims == (5 if player == 0 else 7) for sims, _, player in searches)
        # One stored position per full search, plus a forced win (no search) as the last position of
        # the game. Cheap moves leave gaps between the stored plies.
        full_searches = sum(sims != 3 for sims, _, _ in searches)
        assert full_searches <= len(moves_left) <= full_searches + 1 < len(searches)
        assert np.all(np.diff(moves_left) < 0) and moves_left[-1] >= 1
    finally:
        torch.compile, MCTS.search = original_compile, original_search
    print("  mixed search sizes: size and noise per move; only full searches are stored")
    return True


def test_self_play_reuses_tree():
    """With reuse_tree, self-play searches start from the played move's subtree (shared by both
    sides, full and cheap searches) and stop at their simulation count, kept visits included."""
    config = TrainingConfig()
    config.num_games_per_iteration, config.num_workers, config.temp_dir = 1, 1, None
    config.num_mcts_sims_attacker, config.num_mcts_sims_defender = 20, 30
    config.full_search_share, config.cheap_search_sims = 0.5, 10
    config.max_game_length, config.reuse_tree = 60, True
    config.network = NetworkConfig(channels=8, blocks=["res"])
    searches = []  # (simulations, kept visits, root visits after the search)
    original_search = MCTS.search

    def recording_search(self, game, root=None, **kwargs):
        kept = 0 if root is None else root.visit_count
        result = original_search(self, game, root=root, **kwargs)
        searches.append((self.num_simulations, kept, self.root.visit_count))
        return result

    MCTS.search = recording_search
    try:
        moves_left = generate_self_play_data(Agent(TaflNet(config.network, 7)), config)[0][5]
        assert sum(kept > 0 for _, kept, _ in searches) > len(searches) // 2
        assert all(after == max(sims, kept) for sims, kept, after in searches)
        assert np.all(np.diff(moves_left) < 0) and moves_left[-1] >= 1
    finally:
        MCTS.search = original_search
    print("  tree reuse in self-play: searches continue from the kept subtree")
    return True


def test_win_in_one_shortcut():
    """With win_in_one_shortcut, the winning last move of a decided game is played without a search;
    without it, every move of the game is searched."""
    config = TrainingConfig()
    config.num_games_per_iteration, config.num_workers, config.temp_dir = 1, 1, None
    config.num_mcts_sims_attacker = config.num_mcts_sims_defender = 2
    config.max_game_length = 300
    config.network = NetworkConfig(channels=8, blocks=["res"])
    searches = []
    original_search = MCTS.search

    def counting_search(self, game, **kwargs):
        searches.append(game.current_player)
        return original_search(self, game, **kwargs)

    MCTS.search = counting_search
    try:
        for shortcut in (True, False):
            config.win_in_one_shortcut = shortcut
            for attempt in range(5):  # a game ended by the move limit has no winning move: play again
                searches.clear()
                record = generate_self_play_data(Agent(TaflNet(config.network, 7)), config)[1][0]
                if record['ending'] != 'move_limit':
                    break
            assert record['ending'] != 'move_limit'
            # The shortcut plays the first winning move it finds, which ends the game: only the last
            # ply goes without a search
            assert len(searches) == record['plies'] - shortcut, (shortcut, len(searches), record['plies'])
    finally:
        MCTS.search = original_search
    print("  win-in-one shortcut: the winning move is played without a search only when it is on")
    return True


def test_search_value_target():
    """With search_value_weight w, the value target is (1 - w) * game result + w * the search value
    of the position, which is the value of its most visited root move."""
    import train
    config = TrainingConfig()
    config.num_games_per_iteration, config.num_workers, config.temp_dir = 1, 1, None
    config.num_mcts_sims_attacker = config.num_mcts_sims_defender = 20
    config.max_game_length, config.reward_discount, config.search_value_weight = 300, 1.0, 0.25
    config.network = NetworkConfig(channels=8, blocks=["res"])
    games = []  # what the worker returned
    original_worker = train._play_self_play_game_worker

    def recording_worker(*args):
        games.append(original_worker(*args))
        return games[-1]

    train._play_self_play_game_worker = recording_worker
    try:
        values = generate_self_play_data(Agent(TaflNet(config.network, 7)), config)[0][2]
        game = games[0]
        result = [0.0 if game['winner'] is None else (1.0 if game['winner'] == p else -1.0) for p in game['players']]
        search = np.array(game['search_values'])
        assert np.allclose(values, 0.75 * np.array(result) + 0.25 * search)
        assert np.all(np.abs(search) <= 1) and len(set(np.round(search, 6))) > 1
    finally:
        train._play_self_play_game_worker = original_worker
    print("  value target: blend of the game result and the search value")
    return True


def test_self_play_vs_earlier():
    """Games against earlier networks: the opponents come from the window, the newest network plays
    both sides in turn, only its searches have noise, and only its moves are stored. With
    reuse_tree each network continues from its own tree."""
    import tempfile
    import train
    config = TrainingConfig()
    config.num_games_per_iteration, config.num_workers, config.temp_dir = 4, 1, None
    config.num_mcts_sims_attacker = config.num_mcts_sims_defender = 4
    config.full_search_share, config.max_game_length, config.reuse_tree = 1.0, 30, True
    config.old_opponent_share, config.old_opponent_window = 1.0, 3
    config.network = NetworkConfig(channels=8, blocks=["line"])
    events = []  # ('net', file) when a worker loads a network, ('search', file, noise, side, kept)
    original_net, original_search = train.OnnxNet, MCTS.search

    class RecordingNet(original_net):
        def __init__(self, path):
            super().__init__(path)
            self.path = path
            events.append(('net', path))

    def recording_search(self, game, root=None, **kwargs):
        events.append(('search', self.network.path, self.add_dirichlet_noise, game.current_player,
                       root is not None))
        return original_search(self, game, root=root, **kwargs)

    train.OnnxNet, MCTS.search = RecordingNet, recording_search
    try:
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            config.checkpoint_dir = checkpoint_dir
            for i in range(1, 6):
                network = TaflNet(config.network, config.board_size)
                save_checkpoint(network, torch.optim.AdamW(network.parameters()), i, config, {},
                                f"checkpoint_iter_{i}.pth")
            positions, games, _ = generate_self_play_data(Agent(network), config, iteration=6)
    finally:
        train.OnnxNet, MCTS.search = original_net, original_search
    assert all(3 <= game['opponent'] <= 5 for game in games), games
    assert [game['network_side'] for game in games] == ['attackers', 'defenders'] * 2
    # Each game loads the newest network, then its opponent, then searches
    starts = [k for k, event in enumerate(events) if event[0] == 'net'][::2]
    noisy, kept = 0, set()
    for start, end, game_idx in zip(starts, starts[1:] + [len(events)], range(4)):
        newest = events[start][1]
        for _, path, noise, side, reused in events[start + 2:end]:
            assert noise == (path == newest) and (side == game_idx % 2) == (path == newest)
            noisy += noise
            kept.add((path == newest) if reused else None)
    assert noisy <= len(positions[0]) <= noisy + 4  # plus a stored forced win at the end of a game
    assert {True, False} <= kept, "both networks continue from their own trees"
    print("  self-play vs earlier networks: opponents, sides, noise and stored moves")
    return True


def test_temperature_floor():
    """Without a floor, self-play samples moves only while the temperature schedule runs (here the
    first 2 plies) and plays the top move after that; with a floor it samples every move."""
    config = TrainingConfig()
    config.num_games_per_iteration, config.num_workers, config.temp_dir = 1, 1, None
    config.num_mcts_sims_attacker = config.num_mcts_sims_defender = 2
    config.temperature_mode, config.temperature_decay_moves = "decay", 2
    config.max_game_length, config.use_random_opening_moves = 40, False
    config.network = NetworkConfig(channels=8, blocks=["res"])
    sampled = []
    original_compile, original_choice = torch.compile, np.random.choice

    def recording_choice(*args, **kwargs):
        # Count only the move choices of the self-play worker
        if sys._getframe(1).f_code.co_name == "_play_self_play_game_worker":
            sampled.append(1)
        return original_choice(*args, **kwargs)

    torch.compile, np.random.choice = (lambda model, **kwargs: model), recording_choice
    try:
        for floor in (0.0, 0.2):
            config.temperature_floor = floor
            sampled.clear()
            record = generate_self_play_data(Agent(TaflNet(config.network, 7)), config)[1][0]
            assert len(sampled) == (min(2, record['plies']) if floor == 0 else record['plies'])
    finally:
        torch.compile, np.random.choice = original_compile, original_choice
    print("  temperature floor: moves sampled after the schedule ends only with a floor")
    return True


def test_self_play_stops_workers():
    """With several workers, self-play must stop the games still running once it has enough games
    (a worker returns None while _stop_self_play is set), close its pool and clear the event."""
    config = TrainingConfig()
    config.num_games_per_iteration, config.num_workers, config.temp_dir = 8, 4, None
    config.num_mcts_sims_attacker = config.num_mcts_sims_defender = 2
    config.network = NetworkConfig(channels=8, blocks=["res"])
    original_compile = torch.compile
    torch.compile = lambda model, **kwargs: model  # no compilation in this test (the workers inherit it)
    try:
        _stop_self_play.set()
        assert _play_self_play_game_worker(None, None, None, *[None] * 12) is None
        _stop_self_play.clear()
        positions, games, stats = generate_self_play_data(Agent(TaflNet(config.network, 7)), config)
        assert len(games) == 8 and not _stop_self_play.is_set()
    finally:
        torch.compile = original_compile
        _stop_self_play.clear()
    print("  self-play: the remaining games stop, the pool closes")
    return True


def _killed_worker(*args):
    """The self-play worker, except that game 6 kills its worker process (as SIGBUS did)."""
    if args[10] == 6:  # game_idx
        os.kill(os.getpid(), signal.SIGKILL)
    return _play_self_play_game_worker(*args)


def test_self_play_survives_killed_worker():
    """A self-play worker killed by the system must not hang the iteration: self-play goes on with
    the games already played and clears the stop event (multiprocessing.Pool waited forever)."""
    import train
    config = TrainingConfig()
    config.num_games_per_iteration, config.num_workers, config.temp_dir = 8, 4, None
    config.num_mcts_sims_attacker = config.num_mcts_sims_defender = 2
    config.network = NetworkConfig(channels=8, blocks=["res"])
    original_worker = train._play_self_play_game_worker
    train._play_self_play_game_worker = _killed_worker
    signal.alarm(300)  # a hang ends the test run instead of blocking it
    try:
        positions, games, stats = generate_self_play_data(Agent(TaflNet(config.network, 7)), config)
        assert 1 <= len(games) < 8 and not _stop_self_play.is_set(), len(games)
    finally:
        signal.alarm(0)
        train._play_self_play_game_worker = original_worker
    print(f"  self-play: a killed worker ends the iteration with {len(games)} of 8 games")
    return True


def test_low_temperature_and_eval_mode():
    """A very low temperature must not round all probabilities to zero (NaN before), and a search
    must put the network into eval mode (a fresh network used batch statistics and changed its
    BatchNorm)."""
    game = Tafl("brandubh_2")
    moves = game.get_legal_moves()[:3]
    agent = Agent(small_network(7), num_simulations=2)
    agent.mcts.search = lambda g, **kwargs: dict(zip(moves, [0.3, 0.3, 0.4]))
    assert agent.select_move_with_stats(game, temperature=0.001)[0] == moves[2]
    assert agent.mcts.select_move(game, temperature=0.001) == moves[2]
    node = MCTSNode(game.clone())
    node.expand(np.ones(len(game.get_legal_moves())))
    for child, visits in zip(node.children.values(), [300, 300, 400]):
        child.visit_count = visits
    assert np.isclose(sum(node.get_visit_distribution(temperature=0.001).values()), 1.0)

    network = small_network(7)  # a new network is in training mode
    batches_tracked = int(network.stem[1].num_batches_tracked)
    Agent(network, num_simulations=3).select_move(game)
    assert not network.training and int(network.stem[1].num_batches_tracked) == batches_tracked
    print("  temperature 0.001 gives finite probabilities; search uses eval mode")
    return True


def test_larger_board_networks():
    """9x9 and 11x11 networks with history planes must search their games, and the games' piece
    planes must equal the first planes of their states."""
    for rules in (RULESETS["sami_tablut"], RULESETS["copenhagen"]):
        n = rules.board_size
        network = small_network(n, history_length=2).eval()
        game = Tafl(rules)
        assert np.array_equal(game.get_piece_planes(), game.get_state()[:3])
        state = StateHistory.from_game(game, 2).get_state_with_history(game.current_player)
        policy, value = network(torch.from_numpy(state)[None])[:2]
        assert state.shape == (7, n, n) and policy.shape == (1, policy_size(n))
        visit_probs = MCTS(network, num_simulations=3, history_length=2).search(game)
        assert np.isclose(sum(visit_probs.values()), 1.0)
    print("  9x9 and 11x11 networks with history planes search their games")
    return True


def test_legal_move_cache():
    """Cached legal moves must equal freshly generated ones: after moves, in clones, after edits."""
    rng = np.random.default_rng(6)
    for rules in (RULESETS["brandubh_2"], RULESETS["sami_tablut"]):
        for _ in range(10):
            game = Tafl(rules)
            for _ in range(40):
                moves = game.get_legal_moves()
                fresh = game.clone()
                fresh._legal_moves_key = None  # forget the cache
                assert moves == fresh.get_legal_moves() == game.get_legal_moves()
                no_cache = game.clone()
                no_cache._legal_moves_key = None
                assert no_cache.get_legal_moves(stop_at_first=True) == moves[:1]
                game.make_move(moves[rng.integers(len(moves))])
                if game.game_over:
                    break
        # Editing the board directly (as set_position does) must not return the moves of the old
        # board
        game = Tafl(rules)
        game.get_legal_moves()
        game.board[:] = EMPTY
        assert game.get_legal_moves() == []
    print("  legal-move cache: equals fresh generation after moves, in clones and after edits")
    return True


def test_checkpoint_save_and_resume_history():
    """Checkpoints must be written via a temporary file, hold all settings (also class defaults and
    the complete rules), and give back the training history saved with them (used on resume)."""
    import os
    import tempfile
    config = TrainingConfig()
    config.checkpoint_dir = tempfile.mkdtemp()
    network = small_network(7)
    history = {'iterations': [1, 2], 'sim_counts': [[900, 1100], [880, 1120]]}
    optimizer = torch.optim.AdamW(network.parameters())
    save_checkpoint(network, optimizer, 2, config, history, 'checkpoint_iter_2.pth')
    path = os.path.join(config.checkpoint_dir, 'checkpoint_iter_2.pth')
    assert os.listdir(config.checkpoint_dir) == ['checkpoint_iter_2.pth'], "temporary file left"
    saved = torch.load(path, weights_only=False)
    assert saved['config']['reward_discount'] == TrainingConfig.reward_discount, "default not saved"
    assert saved['config']['rules'] == RULESETS[config.ruleset].to_dict(), "rules not saved"
    network = small_network(7)
    assert load_checkpoint(path, network, torch.optim.AdamW(network.parameters())) == (2, history)
    print("  checkpoints: atomic write, all settings saved, training history returned for resume")
    return True


def test_gui_reads_checkpoint_settings():
    """The GUI must take the rule set, search settings and move limit from a 9x9 checkpoint, show
    the same raw policy and value as the search uses, and play moves."""
    import os
    import tempfile
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')  # no window needed
    os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')  # audio can hang on a forwarded display
    from gui_play import TaflGUI
    config = TrainingConfig()
    config.checkpoint_dir = tempfile.mkdtemp()
    config.ruleset, config.max_game_length = "sami_tablut", 3
    # Constant planes, so a GUI that builds only the basic planes would fail
    config.network = NetworkConfig(channels=8, blocks=["line"],
                                   features=FeatureSpec(constant_planes=True))
    config.eval_mcts_sims_attacker = 5
    config.eval_c_puct, config.search_discount = 1.5, 0.99
    network = TaflNet(config.network, 9)
    save_checkpoint(network, torch.optim.AdamW(network.parameters()), 1, config, {}, 'tablut.pth')
    gui = TaflGUI(os.path.join(config.checkpoint_dir, 'tablut.pth'))
    assert gui.rules.name == "sami_tablut" and gui.game.current_player == 1
    assert gui.max_moves == 3
    assert (gui.simulations, gui.c_puct, gui.ai_mcts.search_discount) == (5, 1.5, 0.99)
    moves = gui.game.get_legal_moves()
    probs, value = gui.analysis_mcts._evaluate(gui.game, moves)
    assert np.allclose([gui.move_probs[m] for m in moves], probs, atol=1e-6), "policy differs"
    assert abs(gui.value - value) < 1e-6, "value differs"
    # A clicked move, then AI moves until the move limit ends the game in a draw
    gui._handle_click(gui._square_rect(moves[0][:2]).center, 1)
    gui._handle_click(gui._square_rect(moves[0][2:]).center, 1)
    while True:
        while gui.pending_move is not None:
            gui._update_animation()
        if gui.game.game_over:
            break
        gui._do('ai')
    assert gui.game.move_count == 3 and gui.game.winner is None, "move limit not applied"
    gui._draw_board()
    gui._draw_panel()
    print("  GUI: rule set and search settings from the checkpoint, moves, move limit")
    return True


def test_evaluate_elo_match():
    """evaluate_elo must play a match between checkpoints with different input planes, running the
    networks with ONNX Runtime in worker processes and stopping games at the move limit."""
    import os
    import tempfile
    from evaluate_elo import play_match
    config = TrainingConfig()
    config.checkpoint_dir = tempfile.mkdtemp()
    for name, features in [('a.pth', FeatureSpec()), ('b.pth', FeatureSpec(constant_planes=True))]:
        config.network = NetworkConfig(channels=8, blocks=["line"], features=features)
        network = TaflNet(config.network, config.board_size)
        save_checkpoint(network, torch.optim.AdamW(network.parameters()), 1, config, {}, name)
    paths = [os.path.join(config.checkpoint_dir, name) for name in ('a.pth', 'b.pth')]
    wins1, wins2, draws = play_match(*paths, RULESETS[config.ruleset], num_simulations=8,
                                     c_puct=1.5, num_games=4, num_workers=2, max_moves=6,
                                     fpu_reduction=-0.25)
    assert wins1 + wins2 + draws == 4, "games missing"
    print(f"  evaluate_elo: ONNX match between different input planes ({wins1}-{wins2}-{draws})")
    return True


def test_match_games_reseed():
    """Every match game must start from a fresh random seed. Forked workers share one random state,
    and without the reseed, games played at the same time with the same networks and colours were
    exact copies (2 distinct games of 64 in a test match)."""
    import os
    import tempfile
    from convert_to_onnx import export_to_onnx
    from evaluate_elo import play_single_game
    network = TaflNet(NetworkConfig(channels=8, blocks=["line"]), 7)
    path = os.path.join(tempfile.mkdtemp(), "a.onnx")
    export_to_onnx(network, path, network.board_size, network.input_channels, verbose=False)
    player = (path, network.feature_spec, 1.0)
    # Start two games from the same random state: the state after them must differ
    after = []
    for _ in range(2):
        np.random.seed(0)
        play_single_game(True, RULESETS["brandubh_2_5w"], player, player, num_simulations=4,
                         c_puct=1.5, max_moves=6)
        after.append(np.random.random())
    assert after[0] != after[1], "match games do not reseed: forked workers play identical games"
    print("  match games: fresh random seed per game")
    return True


def test_evaluate_vs_earlier():
    """The evaluation must draw distinct opponents from the saved checkpoints inside the window,
    give each the same number of games as attackers and as defenders, and run on several workers."""
    import tempfile
    config = TrainingConfig()
    config.checkpoint_dir = tempfile.mkdtemp()
    config.network = NetworkConfig(channels=8, blocks=["line"])
    config.eval_games, config.eval_opponents, config.eval_window = 8, 2, 3
    config.eval_mcts_sims_attacker = config.eval_mcts_sims_defender = 4
    config.max_game_length, config.num_workers = 6, 2
    for i in range(1, 6):
        network = TaflNet(config.network, config.board_size)
        save_checkpoint(network, torch.optim.AdamW(network.parameters()), i, config, {},
                        f"checkpoint_iter_{i}.pth")
    opponents, games = evaluate_vs_earlier(network, 6, config)
    assert len(opponents) == 2 and len({i for i, _, _ in opponents}) == 2, opponents
    assert all(3 <= i <= 5 and number == 4 and 0 <= score <= 4 for i, score, number in opponents)
    for i, _, _ in opponents:
        sides = [game['network_side'] for game in games if game['opponent'] == i]
        assert sorted(sides) == ['attackers'] * 2 + ['defenders'] * 2, sides
    print("  evaluation: distinct opponents from the window, both colours, parallel workers")
    return True


def test_fit_elo_curve():
    """The ELO fitted to games against random earlier networks must follow the true ELO curve,
    also with opponents between the evaluated iterations, and stay finite after all-win results."""
    rng = np.random.default_rng(0)
    true_elo = lambda t: 300 * np.log(t)
    evaluations = []
    for t in range(10, 1001, 10):
        opponents = rng.choice(np.arange(max(1, t - 200), t), min(16, t - 1), replace=False)
        expected = 1 / (1 + 10 ** (-(true_elo(t) - true_elo(opponents)) / 400))
        evaluations.append((t, [[int(i), float(rng.binomial(8, p)), 8]
                                for i, p in zip(opponents, expected)]))
    elo = fit_elo_curve(evaluations)
    for t in (200, 500, 1000):
        error = (elo[t] - elo[100]) - (true_elo(t) - true_elo(100))
        assert abs(error) < 100, (t, error)
    assert np.isfinite(list(fit_elo_curve([(5, [[1, 4.0, 4]])]).values())).all()
    print("  ELO fit: follows the true curve from games against random earlier networks")
    return True


if __name__ == "__main__":
    print("Testing training-pipeline fixes...")
    tests = [test_augmentation_consistent, test_from_game_matches_tracked_history,
             test_evaluate_matches_masked_softmax, test_play_game_uses_rules, test_fpu_uses_parent_value,
             test_root_fpu_reduction, test_forced_playouts, test_search_reuses_kept_root,
             test_search_input_matches_training_state, test_single_simulation_policy_is_finite,
             test_temperature_and_time_limit, test_play_game_counts_last_ply_win,
             test_unarmed_king_does_not_capture, test_rollout_value_sign,
             test_load_compatible_keeps_player_plane, test_sim_balancer_band, test_replay_buffer_symmetries,
             test_train_network_small_buffers, test_ending_boost, test_self_play_targets, test_mixed_search_sizes,
             test_self_play_reuses_tree, test_win_in_one_shortcut, test_search_value_target,
             test_self_play_vs_earlier,
             test_temperature_floor,
             test_self_play_stops_workers, test_self_play_survives_killed_worker,
             test_low_temperature_and_eval_mode,
             test_larger_board_networks, test_legal_move_cache,
             test_checkpoint_save_and_resume_history, test_gui_reads_checkpoint_settings,
             test_evaluate_elo_match, test_match_games_reseed, test_evaluate_vs_earlier,
             test_fit_elo_curve]
    all_passed = True
    for test in tests:
        try:
            all_passed &= test()
        except Exception as e:  # any error is a failure, not only a failed assert
            print(f"  FAILED {test.__name__}: {type(e).__name__}: {e}")
            all_passed = False
    print("All tests PASSED!" if all_passed else "Some tests FAILED!")
    sys.exit(0 if all_passed else 1)
