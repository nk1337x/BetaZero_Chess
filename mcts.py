"""
Monte Carlo Tree Search (MCTS) for Betazero Chess AI

Implements MCTS with neural network guidance for:
- Move selection during inference
- Self-play for reinforcement learning (optional)
"""

import chess
import numpy as np
import math
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict

from chess_model import ChessNet
from board_encoding import board_to_tensor, move_to_index, index_to_move, get_legal_move_mask


@dataclass
class MCTSConfig:
    """Configuration for MCTS."""
    num_simulations: int = 100      # Number of MCTS simulations per move
    c_puct: float = 1.5             # Exploration constant
    dirichlet_alpha: float = 0.3    # Dirichlet noise alpha
    dirichlet_epsilon: float = 0.25 # Dirichlet noise weight
    temperature: float = 1.0        # Temperature for move selection
    temperature_threshold: int = 30 # Move number after which temperature becomes 0


class MCTSNode:
    """
    Node in the Monte Carlo Tree Search tree.
    Each node represents a game state.
    """
    
    def __init__(
        self,
        parent: Optional['MCTSNode'] = None,
        prior: float = 0.0,
        move: Optional[chess.Move] = None
    ):
        """
        Initialize MCTS node.
        
        Args:
            parent: Parent node (None for root)
            prior: Prior probability from policy network
            move: Move that led to this node
        """
        self.parent = parent
        self.move = move
        self.prior = prior
        
        self.children: Dict[int, MCTSNode] = {}  # move_idx -> child node
        
        self.visit_count = 0
        self.value_sum = 0.0
        self.is_expanded = False
    
    @property
    def value(self) -> float:
        """Average value of this node."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count
    
    def ucb_score(self, c_puct: float) -> float:
        """
        Calculate UCB score for this node.
        
        UCB = Q + c_puct * P * sqrt(N_parent) / (1 + N)
        
        Args:
            c_puct: Exploration constant
            
        Returns:
            UCB score
        """
        if self.parent is None:
            return 0.0
        
        exploration = c_puct * self.prior * math.sqrt(self.parent.visit_count) / (1 + self.visit_count)
        return self.value + exploration
    
    def select_child(self, c_puct: float) -> Tuple[int, 'MCTSNode']:
        """
        Select the child with highest UCB score.
        
        Args:
            c_puct: Exploration constant
            
        Returns:
            (move_idx, child_node)
        """
        best_score = -float('inf')
        best_move = None
        best_child = None
        
        for move_idx, child in self.children.items():
            score = child.ucb_score(c_puct)
            if score > best_score:
                best_score = score
                best_move = move_idx
                best_child = child
        
        return best_move, best_child
    
    def expand(self, policy: np.ndarray, legal_mask: np.ndarray):
        """
        Expand this node by creating children for all legal moves.
        
        Args:
            policy: Policy probabilities from neural network (4096,)
            legal_mask: Mask of legal moves (4096,)
        """
        # Normalize policy over legal moves
        legal_policy = policy * legal_mask
        policy_sum = legal_policy.sum()
        
        if policy_sum > 0:
            legal_policy = legal_policy / policy_sum
        else:
            # Uniform distribution if no legal moves have probability
            legal_policy = legal_mask / legal_mask.sum()
        
        # Create child nodes
        for move_idx in np.where(legal_mask > 0)[0]:
            self.children[move_idx] = MCTSNode(
                parent=self,
                prior=legal_policy[move_idx],
                move=None  # Will be set when executing
            )
        
        self.is_expanded = True
    
    def backup(self, value: float):
        """
        Backup value through the tree.
        
        Args:
            value: Value to propagate (from current player's perspective)
        """
        node = self
        current_value = value
        
        while node is not None:
            node.visit_count += 1
            node.value_sum += current_value
            # Flip value for opponent
            current_value = -current_value
            node = node.parent


class MCTS:
    """
    Monte Carlo Tree Search with neural network guidance.
    """
    
    def __init__(
        self,
        model: ChessNet,
        config: MCTSConfig = MCTSConfig(),
        device: str = 'cpu'
    ):
        """
        Initialize MCTS.
        
        Args:
            model: Neural network for policy and value prediction
            config: MCTS configuration
            device: Device to run inference on
        """
        self.model = model
        self.config = config
        self.device = device
    
    def search(
        self,
        board: chess.Board,
        add_noise: bool = True
    ) -> Tuple[np.ndarray, float]:
        """
        Run MCTS search from the current position.
        
        Args:
            board: Current chess board
            add_noise: Whether to add Dirichlet noise at root
            
        Returns:
            visit_counts: Visit count distribution over moves (4096,)
            root_value: Estimated value of root position
        """
        root = MCTSNode()
        
        # Get initial policy and value from network
        board_tensor = board_to_tensor(board)
        legal_mask = get_legal_move_mask(board)
        policy, value = self.model.predict(board_tensor, legal_mask, self.device)
        
        # Add Dirichlet noise for exploration (training only)
        if add_noise and list(board.legal_moves):
            noise = np.random.dirichlet([self.config.dirichlet_alpha] * 4096)
            policy = (1 - self.config.dirichlet_epsilon) * policy + \
                     self.config.dirichlet_epsilon * noise
        
        # Expand root
        root.expand(policy, legal_mask)
        
        # Run simulations
        for _ in range(self.config.num_simulations):
            node = root
            sim_board = board.copy()
            
            # Selection: traverse tree until we find an unexpanded node
            while node.is_expanded and not sim_board.is_game_over():
                move_idx, node = node.select_child(self.config.c_puct)
                
                # Execute move
                move = index_to_move(move_idx, sim_board)
                if move is not None:
                    sim_board.push(move)
                else:
                    break
            
            # Expansion and evaluation
            if sim_board.is_game_over():
                # Terminal state
                result = sim_board.result()
                if result == '1-0':
                    value = 1.0 if sim_board.turn == chess.BLACK else -1.0
                elif result == '0-1':
                    value = 1.0 if sim_board.turn == chess.WHITE else -1.0
                else:
                    value = 0.0
            else:
                # Evaluate with neural network
                sim_tensor = board_to_tensor(sim_board)
                sim_legal_mask = get_legal_move_mask(sim_board)
                sim_policy, value = self.model.predict(
                    sim_tensor, sim_legal_mask, self.device
                )
                
                # Expand node
                node.expand(sim_policy, sim_legal_mask)
            
            # Backup
            node.backup(value)
        
        # Create visit count distribution
        visit_counts = np.zeros(4096, dtype=np.float32)
        for move_idx, child in root.children.items():
            visit_counts[move_idx] = child.visit_count
        
        return visit_counts, root.value
    
    def select_move(
        self,
        board: chess.Board,
        temperature: Optional[float] = None,
        move_number: int = 0
    ) -> Tuple[chess.Move, np.ndarray, float]:
        """
        Select a move using MCTS.
        
        Args:
            board: Current chess board
            temperature: Sampling temperature (None to use config)
            move_number: Current move number (for temperature scheduling)
            
        Returns:
            move: Selected chess move
            policy: MCTS policy (visit count distribution)
            value: Estimated value
        """
        # Run MCTS search
        visit_counts, value = self.search(board, add_noise=temperature is not None and temperature > 0)
        
        # Determine temperature
        if temperature is None:
            if move_number < self.config.temperature_threshold:
                temperature = self.config.temperature
            else:
                temperature = 0.0
        
        # Normalize visit counts to get policy
        total_visits = visit_counts.sum()
        if total_visits > 0:
            policy = visit_counts / total_visits
        else:
            # Fallback to uniform over legal moves
            legal_mask = get_legal_move_mask(board)
            policy = legal_mask / legal_mask.sum()
        
        # Select move
        if temperature == 0:
            # Greedy selection
            move_idx = np.argmax(visit_counts)
        else:
            # Sample from distribution
            probs = visit_counts ** (1 / temperature)
            probs = probs / (probs.sum() + 1e-10)
            move_idx = np.random.choice(len(probs), p=probs)
        
        # Convert to chess move
        move = index_to_move(move_idx, board)
        
        if move is None:
            # Fallback to random legal move
            move = np.random.choice(list(board.legal_moves))
        
        return move, policy, value


class SelfPlayGame:
    """
    Self-play game for reinforcement learning.
    Generates training data from games played by the AI against itself.
    """
    
    def __init__(
        self,
        mcts: MCTS
    ):
        self.mcts = mcts
    
    def play_game(self) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        """
        Play a complete game against itself.
        
        Returns:
            List of (board_tensor, mcts_policy, game_result) tuples
        """
        board = chess.Board()
        game_history = []
        move_number = 0
        
        while not board.is_game_over():
            # Get board tensor
            board_tensor = board_to_tensor(board)
            
            # Run MCTS and select move
            move, policy, _ = self.mcts.select_move(
                board,
                move_number=move_number
            )
            
            # Store position and policy
            game_history.append((board_tensor.copy(), policy.copy(), board.turn))
            
            # Make move
            board.push(move)
            move_number += 1
            
            # Limit game length
            if move_number > 300:
                break
        
        # Determine game result
        result = board.result()
        if result == '1-0':
            white_value = 1.0
        elif result == '0-1':
            white_value = -1.0
        else:
            white_value = 0.0
        
        # Assign values to each position
        training_data = []
        for board_tensor, policy, turn in game_history:
            # Value from the perspective of the side to move
            value = white_value if turn == chess.WHITE else -white_value
            training_data.append((board_tensor, policy, value))
        
        return training_data


def generate_self_play_data(
    model: ChessNet,
    num_games: int = 100,
    num_simulations: int = 50,
    device: str = 'cpu'
) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    """
    Generate self-play training data.
    
    Args:
        model: Neural network model
        num_games: Number of games to play
        num_simulations: MCTS simulations per move
        device: Device to run on
        
    Returns:
        List of (board_tensor, policy, value) training samples
    """
    config = MCTSConfig(num_simulations=num_simulations)
    mcts = MCTS(model, config, device)
    self_play = SelfPlayGame(mcts)
    
    all_data = []
    
    from tqdm import tqdm
    for game_num in tqdm(range(num_games), desc="Self-play games"):
        game_data = self_play.play_game()
        all_data.extend(game_data)
    
    print(f"Generated {len(all_data)} training samples from {num_games} games")
    return all_data


if __name__ == "__main__":
    # Test MCTS
    from chess_model import create_model
    
    print("Testing MCTS...")
    
    # Create model
    model = create_model('small', 'cpu')
    
    # Create MCTS
    config = MCTSConfig(num_simulations=10)  # Few simulations for testing
    mcts = MCTS(model, config, 'cpu')
    
    # Test search
    board = chess.Board()
    print(f"Board:\n{board}\n")
    
    move, policy, value = mcts.select_move(board, temperature=1.0)
    print(f"Selected move: {move}")
    print(f"Estimated value: {value:.3f}")
    print(f"Top move visit counts:")
    top_indices = np.argsort(policy)[-5:]
    for idx in reversed(top_indices):
        m = index_to_move(idx, board)
        if m is not None:
            print(f"  {m}: {policy[idx]:.3f}")
