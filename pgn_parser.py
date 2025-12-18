"""
PGN Parser for Betazero Chess AI

Parses PGN files and creates training datasets with:
- Board positions as tensors
- Target moves as indices
- Game outcomes as values
"""

import chess
import chess.pgn
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Generator
from tqdm import tqdm
import pickle
import os

from board_encoding import (
    board_to_tensor, move_to_index, get_legal_move_mask,
    flip_board_tensor, flip_move_index, NUM_PLANES
)


class ChessDataset:
    """
    Dataset class for chess training data.
    Stores board positions, moves, and game outcomes.
    """
    
    def __init__(self):
        self.positions: List[np.ndarray] = []  # Board tensors
        self.moves: List[int] = []              # Move indices
        self.values: List[float] = []           # Game outcomes
        self.legal_masks: List[np.ndarray] = [] # Legal move masks
    
    def add_sample(
        self, 
        position: np.ndarray, 
        move: int, 
        value: float,
        legal_mask: np.ndarray
    ):
        """Add a single training sample."""
        self.positions.append(position)
        self.moves.append(move)
        self.values.append(value)
        self.legal_masks.append(legal_mask)
    
    def __len__(self) -> int:
        return len(self.positions)
    
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, int, float, np.ndarray]:
        return (
            self.positions[idx],
            self.moves[idx],
            self.values[idx],
            self.legal_masks[idx]
        )
    
    def get_batch(
        self, 
        indices: List[int]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Get a batch of samples."""
        positions = np.stack([self.positions[i] for i in indices])
        moves = np.array([self.moves[i] for i in indices])
        values = np.array([self.values[i] for i in indices], dtype=np.float32)
        legal_masks = np.stack([self.legal_masks[i] for i in indices])
        return positions, moves, values, legal_masks
    
    def save(self, filepath: str):
        """Save dataset to file."""
        data = {
            'positions': self.positions,
            'moves': self.moves,
            'values': self.values,
            'legal_masks': self.legal_masks
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"Dataset saved to {filepath} ({len(self)} samples)")
    
    @classmethod
    def load(cls, filepath: str) -> 'ChessDataset':
        """Load dataset from file."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        dataset = cls()
        dataset.positions = data['positions']
        dataset.moves = data['moves']
        dataset.values = data['values']
        dataset.legal_masks = data['legal_masks']
        
        print(f"Dataset loaded from {filepath} ({len(dataset)} samples)")
        return dataset


def result_to_value(result: str, color: chess.Color) -> float:
    """
    Convert game result to value from the perspective of the given color.
    
    Args:
        result: Game result string ('1-0', '0-1', '1/2-1/2', '*')
        color: Perspective color (WHITE or BLACK)
        
    Returns:
        Value in [-1, 1] range
    """
    if result == '1-0':
        return 1.0 if color == chess.WHITE else -1.0
    elif result == '0-1':
        return -1.0 if color == chess.WHITE else 1.0
    elif result == '1/2-1/2':
        return 0.0
    else:  # Unknown result
        return 0.0


def parse_pgn_game(game: chess.pgn.Game, augment: bool = True) -> List[Tuple[np.ndarray, int, float, np.ndarray]]:
    """
    Parse a single PGN game into training samples.
    
    Args:
        game: python-chess game object
        augment: Whether to add flipped positions for data augmentation
        
    Returns:
        List of (position, move_idx, value, legal_mask) tuples
    """
    samples = []
    
    # Get game result
    result = game.headers.get('Result', '*')
    
    # Replay the game
    board = game.board()
    
    for move in game.mainline_moves():
        # Get the value from current player's perspective
        value = result_to_value(result, board.turn)
        
        # Encode current position
        position = board_to_tensor(board)
        legal_mask = get_legal_move_mask(board)
        move_idx = move_to_index(move)
        
        # Add sample
        samples.append((position, move_idx, value, legal_mask))
        
        # Data augmentation: flip board for black's perspective
        if augment and board.turn == chess.BLACK:
            flipped_pos = flip_board_tensor(position)
            flipped_move = flip_move_index(move_idx)
            flipped_mask = np.zeros_like(legal_mask)
            for legal_move in board.legal_moves:
                flipped_idx = flip_move_index(move_to_index(legal_move))
                flipped_mask[flipped_idx] = 1.0
            samples.append((flipped_pos, flipped_move, -value, flipped_mask))
        
        # Make the move
        board.push(move)
    
    return samples


def parse_pgn_file(
    filepath: str,
    max_games: Optional[int] = None,
    augment: bool = True,
    min_elo: Optional[int] = None
) -> ChessDataset:
    """
    Parse a PGN file and create a training dataset.
    
    Args:
        filepath: Path to PGN file
        max_games: Maximum number of games to parse (None for all)
        augment: Whether to augment data
        min_elo: Minimum player ELO rating to include game
        
    Returns:
        ChessDataset with parsed samples
    """
    dataset = ChessDataset()
    
    print(f"Parsing PGN file: {filepath}")
    
    # Count games first for progress bar
    print("Counting games...")
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        game_count = sum(1 for line in f if line.startswith('[Event '))
    
    if max_games:
        game_count = min(game_count, max_games)
    
    print(f"Found {game_count} games to parse")
    
    # Parse games
    games_parsed = 0
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        with tqdm(total=game_count, desc="Parsing games") as pbar:
            while True:
                try:
                    game = chess.pgn.read_game(f)
                    if game is None:
                        break
                    
                    # Check ELO filter
                    if min_elo:
                        white_elo = game.headers.get('WhiteElo', '0')
                        black_elo = game.headers.get('BlackElo', '0')
                        try:
                            if int(white_elo) < min_elo or int(black_elo) < min_elo:
                                continue
                        except ValueError:
                            continue
                    
                    # Skip games with unknown results
                    if game.headers.get('Result', '*') == '*':
                        continue
                    
                    # Parse game
                    samples = parse_pgn_game(game, augment=augment)
                    for pos, move, value, mask in samples:
                        dataset.add_sample(pos, move, value, mask)
                    
                    games_parsed += 1
                    pbar.update(1)
                    
                    if max_games and games_parsed >= max_games:
                        break
                        
                except Exception as e:
                    # Skip problematic games
                    continue
    
    print(f"Parsed {games_parsed} games, {len(dataset)} total samples")
    return dataset


def create_data_loaders(
    dataset: ChessDataset,
    batch_size: int = 256,
    train_split: float = 0.9,
    shuffle: bool = True
) -> Tuple[Generator, Generator, int, int]:
    """
    Create train and validation data generators.
    
    Args:
        dataset: ChessDataset object
        batch_size: Batch size
        train_split: Fraction of data for training
        shuffle: Whether to shuffle data
        
    Returns:
        train_generator, val_generator, train_size, val_size
    """
    n_samples = len(dataset)
    indices = np.arange(n_samples)
    
    if shuffle:
        np.random.shuffle(indices)
    
    split_idx = int(n_samples * train_split)
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    def create_generator(idx_list):
        while True:
            if shuffle:
                np.random.shuffle(idx_list)
            for i in range(0, len(idx_list), batch_size):
                batch_indices = idx_list[i:i+batch_size]
                if len(batch_indices) < batch_size:
                    continue
                yield dataset.get_batch(batch_indices.tolist())
    
    return (
        create_generator(train_indices),
        create_generator(val_indices),
        len(train_indices),
        len(val_indices)
    )


class PGNStreamParser:
    """
    Memory-efficient streaming parser for large PGN files.
    Yields batches of training samples without loading entire file.
    """
    
    def __init__(
        self,
        filepath: str,
        batch_size: int = 256,
        augment: bool = True,
        buffer_size: int = 10000
    ):
        self.filepath = filepath
        self.batch_size = batch_size
        self.augment = augment
        self.buffer_size = buffer_size
    
    def __iter__(self) -> Generator[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], None, None]:
        """Iterate over batches of training samples."""
        buffer_positions = []
        buffer_moves = []
        buffer_values = []
        buffer_masks = []
        
        with open(self.filepath, 'r', encoding='utf-8', errors='ignore') as f:
            while True:
                try:
                    game = chess.pgn.read_game(f)
                    if game is None:
                        break
                    
                    # Skip games with unknown results
                    if game.headers.get('Result', '*') == '*':
                        continue
                    
                    # Parse game
                    samples = parse_pgn_game(game, augment=self.augment)
                    for pos, move, value, mask in samples:
                        buffer_positions.append(pos)
                        buffer_moves.append(move)
                        buffer_values.append(value)
                        buffer_masks.append(mask)
                    
                    # Yield batches when buffer is full
                    while len(buffer_positions) >= self.batch_size:
                        positions = np.stack(buffer_positions[:self.batch_size])
                        moves = np.array(buffer_moves[:self.batch_size])
                        values = np.array(buffer_values[:self.batch_size], dtype=np.float32)
                        masks = np.stack(buffer_masks[:self.batch_size])
                        
                        yield positions, moves, values, masks
                        
                        buffer_positions = buffer_positions[self.batch_size:]
                        buffer_moves = buffer_moves[self.batch_size:]
                        buffer_values = buffer_values[self.batch_size:]
                        buffer_masks = buffer_masks[self.batch_size:]
                        
                except Exception as e:
                    continue
        
        # Yield remaining samples
        if len(buffer_positions) >= self.batch_size // 2:
            positions = np.stack(buffer_positions)
            moves = np.array(buffer_moves)
            values = np.array(buffer_values, dtype=np.float32)
            masks = np.stack(buffer_masks)
            yield positions, moves, values, masks


if __name__ == "__main__":
    # Test with a sample PGN
    sample_pgn = """
[Event "Test Game"]
[Site "Test"]
[Date "2024.01.01"]
[Round "1"]
[White "Player1"]
[Black "Player2"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 1-0
"""
    
    # Write test PGN
    with open("test_game.pgn", "w") as f:
        f.write(sample_pgn)
    
    # Parse it
    dataset = parse_pgn_file("test_game.pgn", augment=False)
    
    print(f"\nDataset size: {len(dataset)}")
    if len(dataset) > 0:
        pos, move, value, mask = dataset[0]
        print(f"Sample position shape: {pos.shape}")
        print(f"Sample move index: {move}")
        print(f"Sample value: {value}")
        print(f"Legal moves count: {mask.sum()}")
    
    # Clean up
    os.remove("test_game.pgn")
