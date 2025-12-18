"""
Board Encoding Module for Betazero Chess AI

Encodes chess board positions as tensors for neural network input.
- 12 planes for pieces (6 piece types × 2 colors)
- Additional planes for castling rights, en passant, and move count
"""

import numpy as np
import chess
from typing import Tuple, Optional


# Piece type indices for encoding
PIECE_TO_INDEX = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
    chess.KING: 5,
}

# Total planes: 12 pieces + 4 castling + 1 en passant + 1 halfmove clock + 1 turn
NUM_PLANES = 19


def board_to_tensor(board: chess.Board) -> np.ndarray:
    """
    Convert a chess board to a tensor representation.
    
    Board encoding:
    - Planes 0-5: White pieces (Pawn, Knight, Bishop, Rook, Queen, King)
    - Planes 6-11: Black pieces (Pawn, Knight, Bishop, Rook, Queen, King)
    - Plane 12: White kingside castling rights
    - Plane 13: White queenside castling rights
    - Plane 14: Black kingside castling rights
    - Plane 15: Black queenside castling rights
    - Plane 16: En passant square (if any)
    - Plane 17: Halfmove clock (normalized)
    - Plane 18: Turn indicator (1 if white's turn, 0 if black's)
    
    Args:
        board: python-chess Board object
        
    Returns:
        numpy array of shape (19, 8, 8)
    """
    tensor = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)
    
    # Encode pieces on the board
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is not None:
            # Get row and column (rank and file)
            row = square // 8
            col = square % 8
            
            # Calculate plane index
            piece_idx = PIECE_TO_INDEX[piece.piece_type]
            if piece.color == chess.WHITE:
                plane_idx = piece_idx
            else:
                plane_idx = piece_idx + 6
            
            tensor[plane_idx, row, col] = 1.0
    
    # Castling rights
    if board.has_kingside_castling_rights(chess.WHITE):
        tensor[12, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE):
        tensor[13, :, :] = 1.0
    if board.has_kingside_castling_rights(chess.BLACK):
        tensor[14, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK):
        tensor[15, :, :] = 1.0
    
    # En passant square
    if board.ep_square is not None:
        row = board.ep_square // 8
        col = board.ep_square % 8
        tensor[16, row, col] = 1.0
    
    # Halfmove clock (normalized to [0, 1])
    tensor[17, :, :] = min(board.halfmove_clock / 100.0, 1.0)
    
    # Turn indicator
    tensor[18, :, :] = 1.0 if board.turn == chess.WHITE else 0.0
    
    return tensor


def move_to_index(move: chess.Move) -> int:
    """
    Convert a chess move to an index in the policy output.
    
    We use a simplified encoding:
    - 64 possible 'from' squares × 64 possible 'to' squares = 4096 moves
    - Index = from_square * 64 + to_square
    
    Note: This is a simplified encoding. A more sophisticated version would
    handle underpromotions separately.
    
    Args:
        move: python-chess Move object
        
    Returns:
        Integer index in range [0, 4095]
    """
    return move.from_square * 64 + move.to_square


def index_to_move(index: int, board: chess.Board) -> Optional[chess.Move]:
    """
    Convert a policy index back to a chess move.
    
    Args:
        index: Integer index in range [0, 4095]
        board: Current chess board (needed to determine promotion)
        
    Returns:
        chess.Move object or None if invalid
    """
    from_square = index // 64
    to_square = index % 64
    
    # Create base move
    move = chess.Move(from_square, to_square)
    
    # Check if this is a pawn promotion
    piece = board.piece_at(from_square)
    if piece is not None and piece.piece_type == chess.PAWN:
        # Check if pawn is moving to the last rank
        to_rank = to_square // 8
        if (piece.color == chess.WHITE and to_rank == 7) or \
           (piece.color == chess.BLACK and to_rank == 0):
            # Default to queen promotion
            move = chess.Move(from_square, to_square, promotion=chess.QUEEN)
    
    # Verify move is legal
    if move in board.legal_moves:
        return move
    
    return None


def get_legal_move_mask(board: chess.Board) -> np.ndarray:
    """
    Create a mask of legal moves for the current position.
    
    Args:
        board: python-chess Board object
        
    Returns:
        numpy array of shape (4096,) with 1s for legal moves, 0s for illegal
    """
    mask = np.zeros(4096, dtype=np.float32)
    
    for move in board.legal_moves:
        idx = move_to_index(move)
        mask[idx] = 1.0
    
    return mask


def flip_board_tensor(tensor: np.ndarray) -> np.ndarray:
    """
    Flip the board tensor vertically (for training from black's perspective).
    
    Args:
        tensor: Board tensor of shape (19, 8, 8)
        
    Returns:
        Flipped tensor of shape (19, 8, 8)
    """
    flipped = np.zeros_like(tensor)
    
    # Flip piece planes (swap white and black)
    flipped[0:6] = np.flip(tensor[6:12], axis=1)  # Black pieces become white
    flipped[6:12] = np.flip(tensor[0:6], axis=1)  # White pieces become black
    
    # Flip castling rights (swap white and black)
    flipped[12] = np.flip(tensor[14], axis=1)  # Black kingside -> white kingside
    flipped[13] = np.flip(tensor[15], axis=1)  # Black queenside -> white queenside
    flipped[14] = np.flip(tensor[12], axis=1)  # White kingside -> black kingside
    flipped[15] = np.flip(tensor[13], axis=1)  # White queenside -> black queenside
    
    # Flip en passant
    flipped[16] = np.flip(tensor[16], axis=1)
    
    # Halfmove clock stays the same
    flipped[17] = tensor[17]
    
    # Flip turn indicator
    flipped[18] = 1.0 - tensor[18]
    
    return flipped


def flip_move_index(index: int) -> int:
    """
    Flip a move index (for training from black's perspective).
    
    Args:
        index: Original move index
        
    Returns:
        Flipped move index
    """
    from_square = index // 64
    to_square = index % 64
    
    # Flip squares vertically
    flipped_from = (7 - from_square // 8) * 8 + (from_square % 8)
    flipped_to = (7 - to_square // 8) * 8 + (to_square % 8)
    
    return flipped_from * 64 + flipped_to


class BoardEncoder:
    """
    Utility class for board encoding with caching and batching support.
    """
    
    def __init__(self):
        self.num_planes = NUM_PLANES
        self.num_moves = 4096
    
    def encode(self, board: chess.Board) -> np.ndarray:
        """Encode a single board position."""
        return board_to_tensor(board)
    
    def encode_batch(self, boards: list) -> np.ndarray:
        """Encode multiple board positions."""
        return np.stack([board_to_tensor(b) for b in boards])
    
    def move_to_idx(self, move: chess.Move) -> int:
        """Convert move to index."""
        return move_to_index(move)
    
    def idx_to_move(self, idx: int, board: chess.Board) -> Optional[chess.Move]:
        """Convert index to move."""
        return index_to_move(idx, board)
    
    def get_legal_mask(self, board: chess.Board) -> np.ndarray:
        """Get legal move mask."""
        return get_legal_move_mask(board)


if __name__ == "__main__":
    # Test the encoding
    board = chess.Board()
    print("Initial board:")
    print(board)
    print()
    
    tensor = board_to_tensor(board)
    print(f"Tensor shape: {tensor.shape}")
    print(f"Non-zero planes: {np.sum(tensor.sum(axis=(1,2)) > 0)}")
    
    # Test move encoding
    move = chess.Move.from_uci("e2e4")
    idx = move_to_index(move)
    print(f"Move e2e4 -> index {idx}")
    
    recovered_move = index_to_move(idx, board)
    print(f"Index {idx} -> move {recovered_move}")
    
    # Test legal move mask
    mask = get_legal_move_mask(board)
    print(f"Legal moves: {int(mask.sum())}")
