# Betazero Chess AI

A deep learning chess engine that uses convolutional neural networks and Monte Carlo Tree Search (MCTS) to play chess.

## Features

- **Neural Network Architecture**: CNN with residual blocks, dual-head output (policy + value)
- **MCTS Integration**: Monte Carlo Tree Search guided by neural network predictions
- **Supervised Learning**: Train from PGN game databases (e.g., Lichess Elite)
- **Interactive GUI**: Play against the AI with a graphical chess board
- **Self-Play**: Generate training data through self-play games

## Project Structure

```
ChessDL/
├── main.py              # Entry point with CLI commands
├── chess_model.py       # Neural network architecture (ChessNet)
├── board_encoding.py    # Board state to tensor encoding
├── mcts.py              # Monte Carlo Tree Search implementation
├── pgn_parser.py        # PGN file parsing and dataset creation
├── training.py          # Training loop and utilities
├── chess_gui.py         # Pygame-based GUI for playing
├── requirements.txt     # Python dependencies
└── checkpoints/         # Saved model weights
```

## Installation

1. **Clone or download the project**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**:
   ```bash
   python main.py test
   ```

## Usage

### Training

Train the model from a PGN file:

```bash
python main.py train games.pgn --epochs 10 --batch-size 64
```

Options:
- `--epochs`: Number of training epochs (default: 5)
- `--batch-size`: Batch size for training (default: 64)
- `--learning-rate`: Learning rate (default: 0.001)
- `--model-size`: Model size - small/medium/large (default: medium)
- `--max-games`: Maximum number of games to parse
- `--save-dir`: Directory to save checkpoints (default: checkpoints)

### Playing Against the AI

```bash
python main.py play --model checkpoints/best_model.pt
```

Options:
- `--model`: Path to trained model file
- `--mcts`: Enable MCTS for stronger play
- `--simulations`: Number of MCTS simulations (default: 100)
- `--color`: Play as 'white' or 'black' (default: white)

### Self-Play Training

Generate training data through self-play:

```bash
python main.py selfplay --model checkpoints/best_model.pt --games 100
```

### Testing

Run diagnostics to verify everything works:

```bash
python main.py test
```

## Model Architecture

The neural network (`ChessNet`) uses:

- **Input**: 19 planes of 8×8 board representation
  - 12 planes for pieces (6 types × 2 colors)
  - Additional planes for castling rights, en passant, turn, move counts

- **Body**: Residual convolutional blocks for feature extraction

- **Policy Head**: Outputs probability distribution over 4096 possible moves (64×64 from-to squares)

- **Value Head**: Outputs scalar prediction of game outcome (-1 to +1)

## Board Encoding

Each position is encoded as a tensor with the following planes:
- White pieces (pawn, knight, bishop, rook, queen, king)
- Black pieces (pawn, knight, bishop, rook, queen, king)
- Castling rights (4 planes)
- En passant square
- Side to move
- Move counters

## Requirements

- Python 3.8+
- PyTorch
- python-chess
- NumPy
- Pygame (for GUI)
- tqdm (for progress bars)

## License

This project is for educational purposes.

## Acknowledgments

Inspired by DeepMind's AlphaZero architecture for game-playing AI.
