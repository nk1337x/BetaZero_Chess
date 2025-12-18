"""
Main Entry Point for Betazero Chess AI

Provides commands for:
- Training the model from PGN files
- Playing against the AI in a GUI
- Self-play training (optional)
"""

import argparse
import os
import sys


def train_command(args):
    """Train the model from a PGN file."""
    from training import train_from_pgn
    
    if not os.path.exists(args.pgn_file):
        print(f"Error: PGN file not found: {args.pgn_file}")
        sys.exit(1)
    
    print("="*60)
    print("BETAZERO CHESS - TRAINING")
    print("="*60)
    print(f"PGN file: {args.pgn_file}")
    print(f"Model size: {args.model_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Max games: {args.max_games if args.max_games else 'All'}")
    print(f"Save directory: {args.save_dir}")
    print("="*60)
    
    model = train_from_pgn(
        pgn_path=args.pgn_file,
        model_size=args.model_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_games=args.max_games,
        save_dir=args.save_dir
    )
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"Model saved to: {args.save_dir}")
    print(f"\nTo play against the AI, run:")
    print(f"  python main.py play --model {args.save_dir}/best_model.pt")


def play_command(args):
    """Play against the AI in a GUI."""
    from chess_gui import play_chess
    
    print("="*60)
    print("BETAZERO CHESS - PLAY")
    print("="*60)
    
    # Find model if not specified
    model_path = args.model
    if model_path is None:
        # Look for default model locations
        default_paths = [
            'checkpoints/best_model.pt',
            'checkpoints/final_model.pt',
            'best_model.pt',
            'model.pt'
        ]
        for path in default_paths:
            if os.path.exists(path):
                model_path = path
                print(f"Found model at: {path}")
                break
    
    if model_path and not os.path.exists(model_path):
        print(f"Warning: Model file not found: {model_path}")
        print("AI will make random moves.")
        model_path = None
    
    print(f"Model: {model_path if model_path else 'Random moves (no model)'}")
    print(f"MCTS: {'Enabled' if args.mcts else 'Disabled'}")
    if args.mcts:
        print(f"MCTS simulations: {args.simulations}")
    print(f"Playing as: {args.color}")
    print("="*60)
    
    play_chess(
        model_path=model_path,
        use_mcts=args.mcts,
        mcts_simulations=args.simulations,
        player_color=args.color
    )


def selfplay_command(args):
    """Generate self-play training data."""
    import torch
    from chess_model import load_model, create_model, save_model
    from mcts import generate_self_play_data
    from training import ChessTrainer, create_data_loaders
    from pgn_parser import ChessDataset
    
    print("="*60)
    print("BETAZERO CHESS - SELF-PLAY")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Load or create model
    if args.model and os.path.exists(args.model):
        print(f"Loading model from: {args.model}")
        model = load_model(args.model, device)
    else:
        print("Creating new model...")
        model = create_model('medium', device)
    
    print(f"Games to play: {args.games}")
    print(f"MCTS simulations: {args.simulations}")
    print("="*60)
    
    for iteration in range(args.iterations):
        print(f"\n--- Iteration {iteration + 1}/{args.iterations} ---")
        
        # Generate self-play data
        training_data = generate_self_play_data(
            model=model,
            num_games=args.games,
            num_simulations=args.simulations,
            device=device
        )
        
        # Create dataset
        dataset = ChessDataset()
        for board_tensor, policy, value in training_data:
            # Convert policy to move index (argmax of policy)
            move_idx = int(policy.argmax())
            # Create a simple legal mask (in self-play, all moves in policy are legal)
            legal_mask = (policy > 0).astype('float32')
            dataset.add_sample(board_tensor, move_idx, value, legal_mask)
        
        # Create data loaders
        train_loader, val_loader = create_data_loaders(dataset, batch_size=args.batch_size)
        
        # Train
        trainer = ChessTrainer(model, device=device, learning_rate=args.learning_rate)
        trainer.train(
            train_loader,
            val_loader,
            epochs=args.epochs,
            save_dir=args.save_dir
        )
    
    # Save final model
    final_path = os.path.join(args.save_dir, 'selfplay_model.pt')
    save_model(model, final_path)
    
    print("\n" + "="*60)
    print("SELF-PLAY TRAINING COMPLETE!")
    print("="*60)


def test_command(args):
    """Test the installation and basic functionality."""
    print("="*60)
    print("BETAZERO CHESS - TEST")
    print("="*60)
    
    # Test imports
    print("\n1. Testing imports...")
    try:
        import torch
        print(f"   ✓ PyTorch {torch.__version__}")
    except ImportError as e:
        print(f"   ✗ PyTorch: {e}")
        
    try:
        import chess
        print(f"   ✓ python-chess")
    except ImportError as e:
        print(f"   ✗ python-chess: {e}")
        
    try:
        import pygame
        print(f"   ✓ Pygame {pygame.version.ver}")
    except ImportError as e:
        print(f"   ✗ Pygame: {e}")
        
    try:
        import numpy
        print(f"   ✓ NumPy {numpy.__version__}")
    except ImportError as e:
        print(f"   ✗ NumPy: {e}")
    
    # Test board encoding
    print("\n2. Testing board encoding...")
    try:
        from board_encoding import board_to_tensor, move_to_index, get_legal_move_mask
        import chess
        
        board = chess.Board()
        tensor = board_to_tensor(board)
        print(f"   ✓ Board tensor shape: {tensor.shape}")
        
        mask = get_legal_move_mask(board)
        print(f"   ✓ Legal moves: {int(mask.sum())}")
    except Exception as e:
        print(f"   ✗ Board encoding error: {e}")
    
    # Test model
    print("\n3. Testing neural network...")
    try:
        from chess_model import create_model
        import torch
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = create_model('small', device)
        
        params = sum(p.numel() for p in model.parameters())
        print(f"   ✓ Model created ({params:,} parameters)")
        
        # Test forward pass
        x = torch.randn(1, 19, 8, 8).to(device)
        mask = torch.ones(1, 4096).to(device)
        policy, value = model(x, mask)
        print(f"   ✓ Forward pass successful")
        print(f"     Policy shape: {policy.shape}")
        print(f"     Value shape: {value.shape}")
    except Exception as e:
        print(f"   ✗ Model error: {e}")
    
    # Test MCTS
    print("\n4. Testing MCTS...")
    try:
        from mcts import MCTS, MCTSConfig
        from chess_model import create_model
        import chess
        
        model = create_model('small', 'cpu')
        config = MCTSConfig(num_simulations=5)
        mcts = MCTS(model, config, 'cpu')
        
        board = chess.Board()
        move, policy, value = mcts.select_move(board, temperature=1.0)
        print(f"   ✓ MCTS working")
        print(f"     Selected move: {move}")
        print(f"     Value estimate: {value:.3f}")
    except Exception as e:
        print(f"   ✗ MCTS error: {e}")
    
    # Check for PGN file
    print("\n5. Checking for PGN file...")
    pgn_files = [f for f in os.listdir('.') if f.endswith('.pgn')]
    if pgn_files:
        print(f"   ✓ Found PGN files: {pgn_files}")
    else:
        print("   ! No PGN files found in current directory")
        print("     Place a .pgn file here for training")
    
    # Check for trained model
    print("\n6. Checking for trained model...")
    model_paths = [
        'checkpoints/best_model.pt',
        'checkpoints/final_model.pt',
        'best_model.pt'
    ]
    found_model = False
    for path in model_paths:
        if os.path.exists(path):
            print(f"   ✓ Found trained model: {path}")
            found_model = True
            break
    if not found_model:
        print("   ! No trained model found")
        print("     Train a model with: python main.py train <pgn_file>")
    
    print("\n" + "="*60)
    print("TEST COMPLETE!")
    print("="*60)
    
    print("\nQuick Start:")
    print("  1. Train:  python main.py train lichess_elite_2025-08.pgn")
    print("  2. Play:   python main.py play")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Betazero Chess AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train from PGN file
  python main.py train games.pgn --epochs 10

  # Play against the AI
  python main.py play --model checkpoints/best_model.pt

  # Play with MCTS (stronger but slower)
  python main.py play --mcts --simulations 200

  # Test installation
  python main.py test
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train model from PGN file')
    train_parser.add_argument('pgn_file', type=str, help='Path to PGN file')
    train_parser.add_argument('--epochs', type=int, default=10, help='Training epochs')
    train_parser.add_argument('--batch-size', type=int, default=256, help='Batch size')
    train_parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    train_parser.add_argument('--model-size', type=str, default='medium',
                             choices=['small', 'medium', 'large'], help='Model size')
    train_parser.add_argument('--max-games', type=int, default=None,
                             help='Maximum games to parse (None for all)')
    train_parser.add_argument('--save-dir', type=str, default='checkpoints',
                             help='Directory to save checkpoints')
    
    # Play command
    play_parser = subparsers.add_parser('play', help='Play against the AI')
    play_parser.add_argument('--model', type=str, default=None, help='Path to trained model')
    play_parser.add_argument('--mcts', action='store_true', help='Use MCTS for stronger play')
    play_parser.add_argument('--simulations', type=int, default=100,
                            help='MCTS simulations per move')
    play_parser.add_argument('--color', type=str, default='white',
                            choices=['white', 'black'], help='Your color')
    
    # Self-play command
    selfplay_parser = subparsers.add_parser('selfplay', help='Self-play training')
    selfplay_parser.add_argument('--model', type=str, default=None, help='Path to initial model')
    selfplay_parser.add_argument('--iterations', type=int, default=10,
                                help='Number of self-play iterations')
    selfplay_parser.add_argument('--games', type=int, default=100,
                                help='Games per iteration')
    selfplay_parser.add_argument('--simulations', type=int, default=50,
                                help='MCTS simulations per move')
    selfplay_parser.add_argument('--epochs', type=int, default=5,
                                help='Training epochs per iteration')
    selfplay_parser.add_argument('--batch-size', type=int, default=256, help='Batch size')
    selfplay_parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    selfplay_parser.add_argument('--save-dir', type=str, default='checkpoints',
                                help='Directory to save checkpoints')
    
    # Test command
    test_parser = subparsers.add_parser('test', help='Test installation')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train_command(args)
    elif args.command == 'play':
        play_command(args)
    elif args.command == 'selfplay':
        selfplay_command(args)
    elif args.command == 'test':
        test_command(args)
    else:
        parser.print_help()
        print("\n" + "="*60)
        print("QUICK START GUIDE")
        print("="*60)
        print("\n1. First, test your installation:")
        print("   python main.py test")
        print("\n2. Train the model from your PGN file:")
        print("   python main.py train lichess_elite_2025-08.pgn --epochs 10")
        print("\n3. Play against the trained AI:")
        print("   python main.py play")
        print("\n4. For stronger play (but slower), use MCTS:")
        print("   python main.py play --mcts --simulations 200")


if __name__ == "__main__":
    main()
