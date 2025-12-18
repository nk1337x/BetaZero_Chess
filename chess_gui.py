"""

Chess GUI for BetaZero Chess AI - Enhanced Dark Theme
Pygame-based graphical user interface with:
- Smooth piece animations
- Modern dark theme
- Player avatars
- Interactive move selection via click/drag

"""

import pygame
import chess
import numpy as np
import os
import sys
import math
from typing import Optional, Tuple, List
from pathlib import Path
from chess_model import ChessNet, load_model, create_model
from board_encoding import board_to_tensor, move_to_index, index_to_move, get_legal_move_mask
from mcts import MCTS, MCTSConfig


# ============== COLORS (Dark Theme) ==============

LIGHT_SQUARE = (240, 217, 181)
DARK_SQUARE = (181, 136, 99)

# Highlight colors

HIGHLIGHT_LIGHT = (205, 210, 106)
HIGHLIGHT_DARK = (170, 162, 58)
SELECTED_LIGHT = (247, 247, 105)
SELECTED_DARK = (187, 203, 43)
LAST_MOVE_LIGHT = (205, 210, 106)
LAST_MOVE_DARK = (170, 162, 58)
CHECK_COLOR = (235, 64, 52)

# Dark theme UI colors
PANEL_BG = (32, 32, 32)
PANEL_SECONDARY = (45, 45, 45)
PANEL_BORDER = (60, 60, 60)
TEXT_PRIMARY = (255, 255, 255)
TEXT_SECONDARY = (200, 200, 200)
TEXT_MUTED = (140, 140, 140)
BUTTON_BG = (20, 20, 20)
BUTTON_HOVER = (35, 35, 35)
BUTTON_TEXT = (255, 255, 255)
BUTTON_SECONDARY = (15, 15, 15)
BUTTON_SECONDARY_HOVER = (30, 30, 30)
BUTTON_BORDER = (80, 80, 80)
EVAL_BAR_WHITE = (255, 255, 255)
EVAL_BAR_BLACK = (40, 40, 40)
MOVE_HISTORY_BG = (25, 25, 25)
ACCENT_GREEN = (76, 175, 80)
ACCENT_BLUE = (66, 165, 245)
AVATAR_BG_PLAYER = (76, 175, 80)
AVATAR_BG_AI = (156, 39, 176)

# Piece symbols (Unicode chess pieces)
PIECE_UNICODE = {
    'P': '♙', 'N': '♘', 'B': '♗', 'R': '♖', 'Q': '♕', 'K': '♔',
    'p': '♟', 'n': '♞', 'b': '♝', 'r': '♜', 'q': '♛', 'k': '♚'
}


class Animation:
    """Handles smooth piece movement animations."""
    
    def __init__(self, duration_ms: int = 150):
        self.duration = duration_ms
        self.active = False
        self.start_time = 0
        self.start_pos = (0, 0)
        self.end_pos = (0, 0)
        self.piece_symbol = None
    
    def start(self, piece_symbol: str, start_pos: Tuple[int, int], end_pos: Tuple[int, int]):
        """Start a new animation."""
        self.active = True
        self.start_time = pygame.time.get_ticks()
        self.start_pos = start_pos
        self.end_pos = end_pos
        self.piece_symbol = piece_symbol
    
    def update(self) -> Tuple[bool, Optional[Tuple[int, int]]]:
        """Update animation state."""
        if not self.active:
            return False, None
        
        elapsed = pygame.time.get_ticks() - self.start_time
        progress = min(1.0, elapsed / self.duration)
        
        # Ease out cubic for smooth deceleration
        progress = 1 - (1 - progress) ** 3
        
        if progress >= 1.0:
            self.active = False
            return False, self.end_pos
        
        current_x = self.start_pos[0] + (self.end_pos[0] - self.start_pos[0]) * progress
        current_y = self.start_pos[1] + (self.end_pos[1] - self.start_pos[1]) * progress
        
        return True, (int(current_x), int(current_y))


class ChessGUI:
    """
    Enhanced Pygame-based GUI for playing chess against BetaZero AI.
    Features smooth animations and modern dark theme.
    """
    
    def __init__(
        self,
        model: Optional[ChessNet] = None,
        use_mcts: bool = False,
        mcts_simulations: int = 100,
        square_size: int = 80,
        device: str = 'cpu',
        player_color: chess.Color = chess.WHITE
    ):
        self.model = model
        self.use_mcts = use_mcts
        self.mcts_simulations = mcts_simulations
        self.square_size = square_size
        self.device = device
        self.player_color = player_color
        
        # Board dimensions
        self.board_size = square_size * 8
        self.panel_width = 320
        self.window_width = self.board_size + self.panel_width
        self.window_height = self.board_size
        
        # Initialize Pygame
        pygame.init()
        pygame.display.set_caption("BetaZero Chess")
        self.screen = pygame.display.set_mode((self.window_width, self.window_height))
        self.clock = pygame.time.Clock()
        
        # Load fonts
        pygame.font.init()
        try:
            self.piece_font = pygame.font.SysFont('segoeuisymbol', int(square_size * 0.85))
            self.title_font = pygame.font.SysFont('segoeui', 28, bold=True)
            self.text_font = pygame.font.SysFont('segoeui', 16)
            self.small_font = pygame.font.SysFont('segoeui', 14)
            self.move_font = pygame.font.SysFont('consolas', 13)
            self.coord_font = pygame.font.SysFont('segoeui', 11, bold=True)
            self.avatar_font = pygame.font.SysFont('segoeui', 20, bold=True)
            self.name_font = pygame.font.SysFont('segoeui', 15, bold=True)
        except:
            self.piece_font = pygame.font.SysFont('arial', int(square_size * 0.85))
            self.title_font = pygame.font.SysFont('arial', 28, bold=True)
            self.text_font = pygame.font.SysFont('arial', 16)
            self.small_font = pygame.font.SysFont('arial', 14)
            self.move_font = pygame.font.SysFont('courier', 13)
            self.coord_font = pygame.font.SysFont('arial', 11, bold=True)
            self.avatar_font = pygame.font.SysFont('arial', 20, bold=True)
            self.name_font = pygame.font.SysFont('arial', 15, bold=True)
        
        # Animation
        self.animation = Animation(duration_ms=150)
        
        # Game state
        self.board = chess.Board()
        self.selected_square: Optional[int] = None
        self.legal_moves_from_selected: List[chess.Move] = []
        self.last_move: Optional[chess.Move] = None
        self.move_history: List[str] = []
        self.game_over = False
        self.ai_thinking = False
        self.dragging = False
        self.drag_piece = None
        self.drag_pos = (0, 0)
        self.drag_start_square = None
        
        # Initialize MCTS if needed
        if self.model is not None and self.use_mcts:
            config = MCTSConfig(num_simulations=mcts_simulations)
            self.mcts = MCTS(self.model, config, device)
        else:
            self.mcts = None
        
        # AI evaluation display
        self.ai_value = 0.0
        
        # Player names
        self.player_name = "You"
        self.ai_name = "BetaZero"
    
    def square_to_coords(self, square: int) -> Tuple[int, int]:
        """Convert chess square to screen coordinates."""
        file = square % 8
        rank = square // 8
        
        if self.player_color == chess.BLACK:
            file = 7 - file
            rank = 7 - rank
        else:
            rank = 7 - rank
        
        x = file * self.square_size
        y = rank * self.square_size
        
        return x, y
    
    def coords_to_square(self, x: int, y: int) -> Optional[int]:
        """Convert screen coordinates to chess square."""
        if x < 0 or x >= self.board_size or y < 0 or y >= self.board_size:
            return None
        
        file = x // self.square_size
        rank = 7 - (y // self.square_size)
        
        if self.player_color == chess.BLACK:
            file = 7 - file
            rank = 7 - rank
        
        return rank * 8 + file
    
    def get_square_color(self, square: int, is_light: bool) -> Tuple[int, int, int]:
        """Get the color for a square based on its state."""
        if self.last_move and (square == self.last_move.from_square or 
                               square == self.last_move.to_square):
            return HIGHLIGHT_LIGHT if is_light else HIGHLIGHT_DARK
        
        if square == self.selected_square:
            return SELECTED_LIGHT if is_light else SELECTED_DARK
        
        return LIGHT_SQUARE if is_light else DARK_SQUARE
    
    def draw_board(self):
        """Draw the chess board."""
        for square in chess.SQUARES:
            x, y = self.square_to_coords(square)
            file = square % 8
            rank = square // 8
            is_light = (file + rank) % 2 == 1
            
            color = self.get_square_color(square, is_light)
            pygame.draw.rect(self.screen, color, (x, y, self.square_size, self.square_size))
        
        # Draw check highlight
        if self.board.is_check():
            king_square = self.board.king(self.board.turn)
            if king_square is not None:
                x, y = self.square_to_coords(king_square)
                for i in range(3, 0, -1):
                    alpha = 100 - i * 25
                    s = pygame.Surface((self.square_size, self.square_size), pygame.SRCALPHA)
                    pygame.draw.rect(s, (*CHECK_COLOR, alpha), (0, 0, self.square_size, self.square_size))
                    self.screen.blit(s, (x, y))
        
        # Draw legal move indicators
        for move in self.legal_moves_from_selected:
            x, y = self.square_to_coords(move.to_square)
            
            s = pygame.Surface((self.square_size, self.square_size), pygame.SRCALPHA)
            
            if self.board.piece_at(move.to_square) is not None:
                pygame.draw.circle(s, (0, 0, 0, 50), 
                                 (self.square_size // 2, self.square_size // 2),
                                 self.square_size // 2 - 4, 5)
            else:
                pygame.draw.circle(s, (0, 0, 0, 50),
                                 (self.square_size // 2, self.square_size // 2),
                                 self.square_size // 6)
            
            self.screen.blit(s, (x, y))
    
    def draw_coordinates(self):
        """Draw file and rank labels."""
        files = 'abcdefgh'
        ranks = '12345678'
        
        if self.player_color == chess.BLACK:
            files = files[::-1]
            ranks = ranks[::-1]
        
        for i in range(8):
            is_light = i % 2 == 1
            coord_color = DARK_SQUARE if is_light else LIGHT_SQUARE
            
            label = self.coord_font.render(files[i], True, coord_color)
            x = (i + 1) * self.square_size - 10
            y = self.board_size - 14
            self.screen.blit(label, (x, y))
            
            is_light_rank = (7 - i) % 2 == 1
            coord_color_rank = DARK_SQUARE if is_light_rank else LIGHT_SQUARE
            label = self.coord_font.render(ranks[7-i], True, coord_color_rank)
            x = 3
            y = i * self.square_size + 2
            self.screen.blit(label, (x, y))
    
    def draw_piece_at(self, piece_symbol: str, x: int, y: int):
        """Draw a chess piece at the given position."""
        unicode_piece = PIECE_UNICODE.get(piece_symbol, '')
        if not unicode_piece:
            return
        
        # Determine colors
        is_white = piece_symbol.isupper()
        fill_color = (255, 255, 255) if is_white else (0, 0, 0)
        outline_color = (0, 0, 0) if is_white else (255, 255, 255)
        
        # Draw outline for better visibility
        for dx, dy in [(-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            outline = self.piece_font.render(unicode_piece, True, outline_color)
            outline_rect = outline.get_rect(
                center=(x + self.square_size // 2 + dx, y + self.square_size // 2 + dy)
            )
            self.screen.blit(outline, outline_rect)
        
        # Draw piece
        piece_surface = self.piece_font.render(unicode_piece, True, fill_color)
        piece_rect = piece_surface.get_rect(
            center=(x + self.square_size // 2, y + self.square_size // 2)
        )
        self.screen.blit(piece_surface, piece_rect)
    
    def draw_pieces(self):
        """Draw the chess pieces with animation support."""
        for square in chess.SQUARES:
            # Skip if this square is being animated
            if self.animation.active and self.last_move and square == self.last_move.to_square:
                continue
            # Skip if being dragged
            if self.dragging and square == self.drag_start_square:
                continue
            
            piece = self.board.piece_at(square)
            if piece is not None:
                x, y = self.square_to_coords(square)
                self.draw_piece_at(piece.symbol(), x, y)
        
        # Draw animating piece
        if self.animation.active:
            is_animating, pos = self.animation.update()
            if is_animating and pos and self.animation.piece_symbol:
                self.draw_piece_at(self.animation.piece_symbol, pos[0], pos[1])
        
        # Draw dragged piece
        if self.dragging and self.drag_piece:
            x = self.drag_pos[0] - self.square_size // 2
            y = self.drag_pos[1] - self.square_size // 2
            self.draw_piece_at(self.drag_piece, x, y)
    
    def draw_avatar(self, x: int, y: int, is_ai: bool, is_active: bool):
        """Draw a player avatar."""
        size = 45
        
        # Background circle
        bg_color = AVATAR_BG_AI if is_ai else AVATAR_BG_PLAYER
        if not is_active:
            bg_color = tuple(c // 2 for c in bg_color)
        
        pygame.draw.circle(self.screen, bg_color, (x + size // 2, y + size // 2), size // 2)
        
        # Icon
        if is_ai:
            # Robot icon
            icon_color = (255, 255, 255)
            # Head
            pygame.draw.rect(self.screen, icon_color, (x + 12, y + 10, 21, 18), border_radius=3)
            # Eyes
            pygame.draw.circle(self.screen, bg_color, (x + 18, y + 18), 3)
            pygame.draw.circle(self.screen, bg_color, (x + 27, y + 18), 3)
            # Antenna
            pygame.draw.line(self.screen, icon_color, (x + 22, y + 10), (x + 22, y + 5), 2)
            pygame.draw.circle(self.screen, icon_color, (x + 22, y + 5), 3)
            # Body
            pygame.draw.rect(self.screen, icon_color, (x + 14, y + 30, 17, 10), border_radius=2)
        else:
            # Human icon
            icon_color = (255, 255, 255)
            # Head
            pygame.draw.circle(self.screen, icon_color, (x + 22, y + 14), 8)
            # Body
            pygame.draw.ellipse(self.screen, icon_color, (x + 10, y + 24, 25, 18))
        
        # Active indicator (green dot)
        if is_active:
            pygame.draw.circle(self.screen, (76, 175, 80), (x + size - 5, y + size - 5), 6)
            pygame.draw.circle(self.screen, PANEL_BG, (x + size - 5, y + size - 5), 6, 2)
    
    def draw_player_card(self, x: int, y: int, name: str, is_ai: bool, is_turn: bool, captured: List[str]):
        """Draw a player information card."""
        card_width = self.panel_width - 40
        card_height = 70
        
        # Card background
        card_color = PANEL_SECONDARY if is_turn else (38, 38, 38)
        pygame.draw.rect(self.screen, card_color, (x, y, card_width, card_height), border_radius=8)
        
        # Border if active
        if is_turn:
            pygame.draw.rect(self.screen, ACCENT_GREEN, (x, y, card_width, card_height), 2, border_radius=8)
        
        # Avatar
        self.draw_avatar(x + 10, y + 12, is_ai, is_turn)
        
        # Name
        name_surface = self.name_font.render(name, True, TEXT_PRIMARY if is_turn else TEXT_SECONDARY)
        self.screen.blit(name_surface, (x + 65, y + 12))
        
        # Status
        if is_turn:
            status = "Thinking..." if (is_ai and self.ai_thinking) else "Your turn" if not is_ai else "Playing..."
            status_color = ACCENT_BLUE if self.ai_thinking else ACCENT_GREEN
        else:
            status = "Waiting"
            status_color = TEXT_MUTED
        
        status_surface = self.small_font.render(status, True, status_color)
        self.screen.blit(status_surface, (x + 65, y + 32))
        
        # Captured pieces
        if captured:
            captured_str = ''.join(captured[:8])
            captured_surface = self.small_font.render(captured_str, True, TEXT_MUTED)
            self.screen.blit(captured_surface, (x + 65, y + 50))
    
    def get_captured_pieces(self, color: chess.Color) -> List[str]:
        """Get list of pieces captured by the given color."""
        start_pieces = {'P': 8, 'N': 2, 'B': 2, 'R': 2, 'Q': 1}
        current_pieces = {'P': 0, 'N': 0, 'B': 0, 'R': 0, 'Q': 0}
        
        opponent_color = not color
        for square in chess.SQUARES:
            piece = self.board.piece_at(square)
            if piece and piece.color == opponent_color:
                piece_char = piece.symbol().upper()
                if piece_char in current_pieces:
                    current_pieces[piece_char] += 1
        
        captured = []
        piece_order = ['Q', 'R', 'B', 'N', 'P']
        unicode_map = {'P': '♟', 'N': '♞', 'B': '♝', 'R': '♜', 'Q': '♛'} if color == chess.WHITE else {'P': '♙', 'N': '♘', 'B': '♗', 'R': '♖', 'Q': '♕'}
        
        for piece in piece_order:
            diff = start_pieces[piece] - current_pieces[piece]
            for _ in range(diff):
                captured.append(unicode_map[piece])
        
        return captured
    
    def draw_eval_bar(self, x: int, y: int, width: int, height: int):
        """Draw the evaluation bar."""
        pygame.draw.rect(self.screen, EVAL_BAR_BLACK, (x, y, width, height), border_radius=4)
        
        white_portion = (self.ai_value + 1) / 2
        white_portion = max(0.05, min(0.95, white_portion))
        
        white_height = int(height * (1 - white_portion))
        pygame.draw.rect(self.screen, EVAL_BAR_WHITE, 
                        (x, y + white_height, width, height - white_height),
                        border_radius=4 if white_height < 5 else 0)
        
        if white_height > 5:
            pygame.draw.rect(self.screen, EVAL_BAR_BLACK, (x, y, width, 5), border_radius=4)
    
    def draw_button(self, rect: pygame.Rect, text: str, primary: bool = True) -> pygame.Rect:
        """Draw a button and return its rect."""
        mouse_pos = pygame.mouse.get_pos()
        is_hovered = rect.collidepoint(mouse_pos)
        
        if primary:
            color = BUTTON_HOVER if is_hovered else BUTTON_BG
        else:
            color = BUTTON_SECONDARY_HOVER if is_hovered else BUTTON_SECONDARY
        
        pygame.draw.rect(self.screen, color, rect, border_radius=6)
        pygame.draw.rect(self.screen, BUTTON_BORDER, rect, 1, border_radius=6)
        
        text_surface = self.small_font.render(text, True, BUTTON_TEXT)
        text_rect = text_surface.get_rect(center=rect.center)
        self.screen.blit(text_surface, text_rect)
        
        return rect
    
    def draw_panel(self) -> Tuple[pygame.Rect, pygame.Rect, pygame.Rect]:
        """Draw the side panel with game info and controls."""
        panel_x = self.board_size
        
        pygame.draw.rect(self.screen, PANEL_BG, (panel_x, 0, self.panel_width, self.window_height))
        
        y_offset = 15
        content_x = panel_x + 20
        content_width = self.panel_width - 40
        
        # Title
        title = self.title_font.render("β BetaZero", True, TEXT_PRIMARY)
        self.screen.blit(title, (content_x, y_offset))
        y_offset += 38
        
        subtitle = self.small_font.render("Chess AI Engine", True, TEXT_MUTED)
        self.screen.blit(subtitle, (content_x, y_offset))
        y_offset += 30
        
        pygame.draw.line(self.screen, PANEL_BORDER, (content_x, y_offset), 
                        (panel_x + self.panel_width - 20, y_offset), 1)
        y_offset += 15
        
        # Player cards setup
        if self.player_color == chess.WHITE:
            top_is_ai = True
            top_name = self.ai_name
            top_turn = self.board.turn == chess.BLACK
            top_captured = self.get_captured_pieces(chess.BLACK)
            
            bottom_is_ai = False
            bottom_name = self.player_name
            bottom_turn = self.board.turn == chess.WHITE
            bottom_captured = self.get_captured_pieces(chess.WHITE)
        else:
            top_is_ai = False
            top_name = self.player_name
            top_turn = self.board.turn == chess.WHITE
            top_captured = self.get_captured_pieces(chess.WHITE)
            
            bottom_is_ai = True
            bottom_name = self.ai_name
            bottom_turn = self.board.turn == chess.BLACK
            bottom_captured = self.get_captured_pieces(chess.BLACK)
        
        self.draw_player_card(content_x, y_offset, top_name, top_is_ai, top_turn, top_captured)
        y_offset += 85
        
        if self.model is not None:
            eval_y = y_offset
            self.draw_eval_bar(content_x, eval_y, 15, 120)
            
            eval_str = f"{self.ai_value:+.2f}"
            eval_surface = self.small_font.render(eval_str, True, TEXT_MUTED)
            self.screen.blit(eval_surface, (content_x + 25, eval_y + 50))
            
            y_offset += 130
        
        history_label = self.small_font.render("Moves", True, TEXT_SECONDARY)
        self.screen.blit(history_label, (content_x, y_offset))
        y_offset += 22
        
        history_height = 130
        history_rect = pygame.Rect(content_x, y_offset, content_width, history_height)
        pygame.draw.rect(self.screen, MOVE_HISTORY_BG, history_rect, border_radius=6)
        
        displayed_moves = self.move_history[-20:]
        move_y = y_offset + 8
        
        for i in range(0, len(displayed_moves), 2):
            move_num = (len(self.move_history) - len(displayed_moves) + i) // 2 + 1
            white_move = displayed_moves[i] if i < len(displayed_moves) else ""
            black_move = displayed_moves[i+1] if i+1 < len(displayed_moves) else ""
            
            num_surface = self.move_font.render(f"{move_num}.", True, TEXT_MUTED)
            self.screen.blit(num_surface, (content_x + 8, move_y))
            
            white_surface = self.move_font.render(white_move, True, TEXT_PRIMARY)
            self.screen.blit(white_surface, (content_x + 35, move_y))
            
            black_surface = self.move_font.render(black_move, True, TEXT_PRIMARY)
            self.screen.blit(black_surface, (content_x + 100, move_y))
            
            move_y += 18
            if move_y > y_offset + history_height - 15:
                break
        
        y_offset += history_height + 15
        
        self.draw_player_card(content_x, y_offset, bottom_name, bottom_is_ai, bottom_turn, bottom_captured)
        y_offset += 85
        
        if self.game_over:
            result = self.board.result()
            if result == '1-0':
                msg = "White wins!" if self.player_color == chess.WHITE else "You lost!"
                msg_color = ACCENT_GREEN if self.player_color == chess.WHITE else (255, 100, 100)
            elif result == '0-1':
                msg = "Black wins!" if self.player_color == chess.BLACK else "You lost!"
                msg_color = ACCENT_GREEN if self.player_color == chess.BLACK else (255, 100, 100)
            else:
                msg = "Draw!"
                msg_color = TEXT_SECONDARY
            
            msg_surface = self.text_font.render(msg, True, msg_color)
            msg_rect = msg_surface.get_rect(centerx=panel_x + self.panel_width // 2, top=y_offset)
            self.screen.blit(msg_surface, msg_rect)
            y_offset += 30
        
        button_y = self.window_height - 100
        button_width = (content_width - 10) // 2
        button_height = 38
        
        new_game_rect = pygame.Rect(content_x, button_y, button_width, button_height)
        self.draw_button(new_game_rect, "New Game", primary=True)
        
        flip_rect = pygame.Rect(content_x + button_width + 10, button_y, button_width, button_height)
        self.draw_button(flip_rect, "Flip Board", primary=False)
        
        undo_rect = pygame.Rect(content_x, button_y + button_height + 10, content_width, button_height)
        self.draw_button(undo_rect, "Undo Move", primary=False)
        
        return new_game_rect, flip_rect, undo_rect
    
    def get_ai_move(self) -> Optional[chess.Move]:
        """Get move from AI."""
        if self.model is None:
            legal_moves = list(self.board.legal_moves)
            if legal_moves:
                return np.random.choice(legal_moves)
            return None
        
        if self.use_mcts and self.mcts is not None:
            move, policy, value = self.mcts.select_move(
                self.board,
                temperature=0.1,
                move_number=self.board.fullmove_number
            )
            self.ai_value = value
            return move
        else:
            board_tensor = board_to_tensor(self.board)
            legal_mask = get_legal_move_mask(self.board)
            
            move_idx, policy, value = self.model.select_move(
                board_tensor,
                legal_mask,
                temperature=0.1,
                device=self.device
            )
            
            self.ai_value = value
            return index_to_move(move_idx, self.board)
    
    def make_move(self, move: chess.Move, animate: bool = True):
        """Make a move on the board with optional animation."""
        piece = self.board.piece_at(move.from_square)
        
        if animate and piece:
            start_pos = self.square_to_coords(move.from_square)
            end_pos = self.square_to_coords(move.to_square)
            self.animation.start(piece.symbol(), start_pos, end_pos)
        
        san = self.board.san(move)
        self.move_history.append(san)
        
        self.board.push(move)
        self.last_move = move
        
        self.selected_square = None
        self.legal_moves_from_selected = []
        
        if self.board.is_game_over():
            self.game_over = True
    
    def handle_square_click(self, square: int):
        """Handle click on a square."""
        piece = self.board.piece_at(square)
        
        if self.selected_square is not None:
            move = None
            for legal_move in self.legal_moves_from_selected:
                if legal_move.to_square == square:
                    move = legal_move
                    break
            
            if move is not None:
                moving_piece = self.board.piece_at(self.selected_square)
                if (moving_piece and moving_piece.piece_type == chess.PAWN and
                    (square // 8 == 7 or square // 8 == 0)):
                    move = chess.Move(self.selected_square, square, promotion=chess.QUEEN)
                
                self.make_move(move)
                return
            
            if piece is not None and piece.color == self.board.turn:
                self.selected_square = square
                self.legal_moves_from_selected = [
                    m for m in self.board.legal_moves if m.from_square == square
                ]
                return
            
            self.selected_square = None
            self.legal_moves_from_selected = []
        
        elif piece is not None and piece.color == self.board.turn:
            if self.board.turn == self.player_color:
                self.selected_square = square
                self.legal_moves_from_selected = [
                    m for m in self.board.legal_moves if m.from_square == square
                ]
    
    def new_game(self):
        """Start a new game."""
        self.board = chess.Board()
        self.selected_square = None
        self.legal_moves_from_selected = []
        self.last_move = None
        self.move_history = []
        self.game_over = False
        self.ai_value = 0.0
        self.animation.active = False
    
    def flip_board(self):
        """Flip the board perspective."""
        self.player_color = not self.player_color
        self.selected_square = None
        self.legal_moves_from_selected = []
    
    def undo_move(self):
        """Undo the last move (or two if it's player's turn after AI moved)."""
        if not self.board.move_stack:
            return
        
        # If it's player's turn, undo both AI's last move and player's last move
        # If it's AI's turn, just undo player's last move
        if self.board.turn == self.player_color:
            # It's player's turn, undo AI's move (1 move)
            moves_to_undo = 1
        else:
            # It's AI's turn, undo player's move and AI's previous move (2 moves)
            moves_to_undo = min(2, len(self.board.move_stack))
        
        for _ in range(moves_to_undo):
            if self.board.move_stack:
                self.board.pop()
                if self.move_history:
                    self.move_history.pop()
        
        self.last_move = self.board.peek() if self.board.move_stack else None
        self.game_over = False
        self.selected_square = None
        self.legal_moves_from_selected = []
        self.ai_thinking = False
    
    def get_button_rects(self) -> Tuple[pygame.Rect, pygame.Rect, pygame.Rect]:
        """Get button rectangles for click detection."""
        panel_x = self.board_size
        content_x = panel_x + 20
        content_width = self.panel_width - 40
        button_width = (content_width - 10) // 2
        button_height = 38
        button_y = self.window_height - 100
        
        new_game_rect = pygame.Rect(content_x, button_y, button_width, button_height)
        flip_rect = pygame.Rect(content_x + button_width + 10, button_y, button_width, button_height)
        undo_rect = pygame.Rect(content_x, button_y + button_height + 10, content_width, button_height)
        
        return new_game_rect, flip_rect, undo_rect
    
    def run(self):
        """Main game loop."""
        running = True
        
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        x, y = event.pos
                        
                        new_game_rect, flip_rect, undo_rect = self.get_button_rects()
                        
                        if new_game_rect.collidepoint(x, y):
                            self.new_game()
                        elif flip_rect.collidepoint(x, y):
                            self.flip_board()
                        elif undo_rect.collidepoint(x, y):
                            self.undo_move()
                        elif not self.game_over and self.board.turn == self.player_color and not self.animation.active:
                            square = self.coords_to_square(x, y)
                            if square is not None:
                                piece = self.board.piece_at(square)
                                if piece and piece.color == self.board.turn:
                                    self.dragging = True
                                    self.drag_piece = piece.symbol()
                                    self.drag_pos = (x, y)
                                    self.drag_start_square = square
                                    self.selected_square = square
                                    self.legal_moves_from_selected = [
                                        m for m in self.board.legal_moves if m.from_square == square
                                    ]
                                else:
                                    self.handle_square_click(square)
                
                elif event.type == pygame.MOUSEBUTTONUP:
                    if event.button == 1 and self.dragging:
                        x, y = event.pos
                        target_square = self.coords_to_square(x, y)
                        
                        if target_square is not None and target_square != self.drag_start_square:
                            for move in self.legal_moves_from_selected:
                                if move.to_square == target_square:
                                    if (self.board.piece_at(self.drag_start_square).piece_type == chess.PAWN and
                                        (target_square // 8 == 7 or target_square // 8 == 0)):
                                        move = chess.Move(self.drag_start_square, target_square, promotion=chess.QUEEN)
                                    self.make_move(move, animate=False)
                                    break
                        
                        self.dragging = False
                        self.drag_piece = None
                        self.drag_start_square = None
                
                elif event.type == pygame.MOUSEMOTION:
                    if self.dragging:
                        self.drag_pos = event.pos
            
            # AI move
            if (not self.game_over and 
                self.board.turn != self.player_color and 
                not self.ai_thinking and
                not self.animation.active):
                self.ai_thinking = True
                self.draw()
                pygame.display.flip()
                
                move = self.get_ai_move()
                if move is not None:
                    self.make_move(move, animate=True)
                
                self.ai_thinking = False
            
            self.draw()
            pygame.display.flip()
            self.clock.tick(60)
        
        pygame.quit()
    
    def draw(self):
        """Draw the entire screen."""
        self.screen.fill(PANEL_BG)
        self.draw_board()
        self.draw_coordinates()
        self.draw_pieces()
        self.draw_panel()


def play_chess(
    model_path: Optional[str] = None,
    model_size: str = 'medium',
    use_mcts: bool = False,
    mcts_simulations: int = 100,
    player_color: str = 'white',
    device: Optional[str] = None
):
    """Launch the chess GUI to play against the AI."""
    if device is None:
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model = None
    if model_path is not None and os.path.exists(model_path):
        print(f"Loading model from {model_path}")
        model = load_model(model_path, device)
    else:
        print("No model found - AI will make random moves")
    
    color = chess.WHITE if player_color.lower() == 'white' else chess.BLACK
    
    gui = ChessGUI(
        model=model,
        use_mcts=use_mcts,
        mcts_simulations=mcts_simulations,
        device=device,
        player_color=color
    )
    
    print("\nStarting BetaZero Chess...")
    print(f"You are playing as {'White' if color == chess.WHITE else 'Black'}")
    print("\nControls:")
    print("  - Click or drag pieces to move")
    print("  - Green dots show legal moves")
    print("  - Use buttons to start new game, flip board, or undo")
    
    gui.run()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Play chess against BetaZero AI")
    parser.add_argument("--model", type=str, default=None, help="Path to trained model")
    parser.add_argument("--mcts", action="store_true", help="Use MCTS for move selection")
    parser.add_argument("--simulations", type=int, default=100, help="MCTS simulations")
    parser.add_argument("--color", type=str, default="white", 
                       choices=["white", "black"], help="Your color")
    
    args = parser.parse_args()
    
    model_path = args.model
    if model_path is None:
        default_paths = ['checkpoints/best_model.pt', 'checkpoints/final_model.pt']
        for path in default_paths:
            if os.path.exists(path):
                model_path = path
                break
    
    play_chess(
        model_path=model_path,
        use_mcts=args.mcts,
        mcts_simulations=args.simulations,
        player_color=args.color
    )
