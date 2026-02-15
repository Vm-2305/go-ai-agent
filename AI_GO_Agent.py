import time
import random
from game.go import Board, opponent_color

class Agent1:
    """
    Optimized Alpha-Beta Agent for 'Simplified Go'.
    STRATEGY:
    1. Speed: Removed heavy influence calculations to maximize search depth.
    2. Tactics: Prioritizes liberties and stone safety (Atari detection).
    3. Rules Exploitation: Since legal moves are restricted to opponent liberties, 
       this agent focuses purely on contact fighting (Max liberties vs Min opponent liberties).
    """
    def __init__(self, color):
        self.color = color.upper()
        self.time_limit = 19.5  # Hard limit (buffer for safety)
        self.transposition_table = {}
        
    def get_action(self, board: Board):
        """
        Iterative Deepening Alpha-Beta Search.
        """
        start_time = time.time()

        
        legal_actions = board.get_legal_actions()
        if not legal_actions:
            return None
        if len(legal_actions) == 1:
            return legal_actions[0]

        best_move = random.choice(legal_actions)

        try:
            for depth in range(1, 20):
                if time.time() - start_time > 18.0: 
                    break

                score, move = self._alphabeta(
                    board, depth, -float('inf'), float('inf'), True, start_time
                )
                
                if move:
                    best_move = move

                
                if score > 50000:
                    break
                    
        except TimeoutError:
            pass
            
        return best_move

    def _alphabeta(self, board, depth, alpha, beta, maximizing, start_time):
        """
        Standard Alpha-Beta Pruning with Transposition Table and Time Checks.
        """
        if (depth % 2 == 0) and (time.time() - start_time > self.time_limit):
            raise TimeoutError

        board_hash = self._get_hash(board)
        if board_hash in self.transposition_table:
            entry = self.transposition_table[board_hash]
            if entry['depth'] >= depth:
                if entry['flag'] == 'exact':
                    return entry['score'], entry['move']
                elif entry['flag'] == 'lower':
                    alpha = max(alpha, entry['score'])
                elif entry['flag'] == 'upper':
                    beta = min(beta, entry['score'])
                if alpha >= beta:
                    return entry['score'], entry['move']

        if depth == 0 or board.winner:
            return self._evaluate(board), None

        legal_moves = board.get_legal_actions()
        if not legal_moves:
            return (-100000 if maximizing else 100000), None
            
        ordered_moves = self._order_moves(board, legal_moves, maximizing)
        
        best_move = ordered_moves[0]
        
        if maximizing:
            max_eval = -float('inf')
            for move in ordered_moves:
                next_board = board.generate_successor_state(move)
                eval_val, _ = self._alphabeta(next_board, depth - 1, alpha, beta, False, start_time)
                
                if eval_val > max_eval:
                    max_eval = eval_val
                    best_move = move
                alpha = max(alpha, eval_val)
                if beta <= alpha:
                    break
            
            self._store_tt(board_hash, max_eval, depth, best_move, alpha, beta)
            return max_eval, best_move
        
        else:
            min_eval = float('inf')
            for move in ordered_moves:
                next_board = board.generate_successor_state(move)
                eval_val, _ = self._alphabeta(next_board, depth - 1, alpha, beta, True, start_time)
                
                if eval_val < min_eval:
                    min_eval = eval_val
                    best_move = move
                beta = min(beta, eval_val)
                if beta <= alpha:
                    break
            
            self._store_tt(board_hash, min_eval, depth, best_move, alpha, beta)
            return min_eval, best_move

    def _evaluate(self, board):
        """
        Fast Heuristic Evaluation.
        High Positive Score = Good for Self.
        """
        if board.winner == self.color: return 100000
        if board.winner == opponent_color(self.color): return -100000

        my_color = self.color
        opp_color = opponent_color(self.color)
        
        my_groups = board.groups.get(my_color, [])
        opp_groups = board.groups.get(opp_color, [])
        
        my_stones = 0
        my_libs = 0
        my_dangerous_groups = 0
        
        for g in my_groups:
            my_stones += len(g.points)
            libs = len(g.liberties)
            my_libs += libs
            if libs <= 1: my_dangerous_groups += 1

        opp_stones = 0
        opp_libs = 0
        opp_dangerous_groups = 0
        
        for g in opp_groups:
            opp_stones += len(g.points)
            libs = len(g.liberties)
            opp_libs += libs
            if libs <= 1: opp_dangerous_groups += 1

        # 3. Scoring Formula
        # Weights:
        # Stones: 10 pts
        # Liberties: 5 pts (Liberties are "future potential")
        # Atari (Danger): Huge penalty/reward (500 pts)
        
        score = 0
        score += 10 * (my_stones - opp_stones)
        score += 5 * (my_libs - opp_libs)
        
        score += 500 * (opp_dangerous_groups - my_dangerous_groups)
        
        score -= 2 * (len(my_groups) - len(opp_groups))

        return score

    def _order_moves(self, board, moves, maximizing):
        """
        Sort moves to improve alpha-beta pruning.
        Top Priority: Capturing opponent stones or Saving own stones.
        """
        my_color = self.color if maximizing else opponent_color(self.color)
        opp_color = opponent_color(my_color)
        
        scored_moves = []
        
        opp_groups = board.groups.get(opp_color, [])
        my_groups = board.groups.get(my_color, [])
        
        kill_spots = set()
        for g in opp_groups:
            if len(g.liberties) == 1:
                kill_spots.update(g.liberties)
        
        save_spots = set()
        for g in my_groups:
            if len(g.liberties) == 1:
                save_spots.update(g.liberties)
                
        atari_spots = set()
        for g in opp_groups:
            if len(g.liberties) == 2:
                atari_spots.update(g.liberties)

        for move in moves:
            score = 0
            
            if move in kill_spots:
                score += 10000
                
            if move in save_spots:
                score += 5000
            
            if move in atari_spots:
                score += 1000
            
            scored_moves.append((score, move))
            
        scored_moves.sort(key=lambda x: x[0], reverse=True)
        return [m for s, m in scored_moves]

    def _get_hash(self, board):
        black_stones = frozenset(p for g in board.groups.get('BLACK', []) for p in g.points)
        white_stones = frozenset(p for g in board.groups.get('WHITE', []) for p in g.points)
        return (black_stones, white_stones, board.next)

    def _store_tt(self, board_hash, score, depth, move, alpha, beta):
        flag = 'exact'
        if score <= alpha: flag = 'upper'
        elif score >= beta: flag = 'lower'
        
        self.transposition_table[board_hash] = {
            'score': score,
            'depth': depth,
            'flag': flag,
            'move': move
        }
