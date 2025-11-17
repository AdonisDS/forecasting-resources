import math
from scipy.special import erfcinv

# ------------------------------------------------------------------
# --- USER INPUTS: EDIT THESE VALUES ---
# ------------------------------------------------------------------

# 1. Define the tournament bracket.
#    The list must contain a power of 2 players (e.g., 4, 8, 16, 32).
#    Each entry is a tuple: ("Player Name", Elo)
#    The order defines the Round 1 matchups:
#    - Player 1 vs. Player 2
#    - Player 3 vs. Player 4
#    - etc.
PLAYER_BRACKET = [
    ("Sindarov", 2728),
    ("Martinez", 2664.8),
    ("Yakubboev", 2697.4),
    ("Donchenko", 2664.4),
    ("Shankland", 2662.6),
    ("Esipenko", 2685.2),
    ("Wei Yi", 2756.8),
    ("Erigaisi", 2775.2),
]

# 2. Choose the distribution formula: "fide", "logistic", or "both"
DISTRIBUTION_CHOICE = "logistic"
# ------------------------------------------------------------------
# 3. Choose the tiebreak Elo factor (multiplier).
TIEBREAK_ELO_FACTOR = 0.75  # 0.75 means the Elo difference is reduced by 25% in tiebreaks
# ------------------------------------------------------------------


FIRST_MOVE_ADVANTAGE = 0.100  # In pawns
DRAW_ODDS_ADVANTAGE = 0.600  # In pawns

class EloCalculator:
    """
    Implements the full calculation logic from the Elo Win Probability Calculator,
    allowing a choice between 'fide' (normal) and 'logistic' (USCF) distributions.
    """
    
    def __init__(self, distribution_type="fide"):
        """
        Initializes the calculator with the chosen distribution.
        
        Args:
            distribution_type (str): "fide" (default) or "logistic".
        """
        self.FIDE_DENOMINATOR = (2000.0 / 7.0) * math.sqrt(2.0)
        
        if distribution_type.lower() == "logistic":
            self.eloFn = self.eloFn_logistic
            self.invEloFn = self.invEloFn_logistic
            self.distribution_name = "Logistic (USCF)"
        elif distribution_type.lower() == "fide":
            self.eloFn = self.eloFn_fide
            self.invEloFn = self.invEloFn_fide
            self.distribution_name = "Normal (FIDE)"
        else:
            raise ValueError("Invalid distribution_type. Choose 'fide' or 'logistic'.")
        
        self.match_prob_cache = {}

    # --- Core Distribution Functions ---

    def eloFn_fide(self, eloDiff):
        """
        FIDE's 'eloNormal' function using the normal distribution (erfc).
        """
        return math.erfc(-eloDiff / self.FIDE_DENOMINATOR) / 2.0

    def invEloFn_fide(self, p):
        """
        Inverse of the FIDE eloFn, using scipy's erfcinv.
        """
        p_clamped = max(1e-15, min(1.0 - 1e-15, p))
        return -self.FIDE_DENOMINATOR * erfcinv(2.0 * p_clamped)

    def eloFn_logistic(self, eloDiff):
        """
        USCF's 'eloFn' using the logistic distribution.
        """
        return 1.0 / (1.0 + math.pow(10, -eloDiff / 400.0))

    def invEloFn_logistic(self, p):
        """
        Inverse of the logistic eloFn.
        """
        p_clamped = max(1e-15, min(1.0 - 1e-15, p))
        return -400.0 * math.log10((1.0 / p_clamped) - 1.0)

    # --- Pawn/Material Conversion ---

    def eloPerMaterialAtElo(self, elo):
        """
        This is the 'eloPerPawnAtElo' function derived from the 'Converter' class
        in the JS code.
        """
        return math.exp(elo / 1020.0) * 26.59

    # --- Draw-Adjusted Elo Calculations ---

    def addElo(self, diff, delta):
        """
        Direct Python translation of the addElo JS function.
        """
        if diff * delta >= 0:  # Same sign, or one is zero
            return diff + delta
        else:
            if diff > 0:
                val = 2 * self.eloFn(-diff) - self.eloFn(-diff + delta)
                return -self.invEloFn(val)
            else:
                val = 2 * self.eloFn(diff) - self.eloFn(diff - delta)
                return self.invEloFn(val)

    def shiftedDiffs(self, rating1, rating2, firstMove):
        """
        Direct Python translation of the shiftedDiffs JS function.
        """
        diff = float(rating1 - rating2)
        ave = (rating1 + rating2) / 2.0
        
        eloPerPawn = self.eloPerMaterialAtElo(ave)
        c1 = eloPerPawn * FIRST_MOVE_ADVANTAGE
        c2 = eloPerPawn * DRAW_ODDS_ADVANTAGE

        if firstMove == "player1":
            diffW = self.addElo(diff, c1 - c2)
            diffWD = self.addElo(diff, c1 + c2)
            return [diffW, diffWD]
        elif firstMove == "player2":
            diffW = self.addElo(diff, -c1 - c2)
            diffWD = self.addElo(diff, -c1 + c2)
            return [diffW, diffWD]
        else:
            return [float('nan'), float('nan')]

    
    def eloDiff(self, rating1, rating2, firstMove):
        """
        Calculates the *adjusted* Elo difference, which accounts for
        first-move and draw-odds advantages.
        """
        diff = float(rating1 - rating2)
        if firstMove == "random":
            return diff 

        diffs = self.shiftedDiffs(rating1, rating2, firstMove)
        
        if diffs[0] > 0:
            val = (self.eloFn(-diffs[0]) + self.eloFn(-diffs[1])) / 2.0
            return -self.invEloFn(val)
        else:
            val = (self.eloFn(diffs[0]) + self.eloFn(diffs[1])) / 2.0
            return self.invEloFn(val)

    def drawProb(self, rating1, rating2, firstMove):
        """
        Direct Python translation of the (new) drawProb JS function.
        """
        if firstMove == "random":
            prob1 = self.drawProb(rating1, rating2, "player1")
            prob2 = self.drawProb(rating1, rating2, "player2")
            return (prob1 + prob2) / 2.0
        
        diffs = self.shiftedDiffs(rating1, rating2, firstMove)
        return self.eloFn(diffs[1]) - self.eloFn(diffs[0])

    def calculate_single_game_probs(self, rating1, rating2, firstMove="random"):
        """
        Calculates the final win/loss/draw probabilities for a single game.
        """
        adjusted_elo_diff = self.eloDiff(rating1, rating2, firstMove)
        expected_score = self.eloFn(adjusted_elo_diff)
        draw_probability = self.drawProb(rating1, rating2, firstMove)
        
        win_probability = expected_score - 0.5 * draw_probability
        loss_probability = 1.0 - win_probability - draw_probability

        return {
            "win": win_probability,
            "draw": draw_probability,
            "loss": loss_probability
        }

    def get_match_win_prob(self, p1_elo, p2_elo):
        """
        Calculates the win probability for Player 1 in a "Best of 2 + Tiebreak"
        match. Uses caching to avoid re-calculating the same matchup.
        """
        # Create a unique key for the matchup, ensuring order doesn't matter
        if p1_elo < p2_elo:
            match_key = (p1_elo, p2_elo)
            is_p1_first = True
        else:
            match_key = (p2_elo, p1_elo)
            is_p1_first = False

        if match_key in self.match_prob_cache:
            prob = self.match_prob_cache[match_key]
            # If p1 is not the first player in the key, we need the inverse prob
            return prob if is_p1_first else (1.0 - prob)

        # --- If not cached, calculate ---
        # We always calculate from the perspective of the first player in the key
        elo1, elo2 = match_key
        
        # --- Game 1: Player 1 is White ---
        game1_probs = self.calculate_single_game_probs(elo1, elo2, "player1")
        p1_win_white = game1_probs["win"]
        p1_draw_white = game1_probs["draw"]
        p1_loss_white = game1_probs["loss"]
        
        # --- Game 2: Player 1 is Black (Player 2 is White) ---
        game2_probs = self.calculate_single_game_probs(elo1, elo2, "player2")
        p1_win_black = game2_probs["win"]
        p1_draw_black = game2_probs["draw"]
        p1_loss_black = game2_probs["loss"]
        
        # --- 2-Game Match Outcome Probabilities (Intermediate) ---
        p1_match_win_2game = (p1_win_white * p1_win_black) + \
                             (p1_win_white * p1_draw_black) + \
                             (p1_draw_white * p1_win_black)
                       
        p2_match_win_2game = (p1_loss_white * p1_loss_black) + \
                             (p1_loss_white * p1_draw_black) + \
                             (p1_draw_white * p1_loss_black)
                       
        match_draw_2game = (p1_draw_white * p1_draw_black) + \
                           (p1_win_white * p1_loss_black) + \
                           (p1_loss_white * p1_win_black)
                     
        # --- Tie-Breaker Game Probabilities ---
        raw_diff = elo1 - elo2
        tiebreak_diff = raw_diff * TIEBREAK_ELO_FACTOR # reduces or increases elo diff
        
        p1_win_tiebreak = self.eloFn(tiebreak_diff)
        
        # --- Final Match Probabilities (After Tiebreak) ---
        final_p1_win = p1_match_win_2game + (match_draw_2game * p1_win_tiebreak)
        final_p2_win = p2_match_win_2game + (match_draw_2game * (1.0 - p1_win_tiebreak))
        
        total_prob = final_p1_win + final_p2_win
        p1_win_normalized = final_p1_win / total_prob
        
        # Cache the result
        self.match_prob_cache[match_key] = p1_win_normalized
        
        return p1_win_normalized if is_p1_first else (1.0 - p1_win_normalized)

# --- Tournament Simulation ---

def is_power_of_two(n):
    """Checks if a number is a power of 2."""
    if n <= 0:
        return False
    return (n & (n - 1) == 0)

def calculate_round_probs(player_group_1, player_group_2, player_elos, prev_round_probs, calc):
    """
    Calculates the probability of each player in group 1 and 2
    winning their match and advancing to the next round.
    
    Args:
        player_group_1 (tuple): Names of players in the first half of the bracket.
        player_group_2 (tuple): Names of players in the second half.
        player_elos (dict): Elo ratings for all players.
        prev_round_probs (dict): Probabilities of each player reaching this round.
        calc (EloCalculator): The calculator instance.
        
    Returns:
        dict: New probabilities for each player to reach the *next* round.
    """
    next_round_probs = {}
    
    # Calculate for players from group 1
    for player in player_group_1:
        p_player_reaches_this_round = prev_round_probs.get(player, 0.0)
        if p_player_reaches_this_round == 0:
            next_round_probs[player] = 0
            continue
            
        # Sum of probabilities of winning against all possible opponents from group 2
        p_player_wins_match = 0.0
        for opponent in player_group_2:
            p_opponent_reaches_this_round = prev_round_probs.get(opponent, 0.0)
            if p_opponent_reaches_this_round == 0:
                continue
            
            p_player_beats_opponent = calc.get_match_win_prob(player_elos[player], player_elos[opponent])
            p_player_wins_match += p_opponent_reaches_this_round * p_player_beats_opponent
            
        next_round_probs[player] = p_player_reaches_this_round * p_player_wins_match

    # Calculate for players from group 2
    for player in player_group_2:
        p_player_reaches_this_round = prev_round_probs.get(player, 0.0)
        if p_player_reaches_this_round == 0:
            next_round_probs[player] = 0
            continue
            
        p_player_wins_match = 0.0
        for opponent in player_group_1:
            p_opponent_reaches_this_round = prev_round_probs.get(opponent, 0.0)
            if p_opponent_reaches_this_round == 0:
                continue
                
            p_player_beats_opponent = calc.get_match_win_prob(player_elos[player], player_elos[opponent])
            p_player_wins_match += p_opponent_reaches_this_round * p_player_beats_opponent

        next_round_probs[player] = p_player_reaches_this_round * p_player_wins_match
        
    return next_round_probs

def simulate_tournament(player_names, player_elos, dist_type):
    """
    Simulates a full knockout tournament iteratively.
    
    Returns:
        dict: A nested dictionary with results {player_name: {round_num: prob}}
        int: The number of rounds simulated
    """
    if not is_power_of_two(len(player_names)):
        raise ValueError("Number of players must be a power of 2.")

    calc = EloCalculator(distribution_type=dist_type)
    
    # Stores results by round number: {1: {player: prob}, 2: {player: prob}, ...}
    all_round_results = {}
    
    # Initialize probabilities for players entering Round 1
    # We use tuples of player names to represent groups
    current_player_groups = tuple((name,) for name in player_names)
    current_probs = {name: 1.0 for name in player_names}
    
    round_num = 1
    
    while len(current_player_groups) > 1:
        next_round_groups = []
        next_round_probs = {}
        
        # Process matchups for the current round
        for i in range(0, len(current_player_groups), 2):
            group1 = current_player_groups[i]
            group2 = current_player_groups[i+1]
            
            # Calculate win probabilities for all players in group1 vs group2
            round_win_probs = calculate_round_probs(group1, group2, player_elos, current_probs, calc)
            next_round_probs.update(round_win_probs)
            
            # Combine the two groups that just played
            next_round_groups.append(group1 + group2)
        
        # Store the probabilities for winning this round
        all_round_results[round_num] = next_round_probs
        
        # Prepare for the next iteration
        current_player_groups = tuple(next_round_groups)
        current_probs = next_round_probs
        round_num += 1

    return all_round_results, calc.distribution_name, round_num - 1

def print_results(player_names, player_elos, all_round_results, dist_name, num_rounds):
    """
    Helper function to print the final tournament simulation results
    in a formatted table, mapped to the requested columns.
    """
    print(f"\n--- Tournament Simulation Results ({dist_name}) ---")
    
    # Sort players by highest win probability first
    final_win_prob = all_round_results[num_rounds]
    sorted_players = sorted(player_names, key=lambda name: final_win_prob.get(name, 0.0), reverse=True)
    
    # --- Map results to the requested 4 columns ---
    # This logic handles tournaments of different sizes (4, 8, 16...)
    
    # Win R1 (Win first match)
    prob_win_r1 = all_round_results[1]
    
    # Reach SF (Prob of being in the final 4)
    # If 4 players, same as Win R1. If 8+, it's prob of winning R2.
    prob_reach_sf = all_round_results[num_rounds - 1] if num_rounds >= 2 else prob_win_r1
    if num_rounds == 3: # 8-player bracket
        prob_reach_sf = all_round_results[1] # Win R1 (QF) = Reach SF

    # Reach F (Prob of being in the final 2)
    prob_reach_f = all_round_results[num_rounds] if num_rounds == 1 else all_round_results[num_rounds - 1]
    if num_rounds == 3: # 8-player bracket
        prob_reach_f = all_round_results[2] # Win R2 (SF) = Reach F

    # Win F (Prob of winning the final)
    prob_win_f = all_round_results[num_rounds]
    
    print(f"{'Player':<25} | {'Elo':<8} | {'Win R1':<7} | {'Reach SF':<7} | {'Reach F':<7} | {'Win F':<7}")
    print("-" * 66)
    
    for name in sorted_players:
        elo = player_elos[name]
        r1 = prob_win_r1.get(name, 0.0) * 100
        sf = prob_reach_sf.get(name, 0.0) * 100
        f = prob_reach_f.get(name, 0.0) * 100
        win = prob_win_f.get(name, 0.0) * 100
        
        # Handle cases where players are eliminated before a round
        if r1 == 0: sf = 0.0
        if sf == 0: f = 0.0
        if f == 0: win = 0.0
        
        print(f"{name:<25} | {elo:<8.1f} | {r1:6.2f}% | {sf:6.2f}% | {f:6.2f}% | {win:6.2f}%")


# --- Main execution block ---
if __name__ == "__main__":
    
    print("--- Elo Tournament Simulator ---")
    
    try:
        # --- Process the single PLAYER_BRACKET input ---
        if not PLAYER_BRACKET:
            raise ValueError("The PLAYER_BRACKET list is empty.")
            
        # 1. Create the PLAYERS dictionary (for Elo lookup)
        PLAYERS = {name: elo for name, elo in PLAYER_BRACKET}
        
        # 2. Create the BRACKET_ORDER list (for simulation order)
        BRACKET_ORDER = [name for name, elo in PLAYER_BRACKET]
        # --- End of input processing ---

        # Validate player list
        if not is_power_of_two(len(BRACKET_ORDER)):
            raise ValueError(f"Number of players in PLAYER_BRACKET is {len(BRACKET_ORDER)}. It must be a power of 2 (e.g., 4, 8, 16, 32).")
        
        print(f"Simulating {len(BRACKET_ORDER)}-player tournament...")
        print(f"Match Format: Best of 2 + Tiebreak (25% Elo-diff reduction)")

        if DISTRIBUTION_CHOICE.lower() == "both":
            results_fide, name_fide, num_rounds_fide = simulate_tournament(BRACKET_ORDER, PLAYERS, "fide")
            print_results(BRACKET_ORDER, PLAYERS, results_fide, name_fide, num_rounds_fide)
            
            results_log, name_log, num_rounds_log = simulate_tournament(BRACKET_ORDER, PLAYERS, "logistic")
            print_results(BRACKET_ORDER, PLAYERS, results_log, name_log, num_rounds_log)
            
        elif DISTRIBUTION_CHOICE.lower() in ["fide", "logistic"]:
            results, dist_name, num_rounds = simulate_tournament(BRACKET_ORDER, PLAYERS, DISTRIBUTION_CHOICE)
            print_results(BRACKET_ORDER, PLAYERS, results, dist_name, num_rounds)
        else:
            print(f"Error: Invalid DISTRIBUTION_CHOICE: '{DISTRIBUTION_CHOICE}'.")
            print("Please set it to 'fide', 'logistic', or 'both'.")
            
    except (KeyError, ValueError) as e:
        print(f"\nError: {e}")
    except Exception as e:
        import traceback
        print(f"\nAn unexpected error occurred: {e}")
        traceback.print_exc()