"""=== Helper Functions ==="""
import numpy as np
# import theano
# import theano.tensor as tt
import pytensor
import pytensor.tensor as pt
from pytensor.ifelse import ifelse

# Sort dict results from HMM
def sort_hmm_res(posterior_dict):
    """Sort dictionary by agent type and variable type."""
    # Step 1: Identify the agent types (allC, allD, rand)
    agent_types = set()
    for key in posterior_dict.keys():
        if '_' in key and key.count('_') >= 2:
            parts = key.split('_')
            if len(parts) >= 3 and parts[0] in ['S', 'Y'] and parts[1] == 't':
                agent_type = parts[2]
                agent_types.add(agent_type)
    
    # Step 2: Create sorted dictionary
    sorted_dict = {}
    
    # First add all transition matrix rows
    for key in sorted([k for k in posterior_dict.keys() if k.startswith('trans_')]):
        sorted_dict[key] = posterior_dict[key]
    
    # Add P_t if present
    if 'P_t' in posterior_dict:
        sorted_dict['P_t'] = posterior_dict['P_t']
    
    # Then add variables grouped by agent
    for agent in sorted(agent_types):
        # Add state variables first (S_t)
        s_key = f'S_t_{agent}'
        if s_key in posterior_dict:
            sorted_dict[s_key] = posterior_dict[s_key]
        
        # Then add observation variables (Y_t)
        y_key = f'Y_t_{agent}'
        if y_key in posterior_dict:
            sorted_dict[y_key] = posterior_dict[y_key]
    
    # Add any remaining keys
    for key in posterior_dict:
        if key not in sorted_dict:
            sorted_dict[key] = posterior_dict[key]
    
    return sorted_dict

import pytensor
import pytensor.tensor as pt
from pytensor.ifelse import ifelse

def log_likelihood_v5(observations, emission_probs, trans_matrix, initial_probs, strategies):
    """
    Compute log-likelihood of observations using the forward algorithm in log space
    with enhanced numerical stability.
    
    Parameters
    ----------
    observations : array-like
        Array of binary observations (0 or 1)
    emission_probs : array-like
        Array with shape (n_observations, n_states) of emission probabilities
    trans_matrix : array-like
        Transition probability matrix with shape (n_states, n_states)
    initial_probs : array-like
        Initial state probabilities with shape (n_states,)
    strategies : list
        List of strategy names
    
    Returns
    -------
    float
        Log likelihood of the observations
    """
    # Apply aggressive clipping to prevent numerical issues
    epsilon = 1e-8
    
    # Clip all probability inputs for better stability
    emission_probs_clipped = pt.clip(emission_probs, epsilon, 1.0 - epsilon)
    trans_matrix_clipped = pt.clip(trans_matrix, epsilon, 1.0 - epsilon)
    initial_probs_clipped = pt.clip(initial_probs, epsilon, 1.0 - epsilon)
    
    n_observations = len(observations)
    n_states = len(strategies)
    
    # Pre-compute log probabilities once
    log_trans = pt.log(trans_matrix_clipped)
    log_init = pt.log(initial_probs_clipped)
    
    # Initialize forward probabilities in log space
    log_forward = pt.zeros((n_observations, n_states))
    
    # First observation
    for s in range(n_states):
        # Get properly clipped emission probability
        p_emission = emission_probs_clipped[0, s] if observations[0] == 1 else (1 - emission_probs_clipped[0, s])
        log_forward = pt.set_subtensor(
            log_forward[0, s],
            log_init[s] + pt.log(p_emission)
        )
    
    # Handle remaining observations
    for t in range(1, n_observations):
        for s in range(n_states):
            # Get properly clipped emission probability
            p_emission = emission_probs_clipped[t, s] if observations[t] == 1 else (1 - emission_probs_clipped[t, s])
            
            # Calculate transition probabilities with improved numerical stability
            prev_probs = log_forward[t-1] + log_trans[:, s]
            max_prev = pt.max(prev_probs)
            
            # Protect against extreme values
            max_prev_safe = pt.switch(pt.isinf(max_prev), -1000.0, max_prev)
            
            # Limit range for exponential to prevent overflow/underflow
            exp_terms = pt.exp(pt.clip(prev_probs - max_prev_safe, -50.0, 50.0))
            summed_exp = pt.sum(exp_terms)
            
            # Protect against zero sum
            summed_exp_safe = pt.maximum(summed_exp, epsilon)
            summed = max_prev_safe + pt.log(summed_exp_safe)
            
            # Set the forward probability
            log_forward = pt.set_subtensor(
                log_forward[t, s],
                summed + pt.log(p_emission)
            )
    
    # Calculate final log likelihood with improved stability
    max_final = pt.max(log_forward[-1])
    max_final_safe = pt.switch(pt.isinf(max_final), -1000.0, max_final)
    
    exp_terms = pt.exp(pt.clip(log_forward[-1] - max_final_safe, -50.0, 50.0))
    summed_exp = pt.maximum(pt.sum(exp_terms), epsilon)  # Prevent zero sum
    
    return max_final_safe + pt.log(summed_exp)

def log_likelihood_vectorized(observations, emission_probs, trans_matrix, initial_probs, strategies):
    """
    Vectorized log-likelihood for HMM using log-space forward algorithm.
    
    Parameters
    ----------
    observations : array-like (n_obs,)
        Binary sequence of 0/1 observations
    emission_probs : array-like (n_obs, n_states)
        Emission probability for each observation and state
    trans_matrix : array-like (n_states, n_states)
        Transition matrix (row-normalized, probs)
    initial_probs : array-like (n_states,)
        Initial state probabilities
    strategies : list of str
        Names of hidden states
    
    Returns
    -------
    pt.scalar
        Log-likelihood of the observation sequence
    """
    epsilon = 1e-8
    n_obs = observations.shape[0]
    n_states = len(strategies)
    
    # Get the default float type from PyTensor config
    float_dtype = pytensor.config.floatX
    
    # Clip all probability inputs for stability
    emission_probs = pt.clip(emission_probs, epsilon, 1.0 - epsilon)
    trans_matrix = pt.clip(trans_matrix, epsilon, 1.0 - epsilon)
    initial_probs = pt.clip(initial_probs, epsilon, 1.0 - epsilon)

    # Explicitly cast all inputs to the same dtype
    emission_probs = pt.cast(emission_probs, float_dtype)
    trans_matrix = pt.cast(trans_matrix, float_dtype)
    initial_probs = pt.cast(initial_probs, float_dtype)
    
    # Convert to log space
    log_trans = pt.log(trans_matrix)          # (n_states, n_states)
    log_init = pt.log(initial_probs)          # (n_states,)

    # Compute log-emission matrix from observations
    # Reshape observations for proper broadcasting
    obs_tensor = pt.reshape(observations, (n_obs, 1))
    # Use pt.eq instead of == for tensor comparison
    log_emissions = pt.log(
        pt.where(pt.eq(obs_tensor, 1), 
                 emission_probs, 
                 1.0 - emission_probs)
    )  # shape: (n_obs, n_states)

    # Initialize forward message
    log_alpha = pt.zeros((n_obs, n_states), dtype=float_dtype)
    log_alpha = pt.set_subtensor(
        log_alpha[0],
        log_init + log_emissions[0]
    )

    def forward_step(log_alpha_prev, log_emission_t):
        """
        One time step of the log-space forward algorithm (vectorized).
        The key operation is computing log P(s_t | x_{1:t-1}) by summing over previous states.
        """
        # For each current state j, we need to compute:
        # log_alpha_t[j] = log(sum_i exp(log_alpha_{t-1}[i] + log_trans[i,j])) + log_emission_t[j]
        
        # Expand dimensions for broadcasting: (n_states,) -> (n_states, 1)
        log_alpha_expanded = log_alpha_prev.dimshuffle(0, 'x')
        
        # Shape: (n_states, n_states) from broadcasting log_alpha_prev over columns of log_trans
        log_probs = log_alpha_expanded + log_trans
        
        # For each column (destination state), compute log-sum-exp over rows (source states)
        max_log = pt.max(log_probs, axis=0)
        
        # Handle potential -inf values in max_log
        max_log_safe = pt.switch(pt.isinf(max_log), -1000.0, max_log)
        
        # Stabilized log-sum-exp: sum over source states for each destination state
        exp_terms = pt.exp(pt.clip(log_probs - max_log_safe.dimshuffle('x', 0), -50.0, 50.0))
        summed_exp = pt.sum(exp_terms, axis=0)
        
        # Protect against zero sums
        summed_exp_safe = pt.maximum(summed_exp, epsilon)
        log_sum = max_log_safe + pt.log(summed_exp_safe)
        
        # Add emission probabilities for time t
        return log_sum + log_emission_t

    # Use scan to iterate forward in time
    outputs, _ = pytensor.scan(
        fn=forward_step,
        sequences=log_emissions[1:],
        outputs_info=log_alpha[0],
        name="forward_scan"
    )

    # Final forward probabilities in log space
    final_log_alpha = outputs[-1]

    # Compute total log-likelihood via stabilized log-sum-exp
    max_final = pt.max(final_log_alpha)
    max_final_safe = pt.switch(pt.isinf(max_final), -1000.0, max_final)
    
    exp_terms = pt.exp(pt.clip(final_log_alpha - max_final_safe, -50.0, 50.0))
    summed_exp = pt.maximum(pt.sum(exp_terms), epsilon)  # Prevent zero sum
    
    # Ensure the final result is also cast to the correct dtype
    return pt.cast(max_final_safe + pt.log(summed_exp), float_dtype)