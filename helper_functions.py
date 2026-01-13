"""=== Helper Functions ==="""
import numpy as np
# import theano
# import theano.tensor as tt
import pytensor
import pytensor.tensor as pt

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

# def log_likelihood(observations, state_likelihoods, trans_matrix, init_probs):
#     """
#     Pure log-space implementation of forward algorithm for marginalized log likelihood
#     with enhanced numerical stability and explicit type handling
#     """
#     try:
#         # OPTIMIZATION 1: Convert inputs to float32 numpy array with proper error checking
#         if isinstance(observations, (list, tuple)):
#             obs = np.asarray(observations, dtype=np.float32)
#         else:
#             # Check if observations is already a numpy array
#             obs = observations.astype(np.float32)
            
#         # Check state_likelihoods and ensure it's a float32 numpy array
#         if not isinstance(state_likelihoods, np.ndarray):
#             state_likelihoods = np.asarray(state_likelihoods, dtype=np.float32)
#         elif state_likelihoods.dtype == np.dtype('object'):
#             # Handle object dtype explicitly
#             state_likelihoods = np.asarray(state_likelihoods.tolist(), dtype=np.float32)
#         else:
#             state_likelihoods = state_likelihoods.astype(np.float32)
        
#         # OPTIMIZATION 2: More aggressive clipping for extreme stability
#         epsilon = 1e-12
#         probs_clipped = np.clip(state_likelihoods, epsilon, 1-epsilon)
        
#         # OPTIMIZATION 3: Use broadcasting for emission probability calculation
#         obs_expanded = obs[:, np.newaxis]  # Shape: [n_timesteps, 1]
#         emission_probs = obs_expanded * probs_clipped + (1 - obs_expanded) * (1 - probs_clipped)
        
#         # CRITICAL: Add additional clipping to prevent log(0) issues
#         emission_probs = np.clip(emission_probs, epsilon, 1.0 - epsilon)
        
#         # OPTIMIZATION 4: Convert to log space immediately with explicit dtype
#         log_emission_probs = np.log(emission_probs).astype(np.float32)
        
#         # Convert Theano tensors explicitly to float32
#         log_trans_matrix = tt.cast(tt.log(trans_matrix), 'float32')
#         log_init_probs = tt.cast(tt.log(init_probs), 'float32')
        
#         # OPTIMIZATION 5: Create Theano shared variable with explicit dtype
#         shared_log_emission = theano.shared(log_emission_probs)
        
#         # OPTIMIZATION 6: Pure log-space forward algorithm with vectorized operations
#         def forward_step_log(log_alpha_prev, log_emission_t):
#             # Cast inputs to float32 explicitly
#             log_alpha_prev = tt.cast(log_alpha_prev, 'float32')
#             log_emission_t = tt.cast(log_emission_t, 'float32')
            
#             # Use dimshuffle for proper broadcasting with tensors
#             sum_terms = log_alpha_prev.dimshuffle(0, 'x') + log_trans_matrix
            
#             # Manual implementation of logsumexp for better compatibility
#             max_val = tt.max(sum_terms, axis=0, keepdims=True)
#             exp_sum_terms = tt.exp(sum_terms - max_val)
#             log_alpha_pred = max_val.flatten() + tt.log(tt.sum(exp_sum_terms, axis=0))
            
#             # Add log emission probabilities
#             log_alpha_filtered = log_alpha_pred + log_emission_t
            
#             # Normalize to prevent underflow while staying in log space
#             max_log_alpha = tt.max(log_alpha_filtered)
#             log_alpha = log_alpha_filtered - max_log_alpha
            
#             # Track the normalization constant in log space
#             log_norm = max_log_alpha + tt.log(tt.sum(tt.exp(log_alpha)))
            
#             return tt.cast(log_alpha, 'float32'), tt.cast(log_norm, 'float32')
        
#         # Initialize with log of initial probabilities
#         log_alpha_init = tt.cast(log_init_probs, 'float32')
        
#         # Scan through sequence
#         (_, log_norm_seq), _ = theano.scan(
#             fn=forward_step_log,
#             outputs_info=[log_alpha_init, None],
#             sequences=[shared_log_emission]
#         )
        
#         # Sum of log normalization constants gives us the log likelihood
#         return tt.sum(log_norm_seq)
    
#     except Exception as e:
#         print(f"Error in _log_likelihood: {e}")
#         print(f"Shapes: observations={observations.shape if hasattr(observations, 'shape') else 'N/A'}, "
#               f"state_likelihoods={state_likelihoods.shape if hasattr(state_likelihoods, 'shape') else 'N/A'}")
#         print(f"Types: observations={type(observations)}, "
#               f"state_likelihoods={type(state_likelihoods)}")
              
#         if hasattr(observations, 'dtype'):
#             print(f"observations dtype: {observations.dtype}")
#         if hasattr(state_likelihoods, 'dtype'):
#             print(f"state_likelihoods dtype: {state_likelihoods.dtype}")
            
#         raise

def log_likelihood_v5(observations, emission_probs, trans_matrix, initial_probs):
    """
    Pure log-space implementation of forward algorithm for marginalized log likelihood
    optimized for PyTensor/PyMC v5 and ADVI compatibility.
    
    Parameters:
    -----------
    observations : array-like or tensor
        Binary observations (0/1) over time
    emission_probs : array-like or tensor
        Array of shape (n_timesteps, n_states) giving probability of emission=1
    trans_matrix : tensor
        Transition probability matrix of shape (n_states, n_states)
    initial_probs : tensor
        Initial state probabilities of shape (n_states,)
        
    Returns:
    --------
    log_likelihood : tensor
        The log-likelihood of the observations
    """
    
     # Convert numpy inputs to PyTensor tensors if needed and ensure float32
    if not isinstance(observations, pt.TensorVariable):
        obs = pt.as_tensor_variable(observations).astype('float32')
    else:
        # Handle both regular tensors and nominal variables
        try:
            obs = pt.cast(observations, 'float32')
        except AttributeError:
            # If it's a nominal variable without shape, convert it differently
            obs = pt.as_tensor_variable(observations.eval()).astype('float32')
        
    # Rest of the function remains the same
    if not isinstance(emission_probs, pt.TensorVariable):
        probs = pt.as_tensor_variable(emission_probs).astype('float32')
    else:
        probs = pt.cast(emission_probs, 'float32')
    
    # Ensure transition matrix and initial probs are float32
    trans_matrix = pt.cast(trans_matrix, 'float32')
    initial_probs = pt.cast(initial_probs, 'float32')
    
    # Get shapes safely - ensures we have shape information
    obs_shape = obs.shape.eval() if hasattr(obs.shape, 'eval') else obs.shape
    n_timesteps = obs_shape[0]
    
    # Reshape observations to [n_timesteps, 1] for broadcasting - with explicit shape
    obs_reshaped = pt.reshape(obs, (n_timesteps, 1))

    # Small constant for numerical stability (explicitly typed)
    epsilon = pt.constant(1e-8, dtype='float32')
    
    # Ensure probabilities are bounded away from 0 and 1
    probs_clipped = pt.clip(probs, epsilon, 1.0 - epsilon)
    
    # Calculate emission probabilities for observations - ensure float32
    emission_probs = pt.cast(obs_reshaped * probs_clipped + (1 - obs_reshaped) * (1 - probs_clipped), 'float32')
    emission_probs = pt.cast(pt.clip(emission_probs, epsilon, 1.0 - epsilon), 'float32')
    
    # Define forward step function for log-space calculation
    def forward_step(emission_t, previous_alpha):
        # Explicitly cast inputs to float32
        emission_t = pt.cast(emission_t, 'float32')
        previous_alpha = pt.cast(previous_alpha, 'float32')
        
        # Calculate alpha_prediction from previous alpha and transition matrix
        alpha_prediction = pt.cast(pt.dot(previous_alpha, trans_matrix), 'float32')
        
        # Apply emission probabilities
        alpha_filtered = pt.cast(alpha_prediction * emission_t, 'float32')
        
        # Normalize alpha to prevent underflow
        alpha_sum = pt.cast(pt.sum(alpha_filtered), 'float32')
        alpha_normalized = pt.cast(alpha_filtered / (alpha_sum + epsilon), 'float32')
        
        # Return normalized alpha and log normalization factor - both as float32
        return alpha_normalized, pt.cast(pt.log(alpha_sum + epsilon), 'float32')
    
    # Initialize with initial state probabilities and first observation
    alpha_0 = pt.cast(initial_probs * emission_probs[0], 'float32')
    alpha_0_sum = pt.cast(pt.sum(alpha_0), 'float32')
    alpha_0_norm = pt.cast(alpha_0 / (alpha_0_sum + epsilon), 'float32')
    
    # Initial log-likelihood contribution
    initial_ll = pt.cast(pt.log(alpha_0_sum + epsilon), 'float32')
    
    # Run forward algorithm through all remaining observations
    remaining_emissions = pt.cast(emission_probs[1:], 'float32')
    
    # Check if we have more than one observation
    has_remaining = pt.gt(obs.shape[0], 1)
    
    # Always run scan, but handle the case with no remaining observations
    results, _ = pytensor.scan(
        fn=forward_step,
        outputs_info=[alpha_0_norm, None],
        sequences=[remaining_emissions],
        n_steps=remaining_emissions.shape[0],
    )
    
    # Extract the log normalization factors
    _, log_norms = results
    
    # Use switch to handle the case with only one observation
    log_likelihood = pt.cast(
        pt.switch(
            has_remaining,
            initial_ll + pt.sum(log_norms),  # Multiple observations
            initial_ll                       # Single observation
        ), 
        'float32'
    )
    
    return log_likelihood