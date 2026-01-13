# %% 
# Function to get aggregated mean policy
def aggregate_policy(data):

    # Data aggregation
    data['sbj_count'] = 1
    agg_sbj = data.groupby(['weather_type', 'current_day', 'current_energy_participant', 'current_energy_agent', 'subj_nr']).agg({
        'sbj_count': 'count',
        'participant_forages': 'mean'
    }).reset_index()
    # Mean across subjects
    agg = agg_sbj.groupby(['weather_type', 'current_day', 'current_energy_participant', 'current_energy_agent']).agg({
        'sbj_count': 'mean',
        'participant_forages': 'mean'
    }).reset_index()

    # Make pivot table and convert policy to numpy array
    pivot_table = agg.pivot_table(index=['weather_type', 'current_day', 'current_energy_participant', 'current_energy_agent'], 
                                  values='participant_forages', 
                                  aggfunc='mean').reset_index()
    result_array = pivot_table.pivot(index=['weather_type', 'current_day', 'current_energy_participant'], 
                                     columns='current_energy_agent', 
                                     values='participant_forages').to_numpy()
    # Get the unique levels for each variable
    weather_levels = pivot_table['weather_type'].unique()
    day_levels = pivot_table['current_day'].unique()
    participant_energy_levels = pivot_table['current_energy_participant'].unique()
    agent_energy_levels = pivot_table['current_energy_agent'].unique()
    # Reshape the result array into a 4-dimensional array
    result_array_reshaped = result_array.reshape(len(weather_levels), len(day_levels), len(participant_energy_levels), len(agent_energy_levels))

    # Add a row of 0.5 to each of the resulting 6 2D arrays above
    result_array_with_0_5 = np.concatenate([np.full((len(weather_levels), len(day_levels), 1, len(agent_energy_levels)), 0.5), result_array_reshaped], axis=2)
    
    return result_array_with_0_5

# Requirements
from strat_2_anova import dat_REV

from scipy.interpolate import griddata
import numpy as np

# Separate agent types
allC = dat_REV[dat_REV['agent_type'] == 'allC']
allD = dat_REV[dat_REV['agent_type'] == 'allD']
rand = dat_REV[dat_REV['agent_type'] == 'rand']
# Get subjects' policies
allC_policy = aggregate_policy(allC)
allD_policy = aggregate_policy(allD)
rand_policy = aggregate_policy(rand)

def custom_interpolate(pi):
    # Function to interpolate
    x1, x2, x3, x4 = np.mgrid[  0:allC_policy.shape[0], 
                                0:allC_policy.shape[1], 
                                0:allC_policy.shape[2], 
                                0:allC_policy.shape[3] ]

    known_points = np.array([x1[~np.isnan(pi)], x2[~np.isnan(pi)], 
                            x3[~np.isnan(pi)], x4[~np.isnan(pi)]]).T
    unknown_points = np.array([x1[np.isnan(pi)], x2[np.isnan(pi)], 
                            x3[np.isnan(pi)], x4[np.isnan(pi)]]).T
    known_values = pi[~np.isnan(pi)]

    pi[np.isnan(pi)] = griddata(known_points, known_values, unknown_points, method='linear')
    return pi

custom_interpolate(allC_policy)
custom_interpolate(allD_policy)
custom_interpolate(rand_policy)
# Fill missing values in allD_policy with corresponding values from rand_policy
nan_mask = np.isnan(allD_policy)
allD_policy[nan_mask] = rand_policy[nan_mask]
# Convert NaNs to 1.0 for missing day 1 states
allC_policy = np.nan_to_num(allC_policy, nan=1.0)
allD_policy = np.nan_to_num(allD_policy, nan=1.0)
rand_policy = np.nan_to_num(rand_policy, nan=1.0)

# Stack
agents = [allC_policy, allD_policy, rand_policy]
agent_names = ['allC', 'allD', 'rand']
