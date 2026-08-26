#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 29 11:20:37 2024

@author: sergej
"""

from matplotlib import pyplot as plt

# =============================================================================
# first weather
# =============================================================================

## weather type
# show plot
data = [20,80]
# Creating plot
fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
ax.pie(data, colors=['blue', 'grey'], startangle = 90, 
       wedgeprops={'linewidth': 4.0, 'edgecolor': 'black',
                   "alpha": 0.5})
plt.savefig('weather01_alone.png', format='png', dpi=600, transparent=True, pad_inches = 0)
plt.show()

data = [20,60, 20]
# Creating plot
fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
ax.pie(data, colors=['blue', 'grey', 'orange'], startangle = 90, 
       wedgeprops={'linewidth': 4.0, 'edgecolor': 'black',
                   "alpha": 0.5})
plt.savefig('weather01.png', format='png', dpi=600, transparent=True, pad_inches = 0)
plt.show()


## Outcomes
# show plot
data = [20,80]
# Creating plot
fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
ax.pie(data, colors=['blue', 'none'], startangle = 90)
plt.savefig('weather01_succ_self.png', format='png', dpi=600, transparent=True, pad_inches = 0)
plt.show()

# show plot
data = [20,60, 20]
# Creating plot
fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
ax.pie(data, colors=['blue', 'none', 'orange'], startangle = 90)
plt.savefig('weather01_succ_both.png', format='png', dpi=600, transparent=True, pad_inches = 0)
plt.show()

# show plot
data = [80, 20]
# Creating plot
fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
ax.pie(data, colors=['none', 'orange'], startangle = 90)
plt.savefig('weather01_succ_other.png', format='png', dpi=600, transparent=True, pad_inches = 0)
plt.show()

# # show plot
# plt.show()
# data = [20,80]
# # Creating plot
# fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
# ax.pie(data, colors=['white', 'black'], startangle = 90)

# =============================================================================
# second weather
# =============================================================================

## weather type
# show plot
data = [30,70]
# Creating plot
fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
ax.pie(data, colors=['blue', 'grey'], startangle = 90, 
       wedgeprops={'linewidth': 4.0, 'edgecolor': 'black',
                   "alpha": 0.5})
plt.savefig('weather02_alone.png', format='png', dpi=600, transparent=True, pad_inches = 0)
plt.show()

# show plot
data = [30,40,30]
# Creating plot
fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
ax.pie(data, colors=['blue', 'grey', 'orange'], startangle = 90, 
       wedgeprops={'linewidth': 4.0, 'edgecolor': 'black',
                   "alpha": 0.5})
plt.savefig('weather02.png', format='png', dpi=600, transparent=True, pad_inches = 0)
plt.show()

## Outcomes
# show plot
data = [30,70]
# Creating plot
fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
ax.pie(data, colors=['blue', 'none'], startangle = 90)
plt.savefig('weather02_succ_self.png', format='png', dpi=600, transparent=True, pad_inches = 0)
plt.show()

# show plot
data = [30,40,30]
# Creating plot
fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
ax.pie(data, colors=['blue', 'none', 'orange'], startangle = 90)
plt.savefig('weather02_succ_both.png', format='png', dpi=600, transparent=True, pad_inches = 0)
plt.show()


# show plot
data = [70, 30]
# Creating plot
fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
ax.pie(data, colors=['none', 'orange'], startangle = 90)
plt.savefig('weather02_succ_other.png', format='png', dpi=600, transparent=True, pad_inches = 0)
plt.show()

# # show plot
# plt.show()
# data = [100/3,100-100/3]
# # Creating plot
# fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
# ax.pie(data, colors=['white', 'black'], startangle = 90)


# =============================================================================
# Third weather
# =============================================================================

## weather type
# show plot
data = [40,60]
# Creating plot
fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
ax.pie(data, colors=['blue', 'grey'], startangle = 90, 
       wedgeprops={'linewidth': 4.0, 'edgecolor': 'black',
                   "alpha": 0.5})
plt.savefig('weather03_alone.png', format='png', dpi=600, transparent=True, pad_inches = 0)
plt.show()

# show plot
data = [40,20, 40]
# Creating plot
fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
ax.pie(data, colors=['blue', 'grey', 'orange'], startangle = 90, 
       wedgeprops={'linewidth': 4.0, 'edgecolor': 'black',
                   "alpha": 0.5})
plt.savefig('weather03.png', format='png', dpi=600, transparent=True, pad_inches = 0)
plt.show()

## Outcomes
# show plot
data = [40,60]
# Creating plot
fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
ax.pie(data, colors=['blue', 'none'], startangle = 90)
plt.savefig('weather03_succ_self.png', format='png', dpi=600, transparent=True, pad_inches = 0)
plt.show()

# show plot
data = [40,20, 40]
# Creating plot
fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
ax.pie(data, colors=['blue', 'none', 'orange'], startangle = 90)
plt.savefig('weather03_succ_both.png', format='png', dpi=600, transparent=True, pad_inches = 0)
plt.show()

# show plot
data = [60, 40]
# Creating plot
fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
ax.pie(data, colors=['none', 'orange'], startangle = 90)
plt.savefig('weather03_succ_other.png', format='png', dpi=600, transparent=True, pad_inches = 0)
plt.show()

# # show plot
# plt.show()
# data = [40,60]
# # Creating plot
# fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
# ax.pie(data, colors=['white', 'black'], startangle = 90)

# =============================================================================
# Fail
# =============================================================================

# show plot
data = [100]
# Creating plot
fig, ax = plt.subplots(figsize=(8,8), dpi = 300)
ax.pie(data, colors=['black'], startangle = 90)
plt.savefig('fora_fail.png', format='png', dpi=600, transparent=True, pad_inches = 0)
plt.show()