import gymnasium as gym
import numpy as np
import random
import pandas as pd
import matplotlib.pyplot as plt

# Constants
N_EPISODES = 200  # you can change this if you like
N_ACTIONS = 2      # CartPole has two possible actions: 0 and 1 (left, right)
ALPHA = 0.01       # Learning rate
GAMMA = 0.9        # Discount factor
EPSILON = 1.0      # Initial epsilon for epsilon-greedy policy
EPSILON_DECAY = 0.99  # Decay factor for epsilon
EPSILON_MIN = 0.01  # Minimum epsilon value
STATE_SCALER = np.array([2.4, 3.0, 0.2095, 3.5])  # Normalization for CartPole state

# Instantiate the environment object
env = gym.make("CartPole-v1", render_mode="none")

# Initialize Q-values for each action (using linear function approximation)
n_features = env.observation_space.shape[0]
Q_values = np.zeros((N_ACTIONS, n_features))

# List to store episode lengths
episode_lengths = []

# Function to normalize the state
def normalize_state(state):
    return state / STATE_SCALER

# Function to calculate Q-value using linear function approximation
def q_value(state, action):
    return np.dot(Q_values[action], state)

# Epsilon-greedy policy: select action based on exploration or exploitation
def select_action(state):
    if np.random.rand() < EPSILON:
        return random.randint(0, N_ACTIONS - 1)  # Explore (random action)
    else:
        q_values = [q_value(state, a) for a in range(N_ACTIONS)]
        return np.argmax(q_values)  # Exploit (best action based on Q-values)

# Update Q-values using SARSA
def update_q_values(state, action, reward, next_state, next_action, done):
    global Q_values
    q_current = q_value(state, action)
    q_next = q_value(next_state, next_action) if not done else 0
    # SARSA update rule
    Q_values[action] += ALPHA * (reward + GAMMA * q_next - q_current) * state

# Training loop
for episode in range(N_EPISODES):
    state, _ = env.reset()  # Reset environment and get initial state
    state = normalize_state(np.array(state))  # Normalize the state
    episode_steps = 0

    # Select initial action using epsilon-greedy policy
    action = select_action(state)

    for step in range(1000):  # Max steps per episode
        # Execute the chosen action
        new_state, reward, terminated, truncated, info = env.step(action)
        new_state = normalize_state(np.array(new_state))  # Normalize next state

        # Assign penalty if the episode terminates (due to pole falling)
        reward = -1 if terminated else +1

        # Select next action using epsilon-greedy policy
        next_action = select_action(new_state)

        # Update Q-values using SARSA
        update_q_values(state, action, reward, new_state, next_action, terminated)

        # Update state, action, and step counter
        state = new_state
        action = next_action
        episode_steps += 1

        if terminated:
            break

    # Track episode lengths
    episode_lengths.append(episode_steps)

    # Decay epsilon to encourage more exploitation as training progresses
    EPSILON = max(EPSILON_MIN, EPSILON * EPSILON_DECAY)

    print(f"Episode {episode + 1}: {episode_steps} steps")

# Calculate average episode length
average_episode_length = np.mean(episode_lengths)

# Print the average episode length
print(f"Average episode length over {N_EPISODES} episodes: {average_episode_length:.2f} steps")

# Save episode lengths
pd.Series(name='episode_length', data=episode_lengths).to_csv('episode_lengths.csv')

# Plot episode lengths
plt.plot(episode_lengths)
plt.xlabel('Episode')
plt.ylabel('Length (steps)')
plt.title('Episode Lengths Over Time')
plt.show()
