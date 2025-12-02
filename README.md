# 🤖 Reinforcement Learning: Discrete vs. Continuous Agents

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenAI Gym](https://img.shields.io/badge/Gymnasium-CartPole-black?style=for-the-badge&logo=openai)
![Algorithm](https://img.shields.io/badge/RL-Q--Learning-emerald?style=for-the-badge)
![Algorithm](https://img.shields.io/badge/RL-Function%20Approximation-violet?style=for-the-badge)

A comparative study and interactive visualization of two fundamental Reinforcement Learning approaches: **Tabular Q-Learning** for discrete environments (Tic-Tac-Toe) and **Linear Function Approximation** for continuous control systems (CartPole).

**[🌐 View Live Simulations](https://clencytabe.vercel.app/projects/rl-agents)**

---

## 🚀 Features

### 1. Tabular Q-Learning Agent (Discrete)
- **Environment:** Custom Tic-Tac-Toe (3x3 Grid).
- **Technique:** Stores the value of every possible state-action pair in a Q-Table.
- **Performance:** Converges to an unbeatable policy (99% Win/Draw rate) after ~10,000 training episodes.
- **Demo:** Play against the trained agent in the browser.

### 2. Linear Function Approximation Agent (Continuous)
- **Environment:** Gymnasium `CartPole-v1`.
- **Technique:** Uses a weight vector to approximate Q-values based on continuous features (Pole Angle, Angular Velocity, Cart Position, Cart Velocity).
- **Challenge:** The state space is infinite (continuous physics), making a lookup table impossible.
- **Demo:** A live physics simulation of the solved policy balancing the pole against random wind noise.

---

## 🧠 Core Concepts Comparison

| Feature | Tabular Q-Learning | Function Approximation |
| :--- | :--- | :--- |
| **State Space** | Finite / Discrete (e.g., Grid) | Infinite / Continuous (e.g., Physics) |
| **Memory Usage** | High (Stores every state) | Low (Stores weight vector only) |
| **Logic** | Lookup Table ($Q[s][a]$) | Dot Product ($\mathbf{w} \cdot \mathbf{f}(s)$) |
| **Strength** | Guaranteed Optimality | Generalization to unseen states |
| **Weakness** | Curse of Dimensionality | Approximation Error |

---

## 🛠️ Tech Stack

### Frontend (Visualizations)
- **Framework:** React + Vite
- **Physics Engine:** Custom Canvas 2D implementation for CartPole dynamics.
- **Styling:** Tailwind CSS + Framer Motion

### Backend (Training Logic)
- **Language:** Python
- **Libraries:** Gymnasium (OpenAI Gym), NumPy, Matplotlib
- **Algorithms:** Q-Learning, Semi-Gradient SARSA

---

## 📸 Screenshots

| Tic-Tac-Toe (Discrete) | CartPole (Continuous) |
|:---:|:---:|
| <img src="https://via.placeholder.com/400x250?text=Q-Table+Agent" alt="Tic Tac Toe UI" width="400"/> | <img src="https://via.placeholder.com/400x250?text=Physics+Simulation" alt="CartPole UI" width="400"/> |

---

## 💻 Running Locally

### Prerequisites
- Python 3.9+
- Node.js (for frontend)

### 1. Train the Agents (Python)
```bash
# Clone the repo
git clone https://github.com/your-username/rl-agents-comparison.git
cd rl-agents-comparison

# Install dependencies
pip install gymnasium numpy matplotlib

# Train CartPole Agent
python train_cartpole.py

# Train Tic-Tac-Toe Agent
python train_tictactoe.py
