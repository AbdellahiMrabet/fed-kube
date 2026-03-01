import csv
import os
import sys
import gymnasium as gym
import flkubernetes
import pylab
import random
import numpy as np
from collections import deque
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Sequential
import keras
import matplotlib.pyplot as plt

EPISODES = 1003
MAX_STEPS = 50

# DQN Agent for the Cartpole
# it uses Neural Network to approximate q function
# and replay memory & target q network
class DQNAgent:
    def __init__(self, state_size, action_size):
        # if you want to see Cartpole learning, then change to True
        self.render = False
        self.load_model = False
        self.save_model = True

        # get size of state and action
        self.state_size = state_size
        self.action_size = int(action_size)  # Ensure it's an integer

        # These are hyper parameters for the DQN
        self.discount_factor = 0.99
        self.learning_rate = 0.001
        self.epsilon = 1.0
        self.epsilon_decay = 0.9995
        self.epsilon_min = 0.01
        self.batch_size = 64
        self.train_start = 1000
        # create replay memory using deque
        self.memory = deque(maxlen=2000)

        # create main model and target model
        self.model = self.build_model()
        self.target_model = self.build_model()

        # initialize target model
        self.update_target_model()

        if self.load_model:
            self.model = keras.saving.load_model("model.keras")
            self.epsilon = 0.01

        print(f"Agent initialized - State size: {self.state_size}, Action size: {self.action_size}")

    # approximate Q function using Neural Network
    # state is input and Q Value of each action is output of network
    def build_model(self):
        model = Sequential([
            Input(shape=(self.state_size,)),  # Use Input layer for clarity
            Dense(64, activation='relu', kernel_initializer='he_uniform'),
            Dense(64, activation='relu', kernel_initializer='he_uniform'),
            Dense(64, activation='relu', kernel_initializer='he_uniform'),
            Dense(self.action_size, activation='linear', kernel_initializer='he_uniform')
        ])

        model.compile(
            loss='huber',
            optimizer=Adam(learning_rate=self.learning_rate),
            metrics=['mae']
        )
        
        # Print model summary for debugging
        model.summary()
        return model

    # after some time interval update the target model to be same with model
    def update_target_model(self):
        self.target_model.set_weights(self.model.get_weights())

    # get action from model using epsilon-greedy policy
    def get_action(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        else:
            q_value = self.model.predict(state, verbose=0)
            return int(np.argmax(q_value[0]))  # Ensure integer return

    # save sample <s,a,r,s'> to the replay memory
    def append_sample(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    # pick samples randomly from replay memory (with batch_size)
    def train_model(self):
        if len(self.memory) < self.train_start:
            return
        batch_size = min(self.batch_size, len(self.memory))
        mini_batch = random.sample(self.memory, batch_size)

        update_input = np.zeros((batch_size, self.state_size))
        update_target = np.zeros((batch_size, self.state_size))
        action, reward, done = [], [], []

        for i in range(batch_size):  # Fixed: use batch_size, not self.batch_size
            update_input[i] = mini_batch[i][0]
            action.append(mini_batch[i][1])
            reward.append(mini_batch[i][2])
            update_target[i] = mini_batch[i][3]
            done.append(mini_batch[i][4])

        target = self.model.predict(update_input, verbose=0)
        target_val = self.target_model.predict(update_target, verbose=0)

        for i in range(batch_size):  # Fixed: use batch_size, not self.batch_size
            # Q Learning: get maximum Q value at s' from target model
            if done[i]:
                target[i][action[i]] = reward[i]
            else:
                target[i][action[i]] = reward[i] + self.discount_factor * (
                    np.amax(target_val[i]))

        # and do the model fit!
        self.model.fit(update_input, target, batch_size=self.batch_size,
                       epochs=1, verbose=0)
    
    #save the weights of model
    def save(self, episode):
        if episode % 50 == 0:
            self.model.save(f"model_ep{episode}.keras")
            print(f"Model saved at episode {episode}")


if __name__ == "__main__":
    # Create results directory if it doesn't exist
    os.makedirs("results", exist_ok=True)
    
    # In case of CartPole-v1, maximum length of episode is 500
    env = gym.make('flkubernetes/to-v0')
    
    # Get size of state and action from environment
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    
    print('Environment info:')
    print(f'  Action size: {action_size} (type: {type(action_size)})')
    print(f'  State size: {state_size} (type: {type(state_size)})')
    print(f'  Action space: {env.action_space}')
    print(f'  Observation space: {env.observation_space}')

    # Ensure action_size is integer
    action_size = int(action_size)
    state_size = int(state_size)

    agent = DQNAgent(state_size, action_size)

    scores, episodes = [], []

    # Initialize CSV file
    csv_filename = os.path.join('results', 'training_results.csv')
    with open(csv_filename, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Episode', 'Score', 'Epsilon', 'Memory_Size', 'Avg_Action', 'Steps'])

    for e in range(EPISODES):
        done = False
        score = 0
        state, _ = env.reset()
        state = np.reshape(state, [1, state_size])
        
        actions_taken = []
        steps_completed = 0

        for step in range(MAX_STEPS):
            if agent.render:
                env.render()

            # get action for the current state and go one step in environment
            action = agent.get_action(state)
            actions_taken.append(action)
            
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            if step % 10 == 0:  # Print every 10 steps to reduce output
                print(f'Episode {e}, Step {step}: action={action}, reward={reward:.2f}')
                
            next_state = np.reshape(next_state, [1, state_size])
            
            # save the sample <s, a, r, s'> to the replay memory
            agent.append_sample(state[0], action, reward, next_state[0], done)
            
            # every time step do the training
            agent.train_model()
            
            score += reward
            state = next_state
            steps_completed += 1

            if done:
                # every episode update the target model to be same with model
                agent.update_target_model()
                break

        # Calculate average action for monitoring
        avg_action = np.mean(actions_taken) if actions_taken else 0
        
        print(f"\n📊 Episode {e}:")
        print(f"   Score: {score:.2f}")
        print(f"   Steps: {steps_completed}")
        print(f"   Memory: {len(agent.memory)}")
        print(f"   Epsilon: {agent.epsilon:.4f}")
        print(f"   Avg Action: {avg_action:.2f}")
        
        scores.append(score)
        episodes.append(e)
        
        # Save results every 10 episodes (changed from 100 for more frequent saves)
        if e % 10 == 0:
            with open(csv_filename, 'a', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([e, f"{score:.2f}", f"{agent.epsilon:.4f}", 
                               len(agent.memory), f"{avg_action:.2f}", steps_completed])
            print(f"✓ Results saved at episode {e}")
        
        #save the model
        if agent.save_model:
            agent.save(e)
    
    # Final save of all results
    with open(csv_filename, 'a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['FINAL', f"{np.mean(scores[-10:]):.2f}", f"{agent.epsilon:.4f}", 
                       len(agent.memory), '-', '-'])
    
    # Save all results at the end
    all_results_file = os.path.join('results', 'all_training_results.csv')
    with open(all_results_file, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Episode', 'Score', 'Epsilon', 'Memory_Size'])
        for i in range(len(scores)):
            writer.writerow([i, f"{scores[i]:.2f}", f"{agent.epsilon:.4f}", len(agent.memory)])
    
    # Plot results
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Training Scores
    plt.subplot(2, 2, 1)
    plt.plot(episodes, scores, 'b-', alpha=0.5, label='Scores')
    plt.xlabel('Episodes')
    plt.ylabel('Scores')
    plt.title('Training Scores')
    plt.grid(True, alpha=0.3)
    
    # Add moving average
    if len(scores) > 10:
        moving_avg = np.convolve(scores, np.ones(10)/10, mode='valid')
        plt.plot(episodes[9:], moving_avg, 'r-', linewidth=2, label='Moving Avg (10)')
    plt.legend()
    
    # Plot 2: Score Distribution
    plt.subplot(2, 2, 2)
    plt.hist(scores, bins=20, edgecolor='black', alpha=0.7)
    plt.xlabel('Score')
    plt.ylabel('Frequency')
    plt.title('Score Distribution')
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Epsilon Decay
    plt.subplot(2, 2, 3)
    plt.plot(episodes, [agent.epsilon] * len(episodes), 'g-', label='Final Epsilon')
    plt.xlabel('Episodes')
    plt.ylabel('Epsilon')
    plt.title('Epsilon Value (final)')
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Memory Size
    plt.subplot(2, 2, 4)
    plt.plot(episodes, [len(agent.memory)] * len(episodes), 'm-')
    plt.xlabel('Episodes')
    plt.ylabel('Memory Size')
    plt.title('Replay Memory Size')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join('results', 'singleagent_dqn.png'), dpi=150, bbox_inches='tight')
    plt.show()
    
    # Print summary statistics
    print("\n" + "="*50)
    print("TRAINING COMPLETED!")
    print("="*50)
    print(f"Results saved in: {csv_filename}")
    print(f"Plot saved in: results/singleagent_dqn.png")
    print(f"\n📈 Performance Summary:")
    print(f"   Total episodes: {len(scores)}")
    print(f"   Average score (last 10 episodes): {np.mean(scores[-10:]):.2f}")
    print(f"   Best score: {np.max(scores):.2f}")
    print(f"   Worst score: {np.min(scores):.2f}")
    print(f"   Score std deviation: {np.std(scores):.2f}")
    print(f"   Final epsilon: {agent.epsilon:.4f}")
    print(f"   Final memory size: {len(agent.memory)}")
    
    env.close()