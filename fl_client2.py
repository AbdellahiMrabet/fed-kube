# fl_client.py
import csv
import os
import sys
import time
import json
import requests
import socket
import gymnasium as gym
import numpy as np
from collections import deque
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Sequential
import tensorflow as tf
import keras
import flkubernetes
import random
import subprocess

# FL Server configuration
FL_SERVER_URL = os.getenv('FL_SERVER_URL', 'http://172.20.0.10:5000')
CLIENT_ID = os.getenv('CLIENT_ID', socket.gethostname())
EPOCHS_PER_ROUND = int(os.getenv('EPOCHS_PER_ROUND', 3))
BATCH_SIZE = int(os.getenv('BATCH_SIZE', 32))
LEARNING_RATE = float(os.getenv('LEARNING_RATE', 0.01))
FOG_NB = int(os.getenv('FOG_NODES', 4))  # Number of fog nodes

class FLClient:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.client_id = CLIENT_ID
        
        # Local training hyperparameters
        self.discount_factor = 0.95
        self.learning_rate = LEARNING_RATE
        self.batch_size = BATCH_SIZE
        self.epochs_per_round = EPOCHS_PER_ROUND
        
        # Replay memory
        self.memory = deque(maxlen=2000)
        self.train_start = 500
        
        # Build local model
        self.local_model = self.build_model()
        
        # Register with server
        self.register_with_server()
        
        # Get initial global model
        self.download_global_model()
        
        # NEW: Observation tracking
        self.last_local_observation = None
        self.last_aggregated_observation = None
        
        print(f"FL Client {self.client_id} initialized")
        print(f"State size: {state_size}, Action size: {action_size}")
        print(f"Server URL: {FL_SERVER_URL}")
        print(f"Fog nodes: {FOG_NB}")
    
    def build_model(self):
        """Build the neural network model with correct dimensions"""
        model = Sequential([
            Dense(64, input_dim=self.state_size, activation='relu', 
                  kernel_initializer='he_uniform'),
            Dense(64, activation='relu', kernel_initializer='he_uniform'),
            Dense(64, activation='relu', kernel_initializer='he_uniform'),
            Dense(self.action_size, activation='linear', 
                  kernel_initializer='he_uniform')
        ])
        
        model.compile(
            loss='huber',
            optimizer=Adam(learning_rate=self.learning_rate),
            metrics=['mae']
        )
        return model
    
    def register_with_server(self):
        """Register this client with the FL server and send model dimensions"""
        try:
            response = requests.post(
                f"{FL_SERVER_URL}/register",
                json={
                    'client_id': self.client_id,
                    'state_size': self.state_size,
                    'action_size': self.action_size
                },
                timeout=10
            )
            if response.status_code == 200:
                print(f"Successfully registered with server")
            else:
                print(f"Registration failed: {response.status_code}")
        except Exception as e:
            print(f"Error registering with server: {e}")
    
    def download_global_model(self):
        """Download latest global model from server"""
        max_retries = 5
        retry_delay = 5
        
        for attempt in range(max_retries):
            try:
                response = requests.get(
                    f"{FL_SERVER_URL}/get_model",
                    params={'client_id': self.client_id},
                    timeout=10
                )
                
                if response.status_code == 200:
                    data = response.json()
                    weights = [np.array(w) for w in data['weights']]
                    
                    # Verify shape compatibility
                    expected_shapes = [w.shape for w in self.local_model.get_weights()]
                    received_shapes = [w.shape for w in weights]
                    
                    if expected_shapes == received_shapes:
                        self.local_model.set_weights(weights)
                        self.current_round = data['round']
                        print(f"Downloaded global model (round {self.current_round})")
                        return True
                    else:
                        print(f"Shape mismatch - Expected: {expected_shapes}, Got: {received_shapes}")
                        
                elif response.status_code == 202:
                    print(f"Server not ready (attempt {attempt + 1}/{max_retries})")
                else:
                    print(f"Failed to download model: {response.status_code}")
                    
            except Exception as e:
                print(f"Error downloading model (attempt {attempt + 1}/{max_retries}): {e}")
            
            if attempt < max_retries - 1:
                print(f"Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
        
        print("Using initial local model (no global model received)")
        self.current_round = 0
        return False
    
    # NEW: Get local node observations
    def get_local_node_observations(self):
        """Get node utilization observations using kubectl"""
        observations = []
        
        try:
            # Run kubectl top node command
            result = subprocess.run(
                ['kubectl', 'top', 'node'],
                capture_output=True,
                text=True,
                check=True
            )
            tpnd = result.stdout
            
            if len(tpnd) > 0:
                lines = tpnd.strip().split('\n')
                # Skip header line (first line)
                for i in range(1, len(lines)):
                    try:
                        parts = lines[i].split()
                        if len(parts) >= 5:
                            cpu_percent = float(parts[2].replace('%', ''))
                            mem_percent = float(parts[4].replace('%', ''))
                            normalized = (cpu_percent + mem_percent) / 200
                            observations.append(normalized)
                    except (IndexError, ValueError) as e:
                        observations.append(np.random.rand())
            else:
                # If no data, add random values
                for _ in range(FOG_NB):
                    observations.append(np.random.rand())
                    
        except subprocess.CalledProcessError as e:
            print(f"Error running kubectl top: {e}")
            for _ in range(FOG_NB):
                observations.append(np.random.rand())
        except FileNotFoundError:
            print("kubectl not found in path")
            for _ in range(FOG_NB):
                observations.append(np.random.rand())
        
        # Ensure we have exactly FOG_NB observations
        while len(observations) < FOG_NB:
            observations.append(np.random.rand())
        observations = observations[:FOG_NB]
        
        self.last_local_observation = np.array(observations, dtype=np.float64)
        return self.last_local_observation
    
    # NEW: Send observation to server
    def send_observation_to_server(self, observation, round_num=None):
        """Send local observation to server"""
        if round_num is None:
            round_num = getattr(self, 'current_round', 0)
        
        try:
            response = requests.post(
                f"{FL_SERVER_URL}/send_observation",
                json={
                    'client_id': self.client_id,
                    'observation': observation.tolist() if isinstance(observation, np.ndarray) else observation,
                    'round': round_num
                },
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                print(f"📤 Sent observation to server. Collected: {data.get('collected')}/{data.get('expected')}")
                return True
            else:
                print(f"Failed to send observation: {response.status_code}")
                return False
                
        except Exception as e:
            print(f"Error sending observation: {e}")
            return False
    
    # NEW: Get aggregated observation from server
    def get_aggregated_observation_from_server(self, round_num=None, max_retries=30, retry_delay=2):
        """Get aggregated observation from server with retries"""
        if round_num is None:
            round_num = getattr(self, 'current_round', 0)
        
        for attempt in range(max_retries):
            try:
                response = requests.get(
                    f"{FL_SERVER_URL}/get_aggregated_observation",
                    params={
                        'client_id': self.client_id,
                        'round': round_num
                    },
                    timeout=5
                )
                
                if response.status_code == 200:
                    data = response.json()
                    if data['observation'] is not None:
                        obs = np.array(data['observation'], dtype=np.float64)
                        self.last_aggregated_observation = obs
                        print(f"📥 Received aggregated observation (round {data['round']})")
                        return obs
                    else:
                        print(f"⏳ Waiting for other clients... ({data.get('collected')}/{data.get('expected')})")
                
                elif response.status_code == 202:
                    data = response.json()
                    print(f"⏳ Aggregation not ready: {data.get('collected')}/{data.get('expected')} collected")
                
                time.sleep(retry_delay)
                
            except Exception as e:
                print(f"❌ Retrieval error: {e}")
                time.sleep(retry_delay)
        
        print("⚠️ Timeout waiting for aggregated observation, using local")
        return self.last_local_observation if self.last_local_observation is not None else None
    
    # NEW: Combined observation method for RL
    def get_combined_observation(self):
        """Get combined observation (node metrics + FL metrics)"""
        # Get local node observations
        node_obs = self.get_local_node_observations()
        
        # Send to server for aggregation
        self.send_observation_to_server(node_obs)
        
        # Get aggregated observation from server
        aggregated_node_obs = self.get_aggregated_observation_from_server()
        
        if aggregated_node_obs is None:
            aggregated_node_obs = node_obs
        
        # Create FL metrics
        fl_metrics = np.array([
            len(getattr(self, 'memory', [])) / 2000,  # Memory utilization
            self.epsilon if hasattr(self, 'epsilon') else 0.5,  # Exploration rate
            self.current_round / 100,  # Normalized round
            len(self.memory) / max(len(self.memory), 1)  # Training progress
        ], dtype=np.float64)
        
        # Combine node observations and FL metrics
        combined = np.concatenate([aggregated_node_obs, fl_metrics])
        
        # Ensure correct state size
        if len(combined) < self.state_size:
            # Pad if needed
            combined = np.pad(combined, (0, self.state_size - len(combined)))
        elif len(combined) > self.state_size:
            # Truncate if needed
            combined = combined[:self.state_size]
        
        return combined
    
    def get_action(self, state, epsilon):
        """Select action using epsilon-greedy policy"""
        if np.random.rand() <= epsilon:
            return np.random.randint(self.action_size)
        else:
            q_values = self.local_model.predict(state, verbose=0)
            return np.argmax(q_values[0])
    
    def append_sample(self, state, action, reward, next_state, done):
        """Store experience in replay memory"""
        self.memory.append((state, action, reward, next_state, done))
    
    def train_local_model(self):
        """Train local model on collected experiences"""
        if len(self.memory) < self.train_start:
            return 0
        
        batch_size = min(self.batch_size, len(self.memory))
        mini_batch = random.sample(self.memory, batch_size)
        
        states = np.zeros((batch_size, self.state_size))
        next_states = np.zeros((batch_size, self.state_size))
        actions, rewards, dones = [], [], []
        
        for i in range(batch_size):
            states[i] = mini_batch[i][0]
            actions.append(mini_batch[i][1])
            rewards.append(mini_batch[i][2])
            next_states[i] = mini_batch[i][3]
            dones.append(mini_batch[i][4])
        
        current_q = self.local_model.predict(states, verbose=0)
        next_q = self.local_model.predict(next_states, verbose=0)
        
        for i in range(batch_size):
            if dones[i]:
                current_q[i][actions[i]] = rewards[i]
            else:
                current_q[i][actions[i]] = rewards[i] + \
                    self.discount_factor * np.max(next_q[i])
        
        history = self.local_model.fit(
            states, current_q,
            batch_size=batch_size,
            epochs=1,
            verbose=0
        )
        
        return history.history['loss'][0]
    
    def upload_model_update(self, num_samples):
        """Upload local model weights to server"""
        try:
            weights = self.local_model.get_weights()
            weights_serializable = [w.tolist() for w in weights]
            
            response = requests.post(
                f"{FL_SERVER_URL}/upload_update",
                json={
                    'client_id': self.client_id,
                    'round': self.current_round,
                    'weights': weights_serializable,
                    'num_samples': num_samples
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                print(f"Upload successful: {result.get('status')}")
                if result.get('status') == 'aggregated':
                    print(f"Model aggregated! New round: {result.get('current_round')}")
                    # Download the new global model
                    self.download_global_model()
                return True
            else:
                print(f"Upload failed: {response.status_code}")
                return False
                
        except Exception as e:
            print(f"Error uploading model: {e}")
            return False

def main():
    # Create environment to get actual dimensions
    env = gym.make('flkubernetes/to-v0', render_mode="human")
    
    # Get environment dimensions - this will be the correct values
    state_size = env.observation_space.shape[0]
    action_size = int(env.action_space.n)
    
    print(f"Environment dimensions - State size: {state_size}, Action size: {action_size}")
    
    # Create FL client with correct dimensions
    client = FLClient(state_size, action_size)
    
    # Training metrics
    episode_rewards = []
    episode_losses = []
    epsilon = 1.0
    epsilon_decay = 0.995
    epsilon_min = 0.01
    client.epsilon = epsilon  # Store for FL metrics
    
    # Main training loop
    for episode in range(1000):
        # Get initial observation using our new method
        initial_obs = client.get_combined_observation()
        state = np.reshape(initial_obs, [1, state_size])
        
        total_reward = 0
        episode_loss = 0
        train_steps = 0
        
        done = False
        while not done:
            # Select action
            action = client.get_action(state, epsilon)
            print(f"Episode {episode + 1}, Step {train_steps + 1}: Action selected = {action}")
            
            # Take action
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Get next observation using our new method
            next_obs = client.get_combined_observation()
            next_state = np.reshape(next_obs, [1, state_size])
            
            # Store experience
            client.append_sample(state[0], action, reward, next_state[0], done)
            
            # Train local model
            loss = client.train_local_model()
            if loss > 0:
                episode_loss += loss
                train_steps += 1
            
            state = next_state
            total_reward += reward
        
        # Decay epsilon
        if epsilon > epsilon_min:
            epsilon *= epsilon_decay
        client.epsilon = epsilon
        
        # Record metrics
        episode_rewards.append(total_reward)
        avg_loss = episode_loss / max(train_steps, 1)
        episode_losses.append(avg_loss)
        
        print(f"Episode {episode + 1}: Reward = {total_reward:.2f}, "
              f"Loss = {avg_loss:.4f}, Epsilon = {epsilon:.4f}")
        
        # Federated learning round
        if (episode + 1) % EPOCHS_PER_ROUND == 0:
            print(f"\n--- Starting FL round after episode {episode + 1} ---")
            num_samples = len(client.memory)
            client.upload_model_update(num_samples)
            print("--- FL round completed ---\n")
        
        # Save local checkpoint periodically
        if (episode + 1) % 50 == 0:
            os.makedirs("/app/local_data", exist_ok=True)
            client.local_model.save(f"/app/local_data/model_ep{episode + 1}.keras")
            print(f"Local model saved at episode {episode + 1}")
    
    # Final upload
    print("\n--- Training completed, performing final FL round ---")
    client.upload_model_update(len(client.memory))
    
    env.close()
    print("Training finished!")

if __name__ == "__main__":
    main()
