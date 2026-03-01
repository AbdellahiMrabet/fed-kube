#!/usr/bin/env python3
"""
Federated Learning DQN Agent - Updated to match FL Server API with periodic CSV saving
"""

import os
import sys
import time
import json
import pickle
import requests
import numpy as np
import tensorflow as tf
from typing import List, Dict, Any, Optional
import logging
from dataclasses import dataclass
import threading
import gymnasium as gym
import random
from collections import deque
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Sequential
import keras
import matplotlib.pyplot as plt
import csv
import flkubernetes
import traceback

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class FLConfig:
    """Configuration for federated learning client"""
    server_url: str = os.getenv('FL_SERVER_URL', 'http://172.18.0.11:5000')
    client_id: str = os.getenv('CLIENT_ID', 'client-0')
    data_path: str = os.getenv('DATA_PATH', 'app/local_data')
    batch_size: int = int(os.getenv('BATCH_SIZE', '32'))
    learning_rate: float = float(os.getenv('LEARNING_RATE', '0.001'))
    upload_interval: int = int(os.getenv('UPLOAD_INTERVAL', '5'))
    max_retries: int = int(os.getenv('MAX_RETRIES', '3'))
    retry_delay: int = int(os.getenv('RETRY_DELAY', '2'))
    fl_enabled: bool = os.getenv('FL_ENABLED', 'true').lower() == 'true'
    min_clients: int = int(os.getenv('MIN_CLIENTS', '2'))
    save_interval: int = int(os.getenv('SAVE_INTERVAL', '100'))  # Save CSV every N episodes
    
    # DQN specific configs
    episodes: int = int(os.getenv('EPISODES', '1001'))
    max_steps: int = int(os.getenv('MAX_STEPS', '20'))
    render_mode: str = os.getenv('RENDER_MODE', 'human')
    env_name: str = os.getenv('ENV_NAME', 'flkubernetes/to-v0')

class FLDQNAgent:
    """Merged FL Client and DQN Agent - Compatible with FL Server"""
    def __init__(self, config: FLConfig):
        # FL Client attributes
        self.config = config
        self.session_active = False
        self.current_round = 0
        self.total_training_time = 0
        self.total_samples_trained = 0
        self.metrics_history = []
        self.heartbeat_thread = None
        self.stop_event = threading.Event()
        self.fl_connected = False
        self.fl_server_available = True
        self.server_status = "unknown"
        self.model_initialized = False
        
        # DQN Agent attributes
        self.render = False
        self.load_model = False
        self.save_model = True
        
        # Initialize environment
        self.env = gym.make(config.env_name, render_mode=config.render_mode)
        self.state_size = self.env.observation_space.shape[0]
        self.action_size = int(self.env.action_space.n)
        
        logger.info(f"Environment initialized: state_size={self.state_size}, action_size={self.action_size}")
        
        # DQN Hyperparameters
        self.discount_factor = 0.95
        self.learning_rate = config.learning_rate
        self.epsilon = 1.0
        self.epsilon_decay = 0.9995
        self.epsilon_min = 0.01
        self.dqn_batch_size = config.batch_size
        self.train_start = 500
        
        # FL-specific in DQN
        self.fl_round_interval = 3
        self.steps_since_last_fl = 0
        self.pending_fl_round = False
        self.last_fl_round_time = time.time()
        self.fl_cooldown = 30  # Minimum seconds between FL rounds
        
        # Replay memory
        self.memory = deque(maxlen=2000)
        
        # Create models
        self.model = self._build_dqn_model()
        self.target_model = self._build_dqn_model()
        self.update_target_model()
        
        # Training metrics
        self.scores = []
        self.episodes_list = []
        self.moving_avg_scores = []
        self.epsilon_history = []
        self.fl_rounds_count = []
        self.best_score = -np.inf
        
        # Create results directory
        os.makedirs("results", exist_ok=True)
        
        # Try to load existing results if any
        self._load_existing_results()
    
    def _load_existing_results(self):
        """Load existing results if available"""
        results_path = "results/training_results.csv"
        if os.path.exists(results_path):
            try:
                with open(results_path, 'r') as file:
                    reader = csv.reader(file)
                    next(reader)  # Skip header
                    for row in reader:
                        if len(row) >= 5:
                            self.episodes_list.append(int(row[0]))
                            self.scores.append(float(row[1]))
                            self.moving_avg_scores.append(float(row[2]))
                            self.epsilon_history.append(float(row[3]))
                            self.fl_rounds_count.append(int(row[4]))
                logger.info(f"Loaded {len(self.scores)} existing episodes from {results_path}")
            except Exception as e:
                logger.warning(f"Could not load existing results: {e}")
    
    def _build_dqn_model(self):
        """Build the DQN neural network model"""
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
    
    # FL Client Methods - Updated to match server API
    def register_with_server(self):
        """Register this client with the FL server"""
        if not self.config.fl_enabled:
            logger.info("FL is disabled, skipping registration")
            return True
            
        url = f"{self.config.server_url}/register"
        payload = {
            'client_id': self.config.client_id,
            'state_size': self.state_size,
            'action_size': self.action_size
        }
        
        logger.info(f"Registering with server at {url}")
        logger.debug(f"Registration payload: {payload}")
        
        for attempt in range(self.config.max_retries):
            try:
                response = requests.post(url, json=payload, timeout=10)
                
                logger.info(f"Registration response status: {response.status_code}")
                if response.text:
                    logger.debug(f"Registration response: {response.text[:200]}")
                
                if response.status_code == 200:
                    data = response.json()
                    self.server_status = 'registered'
                    logger.info(f"Successfully registered with server. Total clients: {data.get('total_clients')}")
                    self.fl_connected = True
                    self.model_initialized = data.get('server_ready', False)
                    return True
                    
                else:
                    logger.warning(f"Registration failed: {response.status_code}")
                    if response.text:
                        logger.warning(f"Response: {response.text}")
                        
            except requests.exceptions.ConnectionError as e:
                logger.warning(f"Cannot connect to FL server at {self.config.server_url}: {e}")
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay)
            except requests.exceptions.RequestException as e:
                logger.warning(f"Registration attempt {attempt + 1} failed: {e}")
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay)
            except Exception as e:
                logger.error(f"Unexpected error during registration: {e}")
                traceback.print_exc()
        
        logger.warning("Failed to register with server, continuing without FL")
        self.fl_connected = False
        self.fl_server_available = False
        return False
    
    def fetch_global_model(self):
        """Get latest global model from server"""
        if not self.config.fl_enabled or not self.fl_server_available:
            return False
            
        url = f"{self.config.server_url}/get_model"
        params = {'client_id': self.config.client_id}
        
        logger.debug(f"Fetching global model from {url}")
        
        for attempt in range(self.config.max_retries):
            try:
                response = requests.get(url, params=params, timeout=10)
                
                logger.debug(f"Fetch model response status: {response.status_code}")
                
                if response.status_code == 200:
                    data = response.json()
                    
                    weights_lists = data.get('weights')
                    if weights_lists:
                        # Convert lists back to numpy arrays
                        try:
                            global_weights = [np.array(w, dtype=np.float32) for w in weights_lists]
                            
                            # Update local model with global weights
                            self.model.set_weights(global_weights)
                            self.target_model.set_weights(global_weights)
                            
                            self.current_round = data.get('round', self.current_round)
                            logger.info(f"Successfully fetched global model (round {self.current_round})")
                            self.fl_connected = True
                            return True
                        except Exception as e:
                            logger.error(f"Error converting weights: {e}")
                            return False
                    else:
                        logger.warning("No weights in response")
                        return False
                    
                elif response.status_code == 202:
                    data = response.json()
                    logger.info(f"Server status: {data.get('message', 'Waiting for model initialization')}")
                    return False
                    
                elif response.status_code == 503:
                    logger.warning("Model not initialized on server yet")
                    return False
                    
                else:
                    logger.warning(f"Failed to fetch model: {response.status_code}")
                    if response.text:
                        logger.debug(f"Response: {response.text[:200]}")
                    
            except requests.exceptions.ConnectionError as e:
                logger.warning(f"Cannot connect to FL server at {self.config.server_url}: {e}")
                self.fl_server_available = False
                return False
            except requests.exceptions.RequestException as e:
                logger.warning(f"Fetch attempt {attempt + 1} failed: {e}")
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay)
            except Exception as e:
                logger.error(f"Error processing model: {e}")
                traceback.print_exc()
                break
        
        return False
    
    def submit_local_update(self, training_result, num_samples):
        """Submit local model update to server with enhanced error handling"""
        if not self.config.fl_enabled or not self.fl_server_available:
            return False
            
        local_weights = self.model.get_weights()
        
        # Convert numpy arrays to lists for JSON serialization
        try:
            weights_serializable = []
            for w in local_weights:
                if isinstance(w, np.ndarray):
                    weights_serializable.append(w.tolist())
                else:
                    weights_serializable.append(w)
        except Exception as e:
            logger.error(f"Error converting weights to serializable format: {e}")
            return False
        
        update_data = {
            'client_id': self.config.client_id,
            'round': self.current_round,
            'weights': weights_serializable,
            'num_samples': num_samples,
            'metrics': {
                'loss': float(training_result.get('loss', 0)),
                'accuracy': float(training_result.get('accuracy', 0)),
                'episode_score': float(training_result.get('episode_score', 0)),
                'epsilon': float(self.epsilon)
            }
        }
        
        url = f"{self.config.server_url}/upload_update"
        
        logger.info(f"Submitting update to {url} for round {self.current_round}")
        logger.debug(f"Update data size: {len(str(update_data))} bytes")
        
        for attempt in range(self.config.max_retries):
            try:
                response = requests.post(url, json=update_data, timeout=30)
                
                logger.info(f"Submission response status: {response.status_code}")
                
                if response.status_code == 200:
                    data = response.json()
                    logger.info(f"Update submitted successfully. Status: {data.get('status')}")
                    
                    # Check if aggregation happened
                    if data.get('status') == 'aggregated':
                        logger.info(f"Model aggregated! New round: {data.get('current_round')}")
                        self.current_round = data.get('current_round', self.current_round)
                    
                    return True
                    
                elif response.status_code == 202:
                    data = response.json()
                    logger.info(f"Update accepted: {data.get('message', 'Processing')}")
                    return True
                    
                else:
                    logger.warning(f"Submission failed with status {response.status_code}")
                    if response.text:
                        logger.error(f"Error response: {response.text[:500]}")
                        
                        # Try to parse error message
                        try:
                            error_data = response.json()
                            logger.error(f"Error details: {error_data}")
                        except:
                            pass
                    
            except requests.exceptions.ConnectionError as e:
                logger.warning(f"Cannot connect to FL server at {self.config.server_url}: {e}")
                self.fl_server_available = False
                return False
            except requests.exceptions.RequestException as e:
                logger.warning(f"Submission attempt {attempt + 1} failed: {e}")
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay)
            except Exception as e:
                logger.error(f"Unexpected error during submission: {e}")
                traceback.print_exc()
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay)
        
        return False
    
    def check_server_status(self):
        """Check the status of the FL server"""
        if not self.config.fl_enabled:
            return True
            
        url = f"{self.config.server_url}/status"
        
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                data = response.json()
                self.server_status = 'connected'
                logger.info(f"Server status: Round {data.get('current_round')}, "
                           f"Clients: {data.get('registered_clients')}, "
                           f"Updates: {data.get('pending_updates')}/{data.get('min_clients')}, "
                           f"Model initialized: {data.get('model_initialized')}")
                
                if data.get('model_initialized'):
                    self.model_initialized = True
                    
                return True
        except Exception as e:
            logger.debug(f"Status check failed: {e}")
        return False
    
    def send_heartbeat(self):
        """Send periodic heartbeat to server (using status check)"""
        return self.check_server_status()
    
    def heartbeat_worker(self):
        """Background thread for sending heartbeats"""
        while not self.stop_event.is_set():
            if self.fl_server_available:
                try:
                    self.send_heartbeat()
                except Exception as e:
                    logger.debug(f"Heartbeat failed: {e}")
            
            self.stop_event.wait(self.config.upload_interval)
    
    # DQN Agent Methods
    def update_target_model(self):
        """Update target model weights to match main model"""
        self.target_model.set_weights(self.model.get_weights())
    
    def get_action(self, state):
        """Select action using epsilon-greedy policy with FL scheduling"""
        self.steps_since_last_fl += 1
        
        # Check if it's time for FL round and we're not in cooldown
        time_since_last_fl = time.time() - self.last_fl_round_time
        
        if (self.config.fl_enabled and self.fl_server_available and 
            self.steps_since_last_fl >= self.fl_round_interval and
            time_since_last_fl >= self.fl_cooldown):
            
            self.steps_since_last_fl = 0
            self.pending_fl_round = True
            logger.debug("FL round scheduled")
            return self.action_size - 1  # Last action is FL round
        
        if np.random.rand() <= self.epsilon:
            # Exclude FL action if FL is disabled
            if self.config.fl_enabled and self.fl_server_available:
                return random.randrange(self.action_size - 1)
            else:
                return random.randrange(self.action_size)
        else:
            q_values = self.model.predict(state, verbose=0)
            return np.argmax(q_values[0])
    
    def append_sample(self, state, action, reward, next_state, done):
        """Store experience in replay memory"""
        self.memory.append((state, action, reward, next_state, done))
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def train_model(self):
        """Train model using experience replay"""
        if len(self.memory) < self.train_start:
            return None
        
        batch_size = min(self.dqn_batch_size, len(self.memory))
        mini_batch = random.sample(self.memory, batch_size)
        
        update_inputs = np.zeros((batch_size, self.state_size))
        update_targets = np.zeros((batch_size, self.action_size))
        
        for i in range(batch_size):
            state, action, reward, next_state, done = mini_batch[i]
            
            target = self.model.predict(state, verbose=0)[0]
            
            if done:
                target[action] = reward
            else:
                target[action] = reward + self.discount_factor * \
                                 np.amax(self.target_model.predict(next_state, verbose=0)[0])
            
            update_inputs[i] = state
            update_targets[i] = target
        
        history = self.model.fit(update_inputs, update_targets,
                                batch_size=batch_size,
                                epochs=1,
                                verbose=0)
        
        return history
    
    def save_model_checkpoint(self, episode, suffix=""):
        """Save model checkpoint"""
        if episode % 25 == 0:
            filename = f"results/model_ep{episode}{suffix}.keras"
            self.model.save(filename)
            logger.info(f"Model saved to {filename}")
            return filename
        return None
    
    def save_training_results_csv(self):
        """Save training results to CSV file"""
        results_path = "results/training_results.csv"
        
        try:
            with open(results_path, 'w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(['Episode', 'Score', 'Moving_Avg', 'Epsilon', 'FL_Rounds'])
                for i in range(len(self.scores)):
                    writer.writerow([
                        self.episodes_list[i], 
                        self.scores[i], 
                        self.moving_avg_scores[i] if i < len(self.moving_avg_scores) else self.scores[i],
                        self.epsilon_history[i],
                        self.fl_rounds_count[i] if i < len(self.fl_rounds_count) else 0
                    ])
            
            logger.info(f"Training results saved to {results_path} ({len(self.scores)} episodes)")
            return True
        except Exception as e:
            logger.error(f"Failed to save training results: {e}")
            return False
    
    # Training Methods
    def perform_fl_round(self, episode_score, num_samples):
        """Execute a federated learning round"""
        if not self.config.fl_enabled or not self.fl_server_available:
            return False
        
        self.last_fl_round_time = time.time()
        self.pending_fl_round = False
        
        logger.info(f"Starting FL round {self.current_round}")
        
        # First, check server status
        self.check_server_status()
        
        # Try to fetch global model
        if self.fetch_global_model():
            # Prepare training result
            training_result = {
                'loss': self.metrics_history[-1].get('loss', 0) if self.metrics_history else 0,
                'accuracy': self.metrics_history[-1].get('accuracy', 0) if self.metrics_history else 0,
                'episode_score': episode_score
            }
            
            # Submit local update
            if self.submit_local_update(training_result, num_samples):
                logger.info(f"FL round {self.current_round} completed")
                return True
        else:
            logger.warning("Could not fetch global model, skipping FL round")
        
        return False
    
    def train_episode(self, episode):
        """Train for a single episode"""
        state, _ = self.env.reset()
        #print('state {}, stat size {}'.format(state, self.state_size))
        state = np.reshape(state, [1, self.state_size])
        score = 0
        fl_rounds = 0
        episode_start_time = time.time()
        episode_loss = 0
        steps_completed = 0
        
        for step in range(self.config.max_steps):
            time.sleep(15)  # Simulate real-time delay
            
            # Get action
            action = self.get_action(state)
            
            # Track FL rounds
            if self.config.fl_enabled and self.fl_server_available:
                if action == self.action_size - 1 or self.pending_fl_round:
                    fl_rounds += 1
                    # Perform FL round with current step count as samples
                    success = self.perform_fl_round(score, step + 1)
                    if success:
                        logger.info(f"FL round completed successfully at step {step}")
            
            # Take action
            next_state, reward, terminated, truncated, info = self.env.step(action)
            
            done = terminated or truncated
            next_state = np.reshape(next_state, [1, self.state_size])
            
            # Store experience
            self.append_sample(state, action, reward, next_state, done)
            
            # Train agent
            history = self.train_model()
            
            # Track loss if available
            if history and history.history:
                if 'loss' in history.history:
                    episode_loss = history.history['loss'][-1]
            
            # Update state and score
            state = next_state
            score += reward
            steps_completed = step + 1
            
            if done:
                break
        
        episode_time = time.time() - episode_start_time
        
        # Update metrics
        self.total_training_time += episode_time
        self.total_samples_trained += steps_completed
        
        # Store episode metrics
        episode_metrics = {
            'episode': episode,
            'score': score,
            'fl_rounds': fl_rounds,
            'epsilon': self.epsilon,
            'time': episode_time,
            'steps': steps_completed,
            'loss': episode_loss,
            'fl_connected': self.fl_connected,
            'fl_server_available': self.fl_server_available
        }
        self.metrics_history.append(episode_metrics)
        
        return score, fl_rounds, episode_time
    
    def run_training(self):
        """Main training loop combining FL and DQN"""
        logger.info(f"Starting FL DQN Agent: {self.config.client_id}")
        logger.info(f"FL Enabled: {self.config.fl_enabled}")
        logger.info(f"Server URL: {self.config.server_url}")
        logger.info(f"CSV Save Interval: Every {self.config.save_interval} episodes")
        
        # Register with FL server if enabled
        if self.config.fl_enabled:
            if self.register_with_server():
                # Check initial server status
                self.check_server_status()
                
                # Start heartbeat thread
                self.heartbeat_thread = threading.Thread(target=self.heartbeat_worker)
                self.heartbeat_thread.daemon = True
                self.heartbeat_thread.start()
                
                # Try to fetch initial model
                self.fetch_global_model()
        else:
            logger.info("FL is disabled, running in standalone mode")
        
        self.session_active = True
        
        try:
            start_episode = len(self.scores)  # Resume from where we left off
            for episode in range(start_episode, self.config.episodes):
                logger.info(f"\n=== Episode {episode + 1}/{self.config.episodes} ===")
                logger.info(f"Epsilon: {self.epsilon:.4f}")
                if self.config.fl_enabled:
                    logger.info(f"FL Round: {self.current_round}")
                
                # Train episode
                score, fl_rounds, episode_time = self.train_episode(episode)
                
                # Update target network periodically
                if episode % 10 == 0:
                    self.update_target_model()
                
                # Save metrics
                self.scores.append(score)
                self.episodes_list.append(episode)
                self.epsilon_history.append(self.epsilon)
                self.fl_rounds_count.append(fl_rounds)
                
                # Calculate moving average
                window = min(20, len(self.scores))
                moving_avg = np.mean(self.scores[-window:]) if len(self.scores) >= window else score
                self.moving_avg_scores.append(moving_avg)
                
                # Save best model
                if score > self.best_score:
                    self.best_score = score
                    self.model.save("results/best_model.keras")
                    logger.info(f"New best model saved with score: {score:.2f}")
                
                # Print episode summary
                logger.info(f"Score: {score:.2f}, "
                          f"Moving Avg: {moving_avg:.2f}, "
                          f"FL Rounds: {fl_rounds}, "
                          f"Time: {episode_time:.1f}s")
                
                # Save model checkpoint
                if self.save_model:
                    self.save_model_checkpoint(episode)
                
                # Save CSV every N episodes
                if (episode + 1) % self.config.save_interval == 0:
                    self.save_training_results_csv()
                    logger.info(f"Checkpoint saved at episode {episode + 1}")
                
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        except Exception as e:
            logger.error(f"Training error: {e}")
            traceback.print_exc()
        finally:
            self.shutdown()
    
    def shutdown(self):
        """Clean shutdown of client"""
        logger.info("Shutting down FL DQN agent...")
        self.session_active = False
        self.stop_event.set()
        
        if self.heartbeat_thread:
            self.heartbeat_thread.join(timeout=5)
        
        # Close environment
        self.env.close()
        
        # Save final state and results
        self.save_training_results_csv()
        
        # Save final model
        self.model.save("final_model.keras")
        logger.info("Final model saved to final_model.keras")
        
        # Generate final plots
        self.plot_training_results()
        
        logger.info("FL DQN agent shutdown complete")
    
    def plot_training_results(self):
        """Generate training visualization plots"""
        if len(self.scores) == 0:
            logger.warning("No scores to plot")
            return
            
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Smooth function
        def smooth_data(data, window_size=10):
            if len(data) < window_size:
                return data
            return np.convolve(data, np.ones(window_size)/window_size, mode='valid')
        
        # Scores plot
        axes[0, 0].plot(self.episodes_list, self.scores, alpha=0.5, label='Raw scores')
        if len(self.scores) > 20:
            smoothed = smooth_data(self.scores, 20)
            axes[0, 0].plot(self.episodes_list[len(self.episodes_list)-len(smoothed):], 
                           smoothed, 'r-', linewidth=2, label='Smoothed')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].set_title('Training Scores')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Moving average plot
        axes[0, 1].plot(self.episodes_list, self.moving_avg_scores, 'g-', linewidth=2)
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Moving Average Score')
        axes[0, 1].set_title(f'Moving Average (Window: {min(20, len(self.scores))})')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Epsilon decay plot
        axes[1, 0].plot(self.episodes_list, self.epsilon_history, 'b-', linewidth=2)
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Epsilon')
        axes[1, 0].set_title('Exploration Rate Decay')
        axes[1, 0].grid(True, alpha=0.3)
        
        # FL rounds plot
        axes[1, 1].plot(self.episodes_list, self.fl_rounds_count, 'm-', linewidth=2)
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('FL Rounds')
        axes[1, 1].set_title('FL Rounds per Episode')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("results/training_summary.png", dpi=150, bbox_inches='tight')
        plt.show()
        logger.info("Training plots saved to results/training_summary.png")

def main():
    """Main entry point"""
    # Load configuration from environment
    config = FLConfig()
    
    # Override with command line arguments if provided
    if len(sys.argv) > 1:
        config.client_id = sys.argv[1]
    if len(sys.argv) > 2:
        config.server_url = sys.argv[2]
    if len(sys.argv) > 3:
        config.episodes = int(sys.argv[3])
    if len(sys.argv) > 4:
        config.fl_enabled = sys.argv[4].lower() == 'true'
    if len(sys.argv) > 5:
        config.save_interval = int(sys.argv[5])
    
    logger.info(f"Starting FL DQN Agent Configuration:")
    logger.info(f"  Client ID: {config.client_id}")
    logger.info(f"  Server URL: {config.server_url}")
    logger.info(f"  Environment: {config.env_name}")
    logger.info(f"  Episodes: {config.episodes}")
    logger.info(f"  FL Enabled: {config.fl_enabled}")
    logger.info(f"  Save Interval: {config.save_interval}")
    logger.info(f"  Batch Size: {config.batch_size}")
    logger.info(f"  Learning Rate: {config.learning_rate}")
    
    # Create and run merged agent
    agent = FLDQNAgent(config)
    
    # Handle graceful shutdown
    import signal
    def signal_handler(sig, frame):
        logger.info("Received shutdown signal")
        agent.shutdown()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Run the training
    agent.run_training()

if __name__ == "__main__":
    main()
