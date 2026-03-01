#!/usr/bin/env python3
"""
Federated Learning Client
This runs in each client pod and communicates with the FL server.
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

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class FLConfig:
    """Configuration for federated learning client"""
    server_url: str = os.getenv('FL_SERVER_URL', 'http://host.k3d.internal:8081')
    client_id: str = os.getenv('CLIENT_ID', 'client-0')
    data_path: str = os.getenv('DATA_PATH', '/app/local_data')
    epochs_per_round: int = int(os.getenv('EPOCHS_PER_ROUND', '3'))
    batch_size: int = int(os.getenv('BATCH_SIZE', '32'))
    learning_rate: float = float(os.getenv('LEARNING_RATE', '0.01'))
    upload_interval: int = int(os.getenv('UPLOAD_INTERVAL', '5'))
    max_retries: int = int(os.getenv('MAX_RETRIES', '3'))
    retry_delay: int = int(os.getenv('RETRY_DELAY', '2'))

class FLModel:
    """Local model for federated learning"""
    def __init__(self, input_shape=10, num_classes=4, learning_rate=0.01):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.model = self._build_model()
        self.global_weights = None
        
    def _build_model(self):
        """Build the neural network model"""
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(64, activation='relu', 
                                  input_shape=(self.input_shape,)),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def set_weights(self, weights):
        """Set model weights from global model"""
        self.model.set_weights(weights)
        self.global_weights = weights
        
    def get_weights(self):
        """Get current model weights"""
        return self.model.get_weights()
    
    def get_weight_difference(self):
        """Calculate weight difference between local and global model"""
        if self.global_weights is None:
            return None
        local_weights = self.get_weights()
        return [local - global_w for local, global_w in 
                zip(local_weights, self.global_weights)]
    
    def train_local(self, x_train, y_train, epochs=3, batch_size=32):
        """Train on local data"""
        if len(x_train) == 0:
            logger.warning("No training data available")
            return {'weights': self.get_weights(), 'loss': 0, 'accuracy': 0, 
                    'training_time': 0, 'samples_trained': 0}
        
        # Record training metrics
        start_time = time.time()
        
        history = self.model.fit(
            x_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            verbose=0
        )
        
        training_time = time.time() - start_time
        final_loss = history.history['loss'][-1]
        
        # Handle different metric names
        accuracy_key = 'accuracy' if 'accuracy' in history.history else 'acc'
        final_accuracy = history.history[accuracy_key][-1] if accuracy_key in history.history else 0
        
        logger.info(f"Local training complete - Loss: {final_loss:.4f}, Accuracy: {final_accuracy:.4f}")
        
        return {
            'weights': self.get_weights(),
            'loss': final_loss,
            'accuracy': final_accuracy,
            'training_time': training_time,
            'samples_trained': len(x_train)
        }

class DataManager:
    """Manages local data for the FL client"""
    def __init__(self, data_path: str, client_id: str):
        self.data_path = data_path
        self.client_id = client_id
        self.x_train = None
        self.y_train = None
        self.data_size = 0
        
        # Create data directory if it doesn't exist
        os.makedirs(data_path, exist_ok=True)
        
    def load_data(self):
        """Load or generate training data"""
        data_file = os.path.join(self.data_path, 'data.npz')
        
        try:
            # Try to load from file
            if os.path.exists(data_file):
                data = np.load(data_file)
                self.x_train = data['x_train']
                self.y_train = data['y_train']
                logger.info(f"Loaded data from {data_file}")
            else:
                # Generate synthetic non-IID data
                self._generate_synthetic_data()
                # Save for future use
                np.savez(data_file, x_train=self.x_train, y_train=self.y_train)
                logger.info(f"Generated and saved synthetic data for client {self.client_id}")
                
        except Exception as e:
            logger.error(f"Failed to load/generate data: {e}")
            # Generate fresh data on error
            self._generate_synthetic_data()
            try:
                np.savez(data_file, x_train=self.x_train, y_train=self.y_train)
            except:
                pass
        
        self.data_size = len(self.x_train) if self.x_train is not None else 0
        logger.info(f"Client {self.client_id} has {self.data_size} training samples")
        
        return self.x_train, self.y_train
    
    def _generate_synthetic_data(self):
        """Generate synthetic non-IID data for this client"""
        np.random.seed(hash(self.client_id) % 10000)
        
        # Each client gets data from different distributions
        n_samples = np.random.randint(50, 200)
        
        # Different means and variances based on client ID
        try:
            client_num = int(self.client_id.split('-')[-1]) if '-' in self.client_id\
                else int(self.client_id)
        except:
            client_num = 0
            
        mean_shift = (client_num % 4) * 0.5
        variance = 0.5 + (client_num % 3) * 0.2
        
        # Generate features
        self.x_train = np.random.randn(n_samples, 10) * variance + mean_shift
        
        # Generate labels with client-specific bias
        label_bias = client_num % 4
        labels = (np.random.randint(0, 4, n_samples) + label_bias) % 4
        self.y_train = tf.keras.utils.to_categorical(labels, 4)
    
    def get_data_stats(self):
        """Get statistics about local data"""
        if self.x_train is None or self.y_train is None:
            return {}
        
        try:
            labels = np.argmax(self.y_train, axis=1)
            unique_labels, counts = np.unique(labels, return_counts=True)
            
            return {
                'total_samples': len(self.x_train),
                'label_distribution': dict(zip(unique_labels.astype(str).tolist(), counts.tolist())),
                'feature_mean': float(np.mean(self.x_train)),
                'feature_std': float(np.std(self.x_train))
            }
        except Exception as e:
            logger.error(f"Error getting data stats: {e}")
            return {
                'total_samples': len(self.x_train) if self.x_train is not None else 0,
                'error': str(e)
            }

class FLClient:
    """Main FL client class"""
    def __init__(self, config: FLConfig):
        self.config = config
        self.data_manager = DataManager(config.data_path, config.client_id)
        self.model = FLModel(learning_rate=config.learning_rate)
        self.session_active = False
        self.current_round = 0
        self.total_training_time = 0
        self.total_samples_trained = 0
        self.metrics_history = []
        self.heartbeat_thread = None
        self.stop_event = threading.Event()
        
    def register_with_server(self):
        """Register this client with the FL server"""
        url = f"{self.config.server_url}/register"
        payload = {
            'client_id': self.config.client_id,
            'capabilities': {
                'max_batch_size': self.config.batch_size,
                'max_epochs': self.config.epochs_per_round,
                'model_type': 'simple_nn'
            },
            'data_stats': self.data_manager.get_data_stats()
        }
        
        for attempt in range(self.config.max_retries):
            try:
                response = requests.post(url, json=payload, timeout=10)
                if response.status_code == 200:
                    logger.info(f"Successfully registered with server")
                    return True
                else:
                    logger.warning(f"Registration failed: {response.status_code}")
            except requests.exceptions.RequestException as e:
                logger.warning(f"Registration attempt {attempt + 1} failed: {e}")
                time.sleep(self.config.retry_delay)
        
        logger.error("Failed to register with server after multiple attempts")
        return False
    
    def fetch_global_model(self):
        """Get latest global model from server"""
        url = f"{self.config.server_url}/get_global_model"
        
        for attempt in range(self.config.max_retries):
            try:
                response = requests.get(url, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    weights_hex = data['weights']
                    weights = pickle.loads(bytes.fromhex(weights_hex))
                    
                    self.model.set_weights(weights)
                    logger.info("Successfully fetched global model")
                    return True
                else:
                    logger.warning(f"Failed to fetch model: {response.status_code}")
            except requests.exceptions.RequestException as e:
                logger.warning(f"Fetch attempt {attempt + 1} failed: {e}")
                time.sleep(self.config.retry_delay)
            except Exception as e:
                logger.error(f"Error processing model: {e}")
                break
        
        return False
    
    def train_and_submit(self):
        """Train on local data and submit update to server"""
        if not self.session_active:
            logger.warning("Session not active, cannot train")
            return False
        
        # Load data
        x_train, y_train = self.data_manager.load_data()
        if x_train is None or len(x_train) == 0:
            logger.error("No training data available")
            return False
        
        # Train locally
        training_result = self.model.train_local(
            x_train, y_train,
            epochs=self.config.epochs_per_round,
            batch_size=self.config.batch_size
        )
        
        # Calculate weight update
        weight_difference = self.model.get_weight_difference()
        if weight_difference is None:
            logger.error("Cannot calculate weight difference")
            return False
        
        # Prepare update
        update_data = {
            'client_id': self.config.client_id,
            'round_number': self.current_round,
            'weight_update': pickle.dumps(weight_difference).hex(),
            'metrics': {
                'loss': training_result['loss'],
                'accuracy': training_result['accuracy'],
                'training_time': training_result['training_time'],
                'samples_trained': training_result['samples_trained'],
                'data_stats': self.data_manager.get_data_stats()
            }
        }
        
        # Submit to server
        url = f"{self.config.server_url}/submit_update"
        
        for attempt in range(self.config.max_retries):
            try:
                response = requests.post(url, json=update_data, timeout=30)
                if response.status_code == 200:
                    logger.info(f"Successfully submitted update for round {self.current_round}")
                    
                    # Update local metrics
                    self.total_training_time += training_result['training_time']
                    self.total_samples_trained += training_result['samples_trained']
                    self.metrics_history.append({
                        'round': self.current_round,
                        'loss': training_result['loss'],
                        'accuracy': training_result['accuracy'],
                        'training_time': training_result['training_time']
                    })
                    
                    self.current_round += 1
                    return True
                else:
                    logger.warning(f"Submission failed: {response.status_code}")
            except requests.exceptions.RequestException as e:
                logger.warning(f"Submission attempt {attempt + 1} failed: {e}")
                time.sleep(self.config.retry_delay)
        
        logger.error("Failed to submit update after multiple attempts")
        return False
    
    def send_heartbeat(self):
        """Send periodic heartbeat to server"""
        url = f"{self.config.server_url}/heartbeat"
        payload = {
            'client_id': self.config.client_id,
            'status': 'active',
            'current_round': self.current_round
        }
        
        try:
            response = requests.post(url, json=payload, timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def heartbeat_worker(self):
        """Background thread for sending heartbeats"""
        while not self.stop_event.is_set():
            try:
                self.send_heartbeat()
            except Exception as e:
                logger.error(f"Heartbeat failed: {e}")
            
            # Wait for interval or stop event
            self.stop_event.wait(self.config.upload_interval)
    
    def get_client_metrics(self):
        """Get comprehensive metrics about this client"""
        return {
            'client_id': self.config.client_id,
            'session_active': self.session_active,
            'current_round': self.current_round,
            'total_training_time': self.total_training_time,
            'total_samples_trained': self.total_samples_trained,
            'data_size': self.data_manager.data_size
        }
    
    def run(self):
        """Main client loop"""
        logger.info(f"Starting FL Client: {self.config.client_id}")
        
        # Load data first (creates directory if needed)
        self.data_manager.load_data()
        
        # Register with server
        if not self.register_with_server():
            logger.error("Registration failed, exiting")
            return
        
        # Start heartbeat thread
        self.heartbeat_thread = threading.Thread(target=self.heartbeat_worker)
        self.heartbeat_thread.daemon = True
        self.heartbeat_thread.start()
        
        # Main training loop
        self.session_active = True
        logger.info("Client ready, waiting for server instructions...")
        
        try:
            while not self.stop_event.is_set():
                # Check for new round from server
                if self.check_for_new_round():
                    # Fetch latest global model
                    if self.fetch_global_model():
                        # Train and submit update
                        self.train_and_submit()
                    else:
                        logger.warning("Failed to fetch global model, skipping round")
                
                # Wait before checking again
                time.sleep(2)
                
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        except Exception as e:
            logger.error(f"Client error: {e}")
        finally:
            self.shutdown()
    
    def check_for_new_round(self):
        """Check if server has started a new FL round"""
        url = f"{self.config.server_url}/check_round"
        
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                data = response.json()
                server_round = data.get('current_round', 0)
                
                if server_round > self.current_round:
                    logger.info(f"New round detected: {server_round}")
                    return True
        except Exception as e:
            logger.debug(f"Error checking round: {e}")
        
        return False
    
    def shutdown(self):
        """Clean shutdown of client"""
        logger.info("Shutting down FL client...")
        self.session_active = False
        self.stop_event.set()
        
        if self.heartbeat_thread:
            self.heartbeat_thread.join(timeout=5)
        
        # Save client state
        self.save_state()
        logger.info("FL client shutdown complete")
    
    def save_state(self):
        """Save client state to disk"""
        state = {
            'config': {
                'client_id': self.config.client_id,
                'server_url': self.config.server_url,
                'data_path': self.config.data_path,
                'epochs_per_round': self.config.epochs_per_round,
                'batch_size': self.config.batch_size
            },
            'current_round': self.current_round,
            'total_training_time': self.total_training_time,
            'total_samples_trained': self.total_samples_trained,
            'metrics_history': self.metrics_history
        }
        
        try:
            state_path = os.path.join(self.config.data_path, 'client_state.json')
            with open(state_path, 'w') as f:
                json.dump(state, f, indent=2)
            logger.info(f"Client state saved to {state_path}")
        except Exception as e:
            logger.error(f"Failed to save state: {e}")

def main():
    """Main entry point"""
    # Load configuration from environment
    config = FLConfig()
    
    # Override with command line arguments if provided
    if len(sys.argv) > 1:
        config.client_id = sys.argv[1]
    if len(sys.argv) > 2:
        config.server_url = sys.argv[2]
    
    logger.info(f"Starting FL Client Configuration:")
    logger.info(f"  Client ID: {config.client_id}")
    logger.info(f"  Server URL: {config.server_url}")
    logger.info(f"  Data Path: {config.data_path}")
    logger.info(f"  Epochs per Round: {config.epochs_per_round}")
    logger.info(f"  Batch Size: {config.batch_size}")
    
    # Create and run client
    client = FLClient(config)
    
    # Handle graceful shutdown
    import signal
    def signal_handler(sig, frame):
        logger.info("Received shutdown signal")
        client.shutdown()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Run the client
    client.run()

if __name__ == "__main__":
    main()
