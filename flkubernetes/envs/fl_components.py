"""
FL Components for the Task Offloading Environment
"""

import numpy as np
import tensorflow as tf
import time
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)

class FLModel:
    """Simple neural network for federated learning"""
    def __init__(self, input_shape=10, num_classes=4, learning_rate=0.01):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.model = self.build_model()
        
    def build_model(self):
        """Build the neural network model"""
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(64, activation='relu', 
                                  input_shape=(self.input_shape,)),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def get_weights(self):
        return self.model.get_weights()
    
    def set_weights(self, weights):
        self.model.set_weights(weights)

class FLClient:
    """Federated Learning Client"""
    def __init__(self, node_id: str, data_size: int = 100):
        self.node_id = node_id
        self.model = FLModel()
        self.local_data = self.generate_synthetic_data(data_size)
        self.total_training_time = 0
        self.current_round = 0
        self.metrics_history = []
        
    def generate_synthetic_data(self, n_samples):
        """Generate synthetic non-IID training data"""
        np.random.seed(hash(self.node_id) % 10000)
        
        # Different distributions for each client
        client_num = int(self.node_id.split('-')[-1]) if '-' in self.node_id else int(self.node_id)
        mean_shift = (client_num % 4) * 0.5
        variance = 0.5 + (client_num % 3) * 0.2
        
        # Generate features
        x = np.random.randn(n_samples, 10) * variance + mean_shift
        
        # Generate labels with client-specific bias
        label_bias = client_num % 4
        labels = (np.random.randint(0, 4, n_samples) + label_bias) % 4
        y = tf.keras.utils.to_categorical(labels, 4)
        
        return (x, y)
    
    def local_train(self, global_weights):
        """Train on local data and return update"""
        self.model.set_weights(global_weights)
        
        # Simulate training
        start_time = time.time()
        x_train, y_train = self.local_data
        
        # Simple training (in practice, would use actual training loop)
        # For simulation, just add some noise to simulate learning
        new_weights = []
        for weight in global_weights:
            noise = np.random.normal(0, 0.01, weight.shape)
            new_weights.append(weight + noise)
        
        self.total_training_time += time.time() - start_time
        self.current_round += 1
        
        # Record metrics
        self.metrics_history.append({
            'round': self.current_round,
            'training_time': time.time() - start_time
        })
        
        return new_weights

class FLServer:
    """Federated Learning Server/Aggregator"""
    def __init__(self, node_id: str = "cloud"):
        self.node_id = node_id
        self.global_model = FLModel()
        self.client_updates = {}
        self.round_number = 0
        
    def aggregate_updates(self, client_updates: Dict[str, List[np.ndarray]]):
        """Federated Averaging (FedAvg) algorithm"""
        if not client_updates:
            return self.global_model.get_weights()
        
        # Get current global weights
        global_weights = self.global_model.get_weights()
        
        # Average the updates (simplified FedAvg)
        avg_update = []
        for i in range(len(global_weights)):
            layer_updates = []
            for client_id, update in client_updates.items():
                if i < len(update):
                    layer_updates.append(update[i])
            
            if layer_updates:
                avg_update.append(np.mean(layer_updates, axis=0))
            else:
                avg_update.append(np.zeros_like(global_weights[i]))
        
        # Apply averaged update
        new_weights = [
            global_weights[i] + avg_update[i] 
            for i in range(len(global_weights))
        ]
        
        self.global_model.set_weights(new_weights)
        self.round_number += 1
        
        logger.info(f"Aggregated updates from {len(client_updates)} clients")
        
        return new_weights
    
    def get_global_weights(self):
        return self.global_model.get_weights()