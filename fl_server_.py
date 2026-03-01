import os
import json
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify
from flask_cors import CORS
import time
import logging
from collections import OrderedDict
import threading

app = Flask(__name__)
CORS(app)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create models directory at startup
os.makedirs("app/models", exist_ok=True)
logger.info("Models directory created/verified at app/models")

class FederatedServer:
    def __init__(self):
        # Create models directory
        os.makedirs("app/models", exist_ok=True)
        
        self.global_model = None
        self.client_updates = []
        self.client_weights = []
        self.client_counts = []
        self.registered_clients = set()
        self.current_round = 0
        self.min_clients = int(os.getenv('MIN_CLIENTS', 2))
        self.total_rounds = int(os.getenv('ROUNDS', 100))
        self.aggregation_method = os.getenv('AGGREGATION_METHOD', 'fedavg')

        # Model architecture parameters - will be set on first client connection
        self.state_size = None
        self.action_size = None
        self.model_config_received = False

        logger.info(f"Server initialized. Min clients: {self.min_clients}, Rounds: {self.total_rounds}")

    def _build_model(self, state_size, action_size):
        """Build the initial global model with correct dimensions"""
        try:
            model = tf.keras.Sequential([
                tf.keras.layers.Dense(64, input_dim=state_size, activation='relu',
                                     kernel_initializer='he_uniform'),
                tf.keras.layers.Dense(64, activation='relu', kernel_initializer='he_uniform'),
                tf.keras.layers.Dense(64, activation='relu', kernel_initializer='he_uniform'),
                tf.keras.layers.Dense(action_size, activation='linear',
                                     kernel_initializer='he_uniform')
            ])

            model.compile(
                loss='huber',
                optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                metrics=['mae']
            )

            self.global_model = model
            self.state_size = state_size
            self.action_size = action_size
            self.model_config_received = True
            logger.info(f"Model built with state_size={state_size}, action_size={action_size}")
            self._save_model()
            return True
        except Exception as e:
            logger.error(f"Error building model: {e}")
            return False

    def _save_model(self):
        """Save current global model"""
        if self.global_model:
            try:
                # Ensure models directory exists
                os.makedirs("app/models", exist_ok=True)
                
                model_path = f"app/models/global_model_round_{self.current_round}.keras"
                self.global_model.save(model_path)
                logger.info(f"Model saved: {model_path}")

                # Also save as latest
                latest_path = "app/models/global_model_latest.keras"
                self.global_model.save(latest_path)
                logger.info(f"Latest model saved: {latest_path}")
            except Exception as e:
                logger.error(f"Error saving model: {e}")

    def get_model_weights(self):
        """Get current global model weights"""
        if self.global_model:
            try:
                return self.global_model.get_weights()
            except Exception as e:
                logger.error(f"Error getting model weights: {e}")
                return None
        return None

    def set_initial_model(self, state_size, action_size, weights=None):
        """Set initial model from first client"""
        if not self.model_config_received:
            if self._build_model(state_size, action_size):
                if weights:
                    try:
                        self.global_model.set_weights([np.array(w) for w in weights])
                        logger.info("Initial model weights set from client")
                    except Exception as e:
                        logger.error(f"Error setting initial weights: {e}")
                return True
        return False

    def fed_avg_aggregation(self):
        """Federated Averaging algorithm"""
        if not self.client_weights or len(self.client_weights) == 0:
            logger.warning("No client weights to aggregate")
            return False

        # Weighted average based on number of training samples
        total_samples = sum(self.client_counts)
        if total_samples == 0:
            logger.warning("Total samples is 0, using uniform weighting")
            total_samples = len(self.client_weights)

        try:
            new_weights = []
            # Assume all client weights have the same structure
            for layer_idx in range(len(self.client_weights[0])):
                weighted_sum = None
                for i, client_weights in enumerate(self.client_weights):
                    weight_factor = self.client_counts[i] / total_samples
                    if weighted_sum is None:
                        weighted_sum = client_weights[layer_idx] * weight_factor
                    else:
                        weighted_sum += client_weights[layer_idx] * weight_factor
                new_weights.append(weighted_sum)

            self.global_model.set_weights(new_weights)
            logger.info(f"Round {self.current_round}: FedAvg aggregation completed with {len(self.client_weights)} clients")
            return True
        except Exception as e:
            logger.error(f"Error during aggregation: {e}")
            return False

    def aggregate(self):
        """Perform model aggregation based on selected method"""
        if len(self.client_weights) < self.min_clients:
            logger.warning(f"Not enough clients: {len(self.client_weights)}/{self.min_clients}")
            return False

        success = self.fed_avg_aggregation()
        if success:
            self.current_round += 1
            self._save_model()

            # Clear client updates for next round
            self.client_weights = []
            self.client_counts = []
            return True
        
        return False

# Global server instance
fl_server = FederatedServer()

@app.route('/register', methods=['POST'])
def register_client():
    """Register a new client and get model architecture"""
    try:
        client_id = request.json.get('client_id')
        state_size = request.json.get('state_size')
        action_size = request.json.get('action_size')

        if not client_id:
            return jsonify({'error': 'client_id is required'}), 400

        fl_server.registered_clients.add(client_id)
        logger.info(f"Client registered: {client_id}, state_size={state_size}, action_size={action_size}")

        # If this is the first client, initialize the model
        if state_size and action_size and not fl_server.model_config_received:
            success = fl_server._build_model(state_size, action_size)
            if not success:
                return jsonify({'error': 'Failed to build model'}), 500

        return jsonify({
            'status': 'registered',
            'client_id': client_id,
            'total_clients': len(fl_server.registered_clients),
            'server_ready': fl_server.model_config_received
        })
    except Exception as e:
        logger.error(f"Error in register_client: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/get_model', methods=['GET'])
def get_model():
    """Send current global model weights to client"""
    try:
        client_id = request.args.get('client_id')

        if not fl_server.model_config_received:
            return jsonify({
                'status': 'waiting',
                'message': 'Server waiting for first client to initialize model'
            }), 202

        weights = fl_server.get_model_weights()
        if weights is None:
            return jsonify({'error': 'Model not initialized'}), 503

        # Convert numpy arrays to lists for JSON serialization
        weights_serializable = [w.tolist() for w in weights]

        return jsonify({
            'round': fl_server.current_round,
            'weights': weights_serializable,
            'state_size': fl_server.state_size,
            'action_size': fl_server.action_size
        })
    except Exception as e:
        logger.error(f"Error in get_model: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/upload_update', methods=['POST'])
def upload_update():
    """Receive model update from client"""
    try:
        data = request.json
        if not data:
            return jsonify({'error': 'No data provided'}), 400
            
        client_id = data.get('client_id')
        round_num = data.get('round')
        weights = data.get('weights')
        num_samples = data.get('num_samples', 1)

        # Validate required fields
        if not client_id:
            return jsonify({'error': 'client_id is required'}), 400
        if not weights:
            return jsonify({'error': 'weights are required'}), 400

        # Convert lists back to numpy arrays
        try:
            weights_np = [np.array(w, dtype=np.float32) for w in weights]
        except Exception as e:
            logger.error(f"Error converting weights to numpy: {e}")
            return jsonify({'error': f'Invalid weight format: {e}'}), 400

        # Validate that weights match model structure
        if fl_server.global_model:
            expected_shapes = [w.shape for w in fl_server.global_model.get_weights()]
            received_shapes = [w.shape for w in weights_np]
            if expected_shapes != received_shapes:
                logger.error(f"Weight shape mismatch. Expected {expected_shapes}, got {received_shapes}")
                return jsonify({'error': 'Weight shape mismatch'}), 400

        fl_server.client_weights.append(weights_np)
        fl_server.client_counts.append(num_samples)

        logger.info(f"Received update from {client_id}, round {round_num}, samples: {num_samples}")
        logger.info(f"Collected {len(fl_server.client_weights)}/{fl_server.min_clients} updates")

        # Check if we have enough updates to aggregate
        if len(fl_server.client_weights) >= fl_server.min_clients:
            logger.info("Minimum clients reached, starting aggregation...")
            success = fl_server.aggregate()

            if success:
                return jsonify({
                    'status': 'aggregated',
                    'current_round': fl_server.current_round,
                    'message': 'Model aggregated successfully'
                })
            else:
                return jsonify({
                    'status': 'aggregation_failed',
                    'message': 'Aggregation failed'
                }), 500

        return jsonify({
            'status': 'received',
            'current_round': fl_server.current_round,
            'updates_received': len(fl_server.client_weights)
        })

    except Exception as e:
        logger.error(f"Error processing update: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/status', methods=['GET'])
def get_status():
    """Get server status"""
    try:
        return jsonify({
            'current_round': fl_server.current_round,
            'registered_clients': len(fl_server.registered_clients),
            'pending_updates': len(fl_server.client_weights),
            'min_clients': fl_server.min_clients,
            'total_rounds': fl_server.total_rounds,
            'model_initialized': fl_server.model_config_received,
            'state_size': fl_server.state_size,
            'action_size': fl_server.action_size
        })
    except Exception as e:
        logger.error(f"Error in get_status: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    port = int(os.getenv('SERVER_PORT', 5000))
    logger.info(f"Starting FL Server on port {port}")
    logger.info(f"Models will be saved to app/models/")
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)