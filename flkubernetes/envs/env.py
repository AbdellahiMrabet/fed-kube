import logging
import time
import os
import traceback
from typing import Optional
import numpy as np
import gymnasium as gym
import yaml
import json
import subprocess
from .fl_components import FLClient, FLServer, FLModel
logger = logging.getLogger(__name__)

class TaskOffloading(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30, "name": "to_v0"}
    
    def __init__(self, fog_nb: int = 2, render_mode: Optional[str] = "human"):
        self.fog_nb = fog_nb
        self.render_mode = render_mode
        
        # FL-specific attributes
        self.fl_clients = []  # List of FLClient objects
        self.fl_server = None  # FLServer object
        self.global_model = None
        self.local_updates = {}
        self.fl_round_active = False
        self.device = ''
        
        # Extended observation space (node util + FL metrics)
        self.observation_space = gym.spaces.Box(
            0, 1, 
            shape=(self.fog_nb + 4,),  # Added FL metrics
            dtype=np.float64
        )
        
        # Extended action space: 0-(fog_nb-1): deploy task, fog_nb: start FL round
        self.action_space = gym.spaces.Discrete(self.fog_nb + 1)
        
        self.current_step = 0
        self.fl_round_count = 0
        
    def _get_obs(self):
        """Get node utilization observations"""
        obs = []
        try:
            # Run kubectl top node command
            result = subprocess.run(
                ['kubectl', 'top', 'node'],
                capture_output=True,
                text=True,
                check=True
            )
            tpnd = result.stdout
            
            obs = []
            if tpnd and len(tpnd.strip()) > 0:
                lines = tpnd.strip().split('\n')
                # Skip header line (index 0) and process each node
                for i in range(1, len(lines) - 1):
                    line = lines[i].strip()
                    if not line:  # Skip empty lines
                        continue
                        
                    try:
                        parts = line.split()
                        if len(parts) >= 5:  # Ensure we have enough columns
                            # Extract CPU% (column 2) and MEM% (column 4)
                            cpu_percent = float(parts[2].replace('%', ''))
                            mem_percent = float(parts[4].replace('%', ''))
                            
                            # Calculate normalized metric
                            node_metric = (cpu_percent + mem_percent) / 200
                            obs.append(node_metric)
                        else:
                            # Not enough columns, use random value
                            obs.append(np.random.rand())
                            
                    except (ValueError, IndexError) as e:
                        # If parsing fails, use random value
                        obs.append(np.random.rand())
            else:
                # No output from kubectl
                obs = [np.random.rand() for _ in range(self.fog_nb)]
                
            return obs
            
        except subprocess.CalledProcessError as e:
            print(f"kubectl top node failed: {e.stderr}")
            # Return random values on error
            return [np.random.rand() for _ in range(self.fog_nb)]
        except Exception as e:
            print(f"Unexpected error: {e}")
            traceback.print_exc()
            return [np.random.rand() for _ in range(self.fog_nb)]
    
    def _get_fl_metrics(self):
        """Get FL-specific metrics"""
        if not self.fl_server:
            return np.array([0, 0, 0, 0], dtype=np.float64)
        
        num_clients = len(self.fl_clients)
        avg_training_time = np.mean([c.total_training_time for c in self.fl_clients]) if num_clients > 0 else 0
        fl_round = self.fl_server.round_number
        participation_rate = 0
        
        if fl_round > 0:
            # Calculate average participation rate
            participation_rates = []
            for client in self.fl_clients:
                if client.current_round > 0:
                    participation_rates.append(client.current_round / fl_round)
            participation_rate = np.mean(participation_rates) if participation_rates else 0
        
        return np.array([
            num_clients / max(self.fog_nb, 1),  # Normalized client count
            min(avg_training_time / 60, 1.0),   # Normalized training time (max 60s)
            min(fl_round / 50, 1.0),            # Normalized round number
            participation_rate                  # Participation rate
        ], dtype=np.float64)
    
    def _get_combined_obs(self):
        """Combine node and FL observations"""
        node_obs = self._get_obs()
        fl_obs = self._get_fl_metrics()
        return np.concatenate([node_obs, fl_obs])
    
    def _get_info(self):
        """Compute auxiliary information"""
        return {
            "step": self.current_step,
            "fl_clients": len(self.fl_clients),
            "fl_round": self.fl_server.round_number if self.fl_server else 0,
            "fl_active": self.fl_round_active
        }
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """Start a new episode"""
        super().reset(seed=seed)
        
        # Clean up existing deployments
        try:
            # Get deployments using subprocess instead of os.popen
            result = subprocess.run(
                ['kubectl', 'get', 'deploy'],
                capture_output=True,
                text=True,
                check=True
            )
            out = result.stdout
            
            # Process the output
            lines = out.strip().split('\n')
            for i in range(1, len(lines)):  # Skip header line (index 0)
                if lines[i].strip():  # Make sure line isn't empty
                    parts = lines[i].split()
                    if parts and parts[0] not in ['fl-client-0', 'fl-client-1']:
                        deployment_name = parts[0]
                        # Use subprocess for delete command too
                        subprocess.run(
                            ['kubectl', 'delete', 'deployment', deployment_name],
                            check=True
                        )
                        print(f"Deleted deployment: {deployment_name}")
                        
        except subprocess.CalledProcessError as e:
            print(f"Kubectl command failed with exit code {e.returncode}")
            print(f"Error output: {e.stderr}")
            traceback.print_exc()
        except Exception as e:
            print(f"Unexpected error: {e}")
            traceback.print_exc()
        
        # Reset FL components
        self.fl_clients = []
        self.fl_server = None
        self.fl_round_active = False
        self.fl_round_count = 0
        
        # Deploy FL server on cloud node (node 0)
        self._deploy_fl_server()
        time.sleep(5)  # Wait for server to start
        
        self.current_step = 0
        observation = self._get_combined_obs()
        info = self._get_info()
        
        return observation, info
    
    def _deploy_fl_server(self):
    
        
        # Initialize FL server object
        self.fl_server = FLServer(node_id="cloud")
    
    def _deploy_fl_client(self, node_id: int):
        """Deploy FL client to a specific node"""
        result = subprocess.run(
                ['kubectl', 'get', 'nodes'],
                capture_output=True,
                text=True,
                check=True
            )
        nodes = []
        states = []
        for line in result.stdout.strip().split('\n')[1:]:
            if line.strip():
                nodes.append(line.split()[0])
                states.append(line.split()[1])
        device = nodes[node_id]
        status = states[node_id]
        for _ in range(len(nodes)):
            if status == 'Ready':
                break
            else:
                node_id = (node_id + 1) % len(nodes)
                device = nodes[node_id]
                status = states[node_id]
        
        deployment_yaml = f"""apiVersion: apps/v1
kind: Deployment
metadata:
  name: client-{node_id}
spec:
  replicas: 1
  selector:
    matchLabels:
      app: fl-client
  template:
    metadata:
      labels:
        app: fl-client
    spec:
      nodeName: {device}
      containers:
      - name: fl-client
        image: abdellahimrabet/code:firstChart-server
        resources:
          requests:
            memory: "256Mi"
            cpu: "250m"
          limits:
            memory: "512Mi"
            cpu: "500m"
        ports:
        - containerPort: 8080"""
        
        with open(f'fl-client-{node_id}.yaml', 'w') as f:
            f.write(deployment_yaml)
        
        os.system(f'kubectl apply -f fl-client-{node_id}.yaml')
        os.remove(f'fl-client-{node_id}.yaml')
    
    def _execute_fl_round(self):
        """Execute one federated learning round"""
        if not self.fl_server or len(self.fl_clients) < 2:
            return 0.0, False
        
        self.fl_round_active = True
        logger.info(f"Starting FL round {self.fl_round_count}")
        
        # Collect updates from clients
        client_updates = {}
        participating_clients = 0
        
        for client in self.fl_clients:
            try:
                # Simulate client training (in real scenario, clients would train locally)
                update = client.local_train(self.fl_server.get_global_weights())
                client_updates[client.node_id] = update
                participating_clients += 1
            except Exception as e:
                logger.warning(f"Client {client.node_id} failed to train: {e}")
        
        # Aggregate updates if enough clients participated
        if participating_clients >= 2:
            new_global_weights = self.fl_server.aggregate_updates(client_updates)
            
            # Update all clients with new global model
            for client in self.fl_clients:
                client.model.set_weights(new_global_weights)
            
            # Calculate reward for this FL round
            reward = self._calculate_fl_reward(participating_clients, len(self.fl_clients))
            
            self.fl_round_count += 1
            self.fl_round_active = False
            
            return reward, True
        else:
            self.fl_round_active = False
            return -1.0, False
    
    def _calculate_fl_reward(self, participating_clients, total_clients):
        """Calculate reward for FL round"""
        participation_rate = participating_clients / max(total_clients, 1)
        
        # Base reward for participation
        base_reward = participation_rate * 2.0
        
        # Bonus for high participation
        if participation_rate > 0.8:
            base_reward += 1.0
        elif participation_rate > 0.5:
            base_reward += 0.5
        
        return base_reward
    
    def _calculate_load_balancing_reward(self, observation):
        """Calculate reward based on load balancing"""
        n = len(observation)
        if n == 0:
            return 0.0
        
        mid = n // 2
        sum1 = np.sum(observation[:mid]) if mid > 0 else 0
        sum2 = np.sum(observation[mid:]) if mid < n else 0
        cluster1_imb = float(max(observation[:mid]) - min(observation[:mid])) if mid > 0 else 0
        cluster2_imb = float(max(observation[mid:]) - min(observation[mid:])) if mid < n else 0
        global_imbalance_penalty = float(max(observation) - min(observation))
        total_sum = np.sum(observation)
        
        reward = global_imbalance_penalty / total_sum + \
                2 * (cluster1_imb / sum1 + cluster2_imb / sum2)
        
        return -float(reward)
    
    def step(self, action):
        """Execute one timestep within the environment"""
        terminated = False
        truncated = False
        reward = 0.0
        
        # Check if action is FL round
        if action == self.fog_nb:  # Last action is "start FL round"
            fl_reward, fl_success = self._execute_fl_round()
            reward = fl_reward
            terminated = fl_success
            
            # Wait for FL round to complete
            time.sleep(2)
        else:
            # Regular task deployment
            self._deploy_fl_client(action)
            
            # Calculate load balancing reward
            node_obs = self._get_obs()
            reward = self._calculate_load_balancing_reward(node_obs)
            
            # Check termination condition
            best_node = int(np.argmin(node_obs))
            if action == best_node:
                terminated = True
            
            # Wait for deployment to complete
            time.sleep(1)
        
        observation = self._get_combined_obs()
        info = self._get_info()
        self.current_step += 1
        
        # Truncate if too many steps
        if self.current_step >= 100:
            truncated = True
        
        return observation, reward, terminated, truncated, info
    
    def render(self):
        """Render the environment for human viewing"""
        if self.render_mode == "human":
            # Print node status
            out = os.popen('kubectl top node --context=k3d-cluster1').read()
            out2 = os.popen('kubectl top node --context=k3d-cluster2').read()
            print("Cluster 1:")
            print(out)
            print("Cluster 2:")
            print(out2)
            
            # Print FL status
            print(f"\nFL Status:")
            print(f"  Server: {'Active' if self.fl_server else 'Inactive'}")
            print(f"  Clients: {len(self.fl_clients)}")
            print(f"  Current Round: {self.fl_round_count}")
            print(f"  Round Active: {self.fl_round_active}")
            
    def close(self) -> None:
        """Clean up the environment"""
        # Clean up deployments
        
        self.fl_clients = []
        self.fl_server = None
