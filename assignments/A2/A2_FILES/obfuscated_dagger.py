import bc as bc
from dagger import evaluate
import torch
import numpy as np

def interact(env, learner, expert, observations, actions, validation_obs, validation_actions, checkpoint_path, seed, num_epochs=100, horizon=1000):
    NUM_INTERACTIONS = 5
    best_reward = 0
    best_model_state = None
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    for episode in range(NUM_INTERACTIONS):
        episode_obs = []
        episode_actions = []
        for _ in range(10):
            done = False
            obs = env.reset()
            for _ in range(horizon):
                learner_action = learner.get_action(obs)
                full_obs = env.get_full_observation()
                expert_action = expert.get_expert_action(full_obs)
                episode_obs.append(obs)
                episode_actions.append(expert_action)
                obs, reward, done, _ = env.step(learner_action)
                if done:
                    break
        
        new_obs = torch.tensor(np.array(episode_obs), dtype=torch.float32).to(device)
        new_actions = torch.tensor(np.array(episode_actions), dtype=torch.float32).to(device)
        observations = torch.cat([observations, new_obs], dim=0)
        actions = torch.cat([actions, new_actions], dim=0)
        
        bc.train(learner, observations, actions, validation_obs, validation_actions, None, num_epochs)
        reward = evaluate(env, learner)
        print(f"After interaction {episode}, reward = {reward}")

        if reward > best_reward:
            best_reward = reward
            best_model_state = learner.state_dict()

    torch.save(best_model_state, checkpoint_path)