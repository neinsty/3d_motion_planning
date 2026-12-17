"""
Masafumi Endo, 2024.
"""

import sys
import os
import numpy as np
import math

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch

from src.environments.grid_map import GridMap
from src.simulator.planetary_env import PlanetaryEnv
from src.simulator.problem_formulation.utils import ModelConfig
from src.simulator.problem_formulation.robot_model import UnicycleModel
from src.simulator.problem_formulation.objectives import Objectives
from src.planners.global_planners.sampling_based.cl_rrt import CLRRT
from src.prediction_models.trainers.utils import ParamsModelTraining
from src.prediction_models.trainers.utils import load_model_state_dict
from src.prediction_models.trainers.utils import load_slip_regressors
from src.prediction_models.terrain_classifiers.unet import Unet
from src.prediction_models.slip_regressors.gpr import GPModel
from src.prediction_models.traversability_predictors.classifier_and_regressor import (
    TraversabilityPredictor,
)


def main(device: str):

    # Set the data directory
    dataset_index = 1
    subset_index = 1
    instance_name = "000_000"
    base_directory = os.path.dirname(os.path.abspath(__file__))
    data_directory = os.path.join(
        base_directory,
        f"datasets/dataset{dataset_index:02d}/test/subset{subset_index:02d}/{instance_name}.pt",
    )

    _orig_torch_load = torch.load
    def _force_cpu_load(*args, **kwargs):
        kwargs["map_location"] = torch.device("cpu")
        return _orig_torch_load(*args, **kwargs)
    torch.load = _force_cpu_load

    # Load the tensor data
    data_item = torch.load(data_directory)
    tensors = data_item["tensors"]
    distributions = data_item["distributions"]

    # Set the terrain classifier
    num_total_terrain_classes = 10
    terrain_classifier = Unet(num_total_terrain_classes).to(device)

    # Set the model directory for the terrain classifier
    base_directory = os.path.dirname(os.path.abspath(__file__))
    model_directory = os.path.join(
        base_directory, f"trained_models/dataset{dataset_index:02d}/Unet/"
    )

    # Set the parameters for model training
    params_model_training = ParamsModelTraining(
        batch_size=16,
        learning_rate=1e-3,
        weight_decay=0e00,
        num_epochs=100,
        save_interval=None,
        device=device,
    )

    # Load the trained model
    model_directory = os.path.join(
        model_directory,
        f"bs{params_model_training.batch_size:03d}_"
        f"lr{params_model_training.learning_rate:.0e}_"
        f"wd{params_model_training.weight_decay:.0e}_"
        f"epochs{params_model_training.num_epochs:03d}",
        "models/best_model.pth",
    )

    terrain_classifier = load_model_state_dict(
        terrain_classifier, model_directory, device
    )

    # Set the model directory for the slip regressor
    model_directory = os.path.join(
        base_directory, f"trained_models/dataset{dataset_index:02d}/GPR/"
    )
    # Set the parameters for model training
    params_model_training = ParamsModelTraining(
        learning_rate=1e-1, num_iterations=100, device=device
    )
    model_directory = os.path.join(
        model_directory,
        f"lr{params_model_training.learning_rate:.0e}_"
        f"iters{params_model_training.num_iterations:03d}",
    )

    # Set the data directory
    train_data_directory = os.path.join(
        base_directory, f"datasets/dataset{dataset_index:02d}/"
    )

    all_gp_models = load_slip_regressors(
        model=GPModel,
        num_terrain_classes=num_total_terrain_classes,
        model_directory=model_directory,
        train_data_directory=train_data_directory,
        device=device,
    )

    # Set the traversability predictor
    traversability_predictor = TraversabilityPredictor(
        terrain_classifier=terrain_classifier,
        slip_regressors=all_gp_models,
        device=device,
    )

    # Predict the traversability and store the predictive distribution
    predictions = traversability_predictor.predict(
        colors=tensors["colors"], slopes=tensors["slopes"]
    )
    distributions["predictions"] = predictions

    # Set the grid map
    grid_map = GridMap(
        grid_size=64,
        resolution=0.5,
        tensors=tensors,
        distributions=distributions,
        instance_name=instance_name,
    )

    # Set the environment
    delta_t = 0.1
    time_limit = 100
    start_pos = torch.tensor([8, 8])
    goal_pos = torch.tensor([24, 24])
    env = PlanetaryEnv(
        grid_map=grid_map,
        start_pos=start_pos,
        goal_pos=goal_pos,
        seed=1,
        delta_t=delta_t,
        time_limit=time_limit,
        stuck_threshold=0.3,
        device=device,
    )

    # Set the unicycle model with the traversability model in inference mode
    model_config = ModelConfig(
        mode="inference", inference_metric="cvar", confidence_value=0.9
    )

    dynamics = UnicycleModel(
        grid_map=grid_map, model_config=model_config, device=device
    )

    # Initialize the DWA local planner and the objectives
    objectives = Objectives(
        dynamics=dynamics, goal_pos=env._goal_pos, stuck_threshold=env.stuck_threshold
    )

    solver = CLRRT(
        dim_state=3,
        dim_control=2,
        dynamics=dynamics,
        objectives=objectives,
        grid_map=grid_map,
        delta_t=delta_t,
    )


    #Построим карты высот и проходимости
    heights = grid_map.tensors["heights"].detach().cpu().numpy()
    travs = dynamics._traversability_model._risks.detach().cpu().numpy()


    state = env.reset(seed=0)
    is_collisions = env.collision_check(states=state.unsqueeze(0).unsqueeze(0))
    is_replan = True

    #Вектор траектории
    path: list[tuple[int, int]] = []

    steps_taken = 0
    success = False

    for t in range(int(time_limit / delta_t)):
        
        with torch.no_grad():
            if t == 0 or is_replan:
                action_seq, state_seq = solver.forward(state=state)
                action_index = 0
                is_replan = False

            if t > 0:
                pos_deviation_seq = torch.norm(state_seq[:, :, :2] - state[:2], dim=2)
                deviation = torch.min(pos_deviation_seq)
                is_replan = deviation > 1.0
                if is_replan:
                    print(f"Replan at t={t}, deviation={deviation}")
                    continue

            

            action = action_seq[action_index, :]
            action_index += 1

        state, reward, is_terminated, is_truncated = env.step(action)

        is_collisions = env.collision_check(states=state_seq)

        #заплоняем траекторию
        x = int((state[0].item() - grid_map.x_limits[0]) / grid_map.resolution)
        y = int((state[1].item() - grid_map.y_limits[0]) / grid_map.resolution)
        point: tuple[int, int] = (x, y)
        path.append(point)

        steps_taken += 1

        env.render(trajectory=state_seq, is_collisions=is_collisions, tree=solver.tree)

        if is_terminated:
            print("Goal Reached!")
            success = True
            break

        if is_truncated:
            print("Time Limit Exceeded!")
            break


    #РАСЧЕТ МЕТРИК

    def _distance(node1: tuple[int, int], node2: tuple[int, int]) -> float:
        """
        Compute the distance between two positions in 2.5D.

        Parameters:
        - node1 (tuple[int, int]): First position as a grid index.
        - node2 (tuple[int, int]): Second position as a grid index.

        Returns:
        - distance (float): Distance between the two positions.
        """
        resolution = grid_map.resolution
        dx = abs(node1[0] - node2[0]) * resolution
        dy = abs(node1[1] - node2[1]) * resolution
        dz = abs(
            heights[node1[1], node1[0]] - heights[node2[1], node2[0]]
        )
        return (dx**2 + dy**2 + dz**2) ** 0.5

    def _get_neighbors( node: tuple[int, int]) -> list[tuple[int, int]]:
        """
        Get the neighbors of a position.

        Parameters:
        - node (tuple[int, int]): Position as a grid index.

        Returns:
        - neighbors (list[tuple[int, int]]): Neighbors of the position.
        """
        directions = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        ]
        neighbors = []
        for dx, dy in directions:
            neighbor = (node[0] + dx, node[1] + dy)
            if _is_within_bounds(neighbor) and not _is_collision(neighbor):
                neighbors.append(neighbor)
        return neighbors

    _h, _w = heights.shape

    def _is_within_bounds( node: tuple[int, int]) -> bool:
        """
        Check if a position is within the bounds of the traversability map.

        Parameters:
        - node (tuple[int, int]): Position as a grid index.

        Returns:
        - within_bounds (bool): True if the position is within the bounds, False otherwise.
        """
        # Note that the x and y axes are swapped since the array is in the form of [y, x].
        return 0 <= node[0] < _w and 0 <= node[1] < _h

    def _is_collision( node: tuple[int, int]) -> bool:
        """
        Check if a position is traversable or not based on the traversability map.

        Parameters:
        - node (tuple[int, int]): Position as a grid index.

        Returns:
        - traversable (bool): True if the position is in collision, False otherwise.
        """
        return travs[node[1], node[0]] >= env.stuck_threshold

    
    success_rate = 100.0 if success else 0.0
    total_time = steps_taken * delta_t

    #для каждой точки траектории берем координаты на карте проходимости и ищем среднее
    trav_path = []
    for point in path:
        trav_path.append(travs[point[1], point[0]])
    avg_traversability = np.mean(trav_path)

    path_lenth = 0
    for i in range(1, len(path)):
        path_lenth+=_distance(path[i-1], path[i])

    deg = []
    for point in path:
        neib = _get_neighbors(point)
        if len(neib) < 7:
            continue
        neib_high = []
        for i in range(len(neib)):
            neib_high.append(heights[neib[i][1], neib[i][0]])
        delta = max(abs(neib_high[4] - neib_high[5]), abs(neib_high[4] - neib_high[6]))
        deg.append(delta/_distance(neib[4], neib[5]))
        i += 1

    warning_deg = 30   #выставить опасный угол в градусах
    warning_sin = math.sin(math.radians(warning_deg))
    warning_count = 0
    for i in range(len(deg)):
        if deg[i] > warning_sin:
            warning_count+=1
        
    print(f"Success rate: {success_rate:.1f}%")
    print(f"Total time: {total_time:.2f} s")
    print(f"Average traversability: {avg_traversability:.4f}")
    print(f"Path len: {path_lenth:.4f}")
    print(f"Warning angles (cout): {warning_count:.4f}")
    


if __name__ == "__main__":
    main("cpu")
