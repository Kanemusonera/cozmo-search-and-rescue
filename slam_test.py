# SLAM and exploration tests
import csv
import math
import time
from pathlib import Path

import numpy as np

from test_environments import slam_environment


def coverage_metrics(robot, cmap, explored):
    # evaluate the entire tabletop on the original map lattice
    from cmap import Coord2D, OccupancyGrid
    grid = cmap.grid
    step = grid.gridStepSize
    corners = [robot.world_to_map(x, y)
        for x in (-robot.width_mm / 2, robot.width_mm / 2)
        for y in (-robot.height_mm / 2, robot.height_mm / 2)]
    corners = np.asarray(corners)
    origin = np.array([grid.gridStart.x, grid.gridStart.y])
    lower = np.floor((corners.min(axis=0) - origin) / step).astype(int)
    upper = np.ceil((corners.max(axis=0) - origin) / step).astype(int)
    lower = np.minimum(lower, 0)
    upper = np.maximum(upper, np.array(grid.gridData.shape) - 1)
    start = origin + lower * step
    reference = OccupancyGrid(Coord2D(*start), step, *(upper - lower + 1))
    x = start[0] + np.arange(reference.gridSizeX) * step
    y = start[1] + np.arange(reference.gridSizeY) * step
    world_x, world_y = robot.map_to_world(x[:, None], y[None, :])
    tabletop = (abs(world_x) < robot.width_mm / 2) & (abs(world_y) < robot.height_mm / 2)
    inside = tabletop.copy()
    cliffs = robot.cliff_cells(reference) & tabletop
    tabletop &= ~cliffs
    occupied_cells = np.zeros_like(tabletop)
    for cx, cy, angle, thickness, width in robot.landmarks.values():
        dx, dy = world_x - cx, world_y - cy
        c, s = math.cos(angle), math.sin(angle)
        occupied = (abs(c * dx + s * dy) <= thickness / 2) & (abs(-s * dx + c * dy) <= width / 2)
        occupied_cells |= occupied & tabletop
        tabletop &= ~occupied
    # unallocated cells count as unexplored
    reference_explored = np.zeros_like(tabletop)
    i, j = np.indices(tabletop.shape)
    i, j = i.ravel(), j.ravel()
    map_i, map_j = i + lower[0], j + lower[1]
    valid = ((map_i >= 0) & (map_i < grid.gridSizeX)
        & (map_j >= 0) & (map_j < grid.gridSizeY))
    reference_explored[i[valid], j[valid]] = explored[map_i[valid], map_j[valid]]
    predicted_free = reference_explored.copy()
    predicted_free[i[valid], j[valid]] &= grid.gridData[map_i[valid], map_j[valid]] == grid.FREE
    # evaluate predicted free space only within the true tabletop boundary
    predicted_free &= inside
    return dict(explored_free_cells=int(np.count_nonzero(reference_explored & tabletop)),
        tabletop_explored_percent=100 * np.mean(reference_explored[tabletop]),
        false_free_cells=int(np.count_nonzero(predicted_free & ~tabletop)),
        false_free_cliffs=int(np.count_nonzero(predicted_free & cliffs)),
        false_free_landmarks=int(np.count_nonzero(predicted_free & occupied_cells)),
        free_precision=float(np.count_nonzero(predicted_free & tabletop) / max(1, np.count_nonzero(predicted_free))),
        free_recall=float(np.mean(predicted_free[tabletop])))


def evaluate(robot, cmap, explored, particle_filter, elapsed_s):
    # measure SLAM accuracy and exploration coverage
    particle = particle_filter.representative()
    errors = []
    for landmark_id, truth in robot.landmarks.items():
        if landmark_id in particle.landmarks:
            mean = particle.landmarks[landmark_id].mean
            true_x, true_y = robot.world_to_map(truth[0], truth[1])
            errors.append(math.hypot(mean[0] - true_x, mean[1] - true_y))

    coverage = coverage_metrics(robot, cmap, explored)
    # calculate pose errors
    history = np.array(robot.diagnostics).reshape(-1, 2)
    results = {
        'seed': robot.seed,
        'particle_count': len(particle_filter.particles),
        'elapsed_s': elapsed_s,
        'estimated_motion_time_s': robot.motion_time_s,
        'distance_mm': robot.distance_mm,
        'rotation_deg': robot.rotation_deg,
        'observations': len(robot.diagnostics),
        'observation_time_s': robot.observation_time_s,
        'observation_elapsed_s': robot.observation_elapsed_s,
        'simulated_time_s': robot.clock(),
        'cubes_available': len(robot.cubes),
        'planning_time_s': cmap.planning_time_s,
        **cmap.search_counts,
        'recovery_attempts': cmap.recovery_attempts,
        **coverage,
        'cubes_detected': len(cmap.lightcube_ids),
        'landmarks_detected': len(errors),
        'landmark_rmse_mm': rmse(errors),
        'position_rmse_mm': rmse(history[:, 0]),
        'heading_rmse_deg': rmse(history[:, 1]),
        'collision_stops': robot.collision_stops,
        'status': cmap.exploration_status,
    }
    for name, value in results.items():
        print(name, ':', value)
    return results


def rmse(errors):
    if len(errors) == 0:
        return math.nan
    return math.sqrt(np.mean(np.square(errors)))


def run(seed, scenario, duration_s, particle_count,
    show_map, motion_noise, odometry_noise, measurement_noise, speed_mmps=35.0,
    turn_speed_degps=45.0, observation_time_s=0.5, computation_timeout_s=600.0, target_cubes=3, output_directory="rebuilt_results", start_variant=0, tabletop_corners=None, **slam_settings):
    # run and evaluate integrated SLAM in simulation
    import slam

    robot = slam_environment(scenario, seed, motion_noise, odometry_noise,
        measurement_noise, speed_mmps, turn_speed_degps, observation_time_s, start_variant=start_variant)
    if tabletop_corners is True:
        tabletop_corners = robot.tabletop_corners
    samples = []
    sampling_s = 0.0
    sampling_cpu_s = 0.0

    # record progress each cycle and track the cost of collecting these metrics
    def sample(robot, cmap, particle_filter, explored, cycle, action):
        nonlocal sampling_s, sampling_cpu_s
        start = time.monotonic()
        cpu = time.process_time()
        particle = particle_filter.consensus_particle()[0]
        x, y = robot.world_to_map(robot.x, robot.y)
        samples.append(dict(cycle=cycle, simulated_s=robot.clock(),
            tabletop_explored_percent=coverage_metrics(robot, cmap, explored)['tabletop_explored_percent'],
            cubes_detected=len(cmap.lightcube_ids),
            estimated_x=particle.x, estimated_y=particle.y, estimated_heading=particle.heading,
            true_x=x, true_y=y, true_heading=robot.heading - robot.start_pose[2],
            recovery_outcome=action.get('reason', '') if action.get('reason') in ('recovered','recovery_failed') else ''))
        sampling_s += time.monotonic() - start
        sampling_cpu_s += time.process_time() - cpu

    cpu_start = time.process_time()
    start = time.monotonic()
    robot.computation_deadline = start + computation_timeout_s
    cmap, explored, particle_filter = slam.run_slam(robot, duration_s=duration_s,
        particle_count=particle_count, show_map=show_map, seed=seed,
        target_cubes=target_cubes, settings=slam.SLAMSettings(
            observation_time_s=observation_time_s, **slam_settings), cycle_callback=sample,
        tabletop_corners=tabletop_corners)
    if time.monotonic() >= robot.computation_deadline:
        cmap.exploration_status = 'computation_timeout'
    elapsed_s = time.monotonic() - start
    cpu_s = time.process_time() - cpu_start
    results = evaluate(robot, cmap, explored, particle_filter, elapsed_s)
    results['scenario'] = scenario
    results['start_variant'] = start_variant
    results['include_tabletop_corners'] = tabletop_corners is not None
    results['cpu_s'] = cpu_s
    results['sampling_s'] = sampling_s
    results['sampling_cpu_s'] = sampling_cpu_s
    # save report evidence once, outside the timed SLAM loop
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    prefix = directory / f'{scenario}_{seed}_{particle_count}_{start_variant}'
    with open(f'{prefix}_progress.csv', 'w', newline='') as file:
        fields = ['cycle', 'simulated_s', 'tabletop_explored_percent', 'cubes_detected',
            'estimated_x', 'estimated_y', 'estimated_heading', 'true_x', 'true_y',
            'true_heading', 'recovery_outcome']
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(samples)
    particle = particle_filter.consensus_particle()[0]
    grid = cmap.grid
    np.savez_compressed(f'{prefix}_map.npz', grid=grid.gridData, explored=explored,
        grid_origin=[grid.gridStart.x, grid.gridStart.y], grid_step=grid.gridStepSize,
        grid_codes=[grid.FREE, grid.HOLE, grid.OCCUPIED],
        estimated_landmark_ids=np.asarray([str(key) for key in particle.landmarks], dtype=str),
        estimated_landmarks=np.asarray([(*l.mean, *l.dimensions)
            for l in particle.landmarks.values()]).reshape(-1, 5),
        true_landmark_ids=np.asarray([str(key) for key in robot.landmarks], dtype=str),
        true_landmarks_world=np.asarray(list(robot.landmarks.values())).reshape(-1, 5),
        true_cliffs_world=np.asarray(robot.cliffs).reshape(-1, 5),
        table_size=[robot.width_mm, robot.height_mm], start_pose=robot.start_pose,
        trajectory_world=np.asarray(robot.trajectory))
    if show_map:
        from matplotlib import pyplot as plt
        plt.ioff()
        plt.show(block=True)
    return results
