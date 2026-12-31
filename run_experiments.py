# experiment configuration and execution
import csv
from pathlib import Path

from navigation_test import run as navigation_run
from localisation_test import run as localisation_run, replay
from slam_test import run as slam_run
from test_environments import slam_scenarios

# experiment settings
first_seed = 100
output_directory = 'waypoint_100_six_cycles_cluttered_full_results'
run_navigation_tests = False
run_localisation_tests = False
run_slam_test = True
analyse = False

# simulation settings
motion_noise = True
odometry_noise = True
measurement_noise = True
table_width_mm = 1000
table_height_mm = 1000

# navigation settings
navigation_repetitions = 10
navigation_scenarios = ('open', 'wall', 'blocked', 'routes', 'cube', 'complex', 'cliff', 'angled')
navigation_methods = ('dijkstra', 'astar', 'simplified')
passage_widths = (80, 100, 120, 150, 200)

# localisation settings
localisation_repetitions = 10
localisation_scenarios = ('tracking', 'stationary', 'offset', 'global', 'sparse', 'ambiguous')
localisation_particle_counts = (50, 100, 250, 500, 1000, 2000, 5000)

# SLAM settings
slam_repetitions = 3
slam_scenario_names = ('open', 'cluttered',  'cliff')
duration_s = 300.0
computation_timeout_s = 600.0
slam_particle_counts = (500,)
slam_start_variants = (0,)
include_tabletop_corners = True
show_map = False
speed_mmps = 35.0
turn_speed_degps = 45.0
observation_time_s = 0.5
increment_deg = 40.0
min_gain = 5
localisation_increment_deg = 30.0
target_cubes = 3


def write_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='') as file:
        fields = list(rows[0])
        for row in rows:
            for name in row:
                if name not in fields:
                    fields.append(name)
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_experiments():
    # run selected trials across seeds and save results
    output_path = Path(output_directory)
    output_path.mkdir(exist_ok=True, parents=True)
    navigation_results = []
    localisation_results = []
    trajectories = []
    slam_results = []
    # test planners
    cases = []
    for scenario in navigation_scenarios:
        cases.append((scenario, 150))
    for width in passage_widths:
        cases.append(('passage', width))
    if run_navigation_tests:
        for seed in range(first_seed, first_seed + navigation_repetitions):
            for scenario, width in cases:
                for method in navigation_methods:
                    result, trajectory = navigation_run(seed, scenario, method, width,
                        table_width_mm, table_height_mm, motion_noise, odometry_noise,
                        measurement_noise)
                    navigation_results.append(result)
                    for step, (x, y, heading) in enumerate(trajectory):
                        trajectories.append({
                            'seed': seed,
                            'scenario': scenario,
                            'width': width,
                            'method': method,
                            'step': step,
                            'x': x,
                            'y': y,
                            'theta': heading
                        })
                    write_csv(output_path / 'navigation_results.csv', navigation_results)
                    write_csv(output_path / 'navigation_trajectories.csv', trajectories)
            print('completed navigation seed', seed, flush=True)
    if run_localisation_tests:
        for seed in range(first_seed, first_seed + localisation_repetitions):
            for scenario in localisation_scenarios:
                # reuse observations
                data = replay(seed, scenario, table_width_mm, table_height_mm,
                    motion_noise, odometry_noise, measurement_noise, localisation_increment_deg)
                for localisation_particle_count in localisation_particle_counts:
                    localisation_results.extend(localisation_run(seed, scenario,
                        localisation_particle_count, data))
                    write_csv(output_path / 'localisation_results.csv', localisation_results)
            print('completed localisation seed', seed, flush=True)
    if run_slam_test:
        for seed in range(first_seed, first_seed + slam_repetitions):
            for name, *_ in slam_scenarios:
                if name not in slam_scenario_names:
                    continue
                for count in slam_particle_counts:
                    for variant in slam_start_variants:
                        slam_results.append(slam_run(seed, name, duration_s, count,
                            show_map, motion_noise, odometry_noise, measurement_noise,
                            speed_mmps=speed_mmps, turn_speed_degps=turn_speed_degps,
                            observation_time_s=observation_time_s, increment_deg=increment_deg,
                            computation_timeout_s=computation_timeout_s,
                            min_gain=min_gain,
                            target_cubes=target_cubes, output_directory=output_directory, start_variant=variant,
                            tabletop_corners=True if include_tabletop_corners else None))
                        write_csv(output_path / 'simulation_results.csv', slam_results)
            print('completed SLAM seed', seed, flush=True)


# run experiments
if __name__ == "__main__":
    run_experiments()
    if analyse and (run_navigation_tests or run_localisation_tests or run_slam_test):
        from analyse_results import analyse_results
        analyse_results(output_directory, run_navigation_tests, run_localisation_tests, run_slam_test)
