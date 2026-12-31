# experiment results analysis
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def analyse_results(output_directory, navigation_enabled, localisation_enabled, slam_enabled=False):
    # summarise trials and plot localisation errors
    output = Path(output_directory)
    if navigation_enabled:
        navigation = pd.read_csv(output / 'navigation_results.csv')
        if 'planning_time_s' not in navigation:
            navigation['planning_time_s'] = navigation['planning_ms'] / 1000
        navigation = navigation.rename(columns={
            'executed_mm': 'distance_mm',
            'motion_s': 'estimated_motion_time_s',
            'collisions': 'collision_stops',
        })
        navigation = navigation.astype({'width': int, 'collision_stops': int})
        navigation['success'] = ((navigation.error_mm <= 30) & (navigation.collision_stops == 0)).astype(int)
        navigation['safe_rejection'] = ((navigation.reachable == 0) & (navigation.status == 'no_path') & (navigation.distance_mm == 0)).astype(int)
        # separate reachable and unreachable goals
        navigation['goal_success'] = navigation.success.where(navigation.reachable == 1)
        navigation['rejection'] = navigation.safe_rejection.where(navigation.reachable == 0)
        navigation['path_ratio'] = navigation.raw_mm / navigation.reference_mm.replace(0, np.nan)
        # use successful trials for efficiency
        successful = navigation.success == 1
        for metric in ('error_mm', 'distance_mm', 'estimated_motion_time_s'):
            navigation[metric] = navigation[metric].where(successful)
        summary = navigation.groupby(['scenario', 'width', 'method']).agg(
            trials=('seed', 'size'), successful_trials=('success', 'sum'),
            success_rate=('goal_success', 'mean'),
            safe_rejection_rate=('rejection', 'mean'), error_mm=('error_mm', 'mean'),
            error_std=('error_mm', 'std'), path_ratio=('path_ratio', 'mean'),
            distance_mm=('distance_mm', 'mean'), planning_time_s=('planning_time_s', 'mean'),
            estimated_motion_time_s=('estimated_motion_time_s', 'mean'),
                collision_stops=('collision_stops', 'sum'))
        summary.to_csv(output / 'navigation_summary.csv')

    if localisation_enabled:
        localisation = pd.read_csv(output / 'localisation_results.csv')
        localisation = localisation.rename(columns={'count': 'particle_count'})
        localisation['error_mm'] = np.hypot(localisation.x - localisation.true_x,
            localisation.y - localisation.true_y)
        localisation['heading_error_deg'] = np.abs(np.degrees((localisation.theta - localisation.true_theta + np.pi) % (2 * np.pi) - np.pi))
        # calculate per-trial errors
        localisation['position_squared'] = localisation.error_mm ** 2
        localisation['heading_squared'] = localisation.heading_error_deg ** 2
        keys = ['scenario', 'particle_count', 'seed']
        trials = localisation.groupby(keys).agg(
            position_rmse=('position_squared', 'mean'),
            heading_rmse=('heading_squared', 'mean'),
            coverage95=('coverage95', 'mean'), update_ms=('update_ms', 'mean'))
        trials['position_rmse'] = np.sqrt(trials['position_rmse'])
        trials['heading_rmse'] = np.sqrt(trials['heading_rmse'])
        summary = trials.groupby(['scenario', 'particle_count']).agg(
            trials=('position_rmse', 'size'), position_rmse=('position_rmse', 'mean'),
            position_std=('position_rmse', 'std'), heading_rmse=('heading_rmse', 'mean'),
            coverage95=('coverage95', 'mean'), update_ms=('update_ms', 'mean')
        )
        summary.to_csv(output / 'localisation_summary.csv')

        # plot 500-particle errors
        for scenario, rows in localisation[localisation['particle_count'] == 500].groupby('scenario'):
            error = rows.groupby('step').error_mm.mean()
            plt.plot(error.index, error)
            plt.xlabel('Update')
            plt.ylabel('Position error (mm)')
            plt.tight_layout()
            plt.savefig(output / f'error_{scenario}.png')
            plt.close()

    if slam_enabled:
        slam = pd.read_csv(output / 'simulation_results.csv')
        slam = slam.astype({'particle_count': int, 'start_variant': int})
        if 'observation_time_s' in slam:
            if 'simulated_time_s' in slam:
                slam['estimated_execution_time_s'] = slam.simulated_time_s
            else:
                slam['estimated_observation_time_s'] = slam.observations * slam.observation_time_s
                slam['estimated_execution_time_s'] = slam.estimated_motion_time_s + slam.estimated_observation_time_s
            slam['free_cells_per_s'] = slam.explored_free_cells / slam.estimated_execution_time_s.replace(0, np.nan)
            slam['cube_discovery_rate'] = slam.cubes_detected / slam.cubes_available.replace(0,
                np.nan)
        metrics = ['tabletop_explored_percent', 'cube_discovery_rate', 'position_rmse_mm',
            'heading_rmse_deg', 'landmark_rmse_mm', 'free_cells_per_s', 'collision_stops',
            'distance_mm', 'rotation_deg', 'observations', 'planning_time_s',
            'recovery_attempts', 'estimated_execution_time_s', 'elapsed_s']
        groups = slam.groupby(['scenario', 'particle_count', 'start_variant'])
        summary = groups[metrics].agg(['mean', 'std'])
        summary['trials'] = groups.size()
        summary.to_csv(output / 'simulation_summary.csv')
        pd.crosstab(slam.scenario, slam.status).to_csv(output / 'simulation_status.csv')
        for metric in ('tabletop_explored_percent', 'cube_discovery_rate', 'free_cells_per_s'):
            groups[metric].mean().plot.bar(yerr=groups[metric].std().fillna(0), capsize=3)
            plt.ylabel(metric.replace('_', ' '))
            plt.tight_layout()
            plt.savefig(output / f'slam_{metric}.png')
            plt.close()
